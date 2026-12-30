"""The fetch cache: what a forge last told us, and when we may ask again.

THREE LAYERS, one entry shape.

1. **Memory** — a per-host LRU of :data:`MEM_ENTRIES_PER_HOST` (4096) entries.
   The heaviest real session's scan found 158 distinct refs (design §D.2), so
   the cap holds that whole with ample headroom, and the eviction is per HOST so
   one noisy host cannot empty another's cache. Every copy is memoized with the
   disk identity token of its entry file (inode, size, mtime_ns) and validated
   against one ``stat()`` of that path on each read, so a sibling process's
   write or removal (the desktop backend and a session runtime share the same
   cache dir) is seen immediately instead of being shadowed by this process's
   memoized snapshot; on any mismatch the memory copy is dropped and disk
   decides. The token always describes the bytes it is paired with: a disk read
   ``fstat``s the very handle it parses and a write re-reads what landed, so a
   sibling replace racing the operation can at worst memoize an older token
   (which self-heals on the next read), never pair newer identity with older
   content or the reverse.
2. **Disk** — one file per ref at ``<config>/cache/code_requests/<host>/
   <project>__<n>.json`` (the design's path; the project is percent-encoded so
   a GitLab subgroup cannot nest directories). It carries the validators
   (``etag``/``last_modified``) so a RESTART revalidates with conditional
   requests instead of refetching blind. Writes are atomic (pid-suffixed temp
   + ``os.replace``, the ``transcript_index`` convention). Entries untouched
   for :data:`SWEEP_AGE_S` are swept opportunistically.
3. **Session dirty marks** — ``<config>/cache/code_requests/.dirty/
   <session_id>.json``. Written by the SESSION side (an acted event, a turn
   end, a wake/monitor delivery) and read by whichever process fetches for
   that session: the two are usually different processes (a runtime writes,
   the desktop backend refreshes), so the mark is a file, not memory.

WHAT A DIRTY MARK MEANS. "The next GET may revalidate this ref regardless of
its TTL" — it does not fetch anything by itself, and the design's words are
exact (''Events mark rows dirty; they do not fetch immediately''). Consumption
is on the refresh ATTEMPT: a failure is not re-armed here, it enters the
per-key backoff below, so a lying refresh cannot become a storm.

COOLING vs BACKOFF vs TTL (three throttles, three scopes, and they are not
interchangeable):

* **TTL** is per REF and per state — the steady-state pacing (design §D.3:
  open+CI-pending is 60 s on GitHub and 90 s on GitLab because a GitLab 304
  still costs quota, open+settled is 5 min, merged/closed is 24 h because
  post-merge comments still arrive).
* **Cooling** is per HOST, for a 403/429: until the ``Reset`` header (or
  ``Retry-After``), with an exponential fallback 30 s -> 15 min when neither
  header says anything usable. A cooling host is reported in the route payload
  (``cooling: {host: until}``) so a UI can say when it will retry.
* **Backoff** is per KEY, for a 5xx or a network failure: exponential 30 s ->
  15 min. One broken ref must not stall the others.

All three live in THIS process's memory except the TTL clock (stored on the
entry: ``checked_at``) and the dirty marks (files). Cross-process duplicates
(daemon + runtime) are accepted per the design: they cost GitHub nothing (304s
are free there) and GitLab's 2000/min budget absorbs them.

STDLIB ONLY, deliberately: this module is imported by the live hook path (the
acted-event dirty mark) and by cold readers, and neither may pull httpx or the
session runtime in. The adapters live beside the service, which is where the
network is.
"""

from __future__ import annotations

import contextlib
import contextvars
import heapq
import json
import logging
import os
import re
import stat
import threading
import time
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping
from urllib.parse import quote

from local_operator.atomic_files import atomic_write_text
from local_operator.code_requests.adapters.base import FetchOutcome
from local_operator.code_requests.refs import Ref

logger = logging.getLogger(__name__)

#: Bumped when the entry shape changes incompatibly; an older entry is ignored
#: (treated as absent) rather than misread.
ENTRY_SCHEMA = 1

#: Per-host memory LRU size (raised from 256 so heavy 1,000+ ref sessions do
#: not thrash at 100% miss rate across repeated GETs).
MEM_ENTRIES_PER_HOST = 4096

#: The entry bound: comments are trimmed to at most this many convention
#: comments of at most COMMENT_BODY_MAX each, which keeps a normal entry well
#: under the design's ~32 KB envelope. The bound is a sanity guard for a
#: pathological thread, not a routine cut — real entries measured well below.
COMMENT_KEEP_MAX = 40
COMMENT_BODY_MAX = 4 * 1024
ENTRY_SERIALIZED_MAX = 256 * 1024

#: TTLs (seconds), design §D.3. GitHub's own Cache-Control is max-age=60 and
#: is where the 60 comes from; GitLab's and Gitea/Forgejo's 90 s answer their
#: non-free conditional checks and community-hosted limits.
TTL_OPEN_PENDING_GITHUB_S = 60.0
TTL_OPEN_PENDING_GITLAB_S = 90.0
TTL_OPEN_PENDING_GITEA_S = 90.0
_TTL_OPEN_PENDING_BY_FORGE: dict[str, float] = {
    "github": TTL_OPEN_PENDING_GITHUB_S,
    "gitlab": TTL_OPEN_PENDING_GITLAB_S,
    "gitea": TTL_OPEN_PENDING_GITEA_S,
}
TTL_OPEN_SETTLED_S = 5 * 60.0
TTL_SETTLED_S = 24 * 3600.0

#: Cooling fallback growth for a 403/429 with no usable header: 30 s doubling
#: to 15 min. Backoff for 5xx/network is the same ladder on the key.
BACKOFF_BASE_S = 30.0
BACKOFF_MAX_S = 15 * 60.0

#: How old an entry must be before the opportunistic sweep removes it. Also
#: the maximum age a ``Reset`` header may claim (a bogus year-3000 reset must
#: not cool a host forever).
SWEEP_AGE_S = 30 * 24 * 3600.0
#: Disk byte cap for ``<config_dir>/cache/code_requests/`` enforced by
#: :func:`sweep`. Entries older than :data:`LRU_PREFER_AGE_S` (7 days) are
#: evicted first, then oldest overall until under budget.
CACHE_MAX_BYTES = 64 * 1024 * 1024
LRU_PREFER_AGE_S = 7 * 24 * 3600.0
MAX_COOLING_S = 24 * 3600.0

_DIRTY_DIRNAME = ".dirty"
_HOST_SAFE = re.compile(r"[^a-z0-9.-]+")

_LOCK = threading.Lock()


def fetch_dir(config_dir: str | Path) -> Path:
    """The disk tier's root: ``<config>/cache/code_requests`` (the scan cache's home too)."""
    return Path(config_dir) / "cache" / "code_requests"


def _safe_host(host: str) -> str:
    """One path segment for a host, safe against traversal and dot-names.

    Hosts come from parsed URLs (lowercased, no port), so the only job here is
    defence in depth: strip anything but ``[a-z0-9.-]``, and refuse a leading
    dot (``.dirty``'s namespace). A host sanitized to empty becomes ``_host``.
    """
    name = _HOST_SAFE.sub("-", host.strip().lower())
    if not name:
        return "_host"
    if name.startswith("."):
        name = "_" + name.lstrip(".")
    return name


def _project_prefix(root: str, host: str, project: str) -> tuple[Path, str]:
    return fetch_dir(root) / _safe_host(host), quote(project, safe="")


# Most refs in a poll share a repository. Memoize only the pure path components,
# never the file's existence, contents, or resolved symlink target. Key by root,
# host and unescaped project, so distinct configurations and subgroups stay
# separate. Bound both the number and size of retained keys: a journal can name
# thousands of unrelated projects, or a path too large for the filesystem.
_cached_project_prefix = lru_cache(maxsize=128)(_project_prefix)
_PREFIX_KEY_MAX_CHARS = 1024


def entry_path(config_dir: str | Path, *, host: str, project: str, number: int) -> Path:
    root = os.fspath(config_dir)
    if len(root) + len(host) + len(project) <= _PREFIX_KEY_MAX_CHARS:
        directory, stem = _cached_project_prefix(root, host, project)
    else:
        directory, stem = _project_prefix(root, host, project)
    return directory / f"{stem}__{int(number)}.json"


def dirty_path(config_dir: str | Path, session_id: str) -> Path:
    return fetch_dir(config_dir) / _DIRTY_DIRNAME / f"{session_id}.json"


# ---------------------------------------------------------------------------
# Entry IO (memory + disk)
# ---------------------------------------------------------------------------

#: Per-host LRU keyed by ``ref.key``; each value is ``(disk_token, entry)`` where
#: ``disk_token`` is the entry file's identity when memoized (``None`` = never
#: servable from memory, disk decides).
_MEMORY: dict[str, "OrderedDict[str, tuple[tuple[int, int, int] | None, dict[str, Any]]]"] = {}
#: Bounded per-host negative cache for missing/unreadable disk entries,
#: validated by the host cache directory's ``st_mtime_ns`` so any cross-process
#: write invalidates misses immediately without re-statting every missing file.
#: Storing the bucket's directory ``st_mtime_ns`` in ``_MISSING_MTIME`` lets an
#: in-process ``write_entry`` advance the stamp in O(1) without invalidating
#: unrelated missing refs in the same host directory.
_MISSING: dict[tuple[str, str], "OrderedDict[str, int]"] = {}
_MISSING_MTIME: dict[tuple[str, str], int] = {}
_DIR_MTIME_BATCH: contextvars.ContextVar[dict[str, int] | None] = contextvars.ContextVar(
    "code_requests_dir_mtime_batch", default=None
)


@contextlib.contextmanager
def batch_dir_mtimes() -> Iterator[None]:
    """Coalesce repeated ``host_dir.stat()`` lookups within one view/plan call."""
    existing = _DIR_MTIME_BATCH.get()
    if existing is not None:
        yield
        return
    token = _DIR_MTIME_BATCH.set({})
    try:
        yield
    finally:
        _DIR_MTIME_BATCH.reset(token)


def _host_dir_mtime_ns(host_dir: Path, *, use_batch: bool = True) -> int:
    batch = _DIR_MTIME_BATCH.get() if use_batch else None
    key = str(host_dir) if batch is not None else ""
    if batch is not None and key in batch:
        return batch[key]
    try:
        value = host_dir.stat().st_mtime_ns
    except OSError:
        value = -1
    if batch is not None:
        batch[key] = value
    return value


def _missing_get(host_dir: Path, host: str, key: str, dir_mtime_ns: int) -> bool:
    bucket_key = (str(host_dir), host)
    with _LOCK:
        if _MISSING_MTIME.get(bucket_key) != dir_mtime_ns:
            _MISSING.pop(bucket_key, None)
            _MISSING_MTIME.pop(bucket_key, None)
            return False
        bucket = _MISSING.get(bucket_key)
        if bucket is None or key not in bucket:
            return False
        bucket.move_to_end(key)
        return True


def _missing_put(host_dir: Path, host: str, key: str, dir_mtime_ns: int) -> None:
    bucket_key = (str(host_dir), host)
    with _LOCK:
        if _MISSING_MTIME.get(bucket_key) != dir_mtime_ns:
            _MISSING[bucket_key] = OrderedDict()
            _MISSING_MTIME[bucket_key] = dir_mtime_ns
        bucket = _MISSING.setdefault(bucket_key, OrderedDict())
        bucket[key] = dir_mtime_ns
        bucket.move_to_end(key)
        while len(bucket) > MEM_ENTRIES_PER_HOST:
            bucket.popitem(last=False)


def _missing_drop(host_dir: Path, host: str, key: str) -> None:
    bucket_key = (str(host_dir), host)
    with _LOCK:
        bucket = _MISSING.get(bucket_key)
        if bucket is not None:
            bucket.pop(key, None)


def _missing_invalidate_host(host_dir: Path, host: str) -> None:
    """Drop the negative-cache bucket for ``host_dir`` after a write attempt.

    We intentionally do NOT fast-forward ``_MISSING_MTIME`` across an unlocked
    disk write: a sibling process writing another ref inside the write window
    (or creating ``host_dir`` when it did not exist) would be hidden until the
    next directory mutation.
    """
    bucket_key = (str(host_dir), host)
    with _LOCK:
        _MISSING.pop(bucket_key, None)
        _MISSING_MTIME.pop(bucket_key, None)
    batch = _DIR_MTIME_BATCH.get()
    if batch is not None:
        batch.pop(str(host_dir), None)


def _stat_token(info: os.stat_result) -> tuple[int, int, int]:
    """An entry file's disk identity from one stat result: ``(ino, size, mtime_ns)``."""
    return (info.st_ino, info.st_size, info.st_mtime_ns)


def _file_token(path: Path) -> tuple[int, int, int] | None:
    """The entry file's disk identity: ``(st_ino, st_size, st_mtime_ns)``.

    Cheap enough for every read (one ``stat``) and changes on any sibling
    process's atomic replace (new inode) or in-place rewrite (new size/mtime).
    """
    try:
        info = path.stat()
    except OSError:
        return None
    return _stat_token(info)


def _memory_get(host: str, key: str, path: Path) -> dict[str, Any] | None:
    """The memoized entry for ``key``, only if its disk token still matches.

    A mismatch (or an unverifiable ``None`` token) drops the memory copy and
    returns ``None`` so the caller falls through to disk, the source of truth.
    """
    with _LOCK:
        bucket = _MEMORY.get(host)
        if bucket is None:
            return None
        stored = bucket.get(key)
        if stored is None:
            return None
        stored_token, entry = stored
    # Only positive hits need this stat. Missing refs already share their
    # directory stamp across a batch, and a cold read fstats its own handle.
    # Keep I/O outside the lock and never evict a concurrent writer's update.
    token = _file_token(path)
    with _LOCK:
        if bucket.get(key) is not stored:
            return None
        if stored_token is None or token is None or stored_token != token:
            bucket.pop(key, None)
            return None
        bucket.move_to_end(key)
        return entry


def _memory_put(
    entry: Mapping[str, Any], *, host: str, key: str, token: tuple[int, int, int] | None
) -> None:
    with _LOCK:
        bucket = _MEMORY.setdefault(host, OrderedDict())
        bucket[key] = (token, dict(entry))
        bucket.move_to_end(key)
        while len(bucket) > MEM_ENTRIES_PER_HOST:
            bucket.popitem(last=False)


def _memory_drop(host: str, key: str) -> None:
    """Forget the memoized entry for ``key`` without touching disk."""
    with _LOCK:
        bucket = _MEMORY.get(host)
        if bucket is not None:
            bucket.pop(key, None)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _read_disk_entry(path: Path) -> tuple[dict[str, Any] | None, tuple[int, int, int] | None]:
    """Parse one entry file through ONE handle, paired with that handle's token.

    The token is the ``fstat`` of the very descriptor the JSON is read from, so
    a sibling process's atomic replace between read and stat cannot memoize
    newer file identity over older bytes (or the reverse): the pair always
    describes the same inode. ``(None, None)`` when the file is gone, unreadable
    or not a JSON object.
    """
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            token = _stat_token(os.fstat(handle.fileno()))
            data = json.load(handle)
    except (OSError, ValueError):
        return None, None
    if not isinstance(data, dict):
        return None, None
    return data, token


def _write_text(path: Path, text: str) -> bool:
    """Atomic text write (per-write temp + replace). False when it could not land."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, text, hidden=True)
        return True
    except OSError:
        logger.debug("could not write code-request cache entry %s", path, exc_info=True)
        return False


def _write_json(path: Path, payload: Mapping[str, Any]) -> bool:
    """Atomic write (per-write temp + replace). False when it could not land."""
    return _write_text(path, json.dumps(payload, separators=(",", ":")))


def read_entry(config_dir: str | Path, ref: Ref) -> dict[str, Any] | None:
    """One ref's entry: memory (disk-validated) first, then negative cache, then disk."""
    path = entry_path(config_dir, host=ref.host, project=ref.project, number=ref.number)
    in_memory = _memory_get(ref.host, ref.key, path)
    if in_memory is not None and in_memory.get("schema") == ENTRY_SCHEMA:
        return in_memory
    host_dir = path.parent
    dir_mtime_ns = _host_dir_mtime_ns(host_dir)
    if _missing_get(host_dir, ref.host, ref.key, dir_mtime_ns):
        return None
    data, token = _read_disk_entry(path)
    if data is None or data.get("schema") != ENTRY_SCHEMA:
        _missing_put(host_dir, ref.host, ref.key, dir_mtime_ns)
        return None
    _missing_drop(host_dir, ref.host, ref.key)
    _memory_put(data, host=ref.host, key=ref.key, token=token)
    return data


def write_entry(config_dir: str | Path, entry: Mapping[str, Any], *, ref: Ref) -> bool:
    """Bound, persist and memoize one entry. Disk first, memory second."""
    prepared = dict(entry)
    prepared["schema"] = ENTRY_SCHEMA
    prepared, serialized = _bound_serialized(prepared)
    path = entry_path(config_dir, host=ref.host, project=ref.project, number=ref.number)
    ok = _write_text(path, serialized) if serialized is not None else _write_json(path, prepared)
    if not ok:
        # A write that did not land must not be memoized: the old (if any)
        # memory copy is still disk-consistent and disk stays the source of
        # truth; memoizing ``prepared`` here would serve content never written.
        _missing_drop(path.parent, ref.host, ref.key)
        batch = _DIR_MTIME_BATCH.get()
        if batch is not None:
            batch.pop(str(path.parent), None)
        return ok
    _missing_invalidate_host(path.parent, ref.host)
    # Memoize only bytes that actually landed, paired with their own file
    # token: a sibling replace right after our write makes the read-back see
    # the sibling's entry, so we memoize that (or nothing), never our own
    # content under the sibling's identity.
    landed, token = _read_disk_entry(path)
    if landed is not None and token is not None:
        _memory_put(landed, host=ref.host, key=ref.key, token=token)
    else:
        _memory_drop(ref.host, ref.key)
    return ok


def _bound_serialized(entry: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    """Bound ``entry`` and return its serialized JSON to avoid a second ``json.dumps``."""
    pieces = entry.get("pieces")
    if isinstance(pieces, dict):
        for name, value in list(pieces.items()):
            if isinstance(value, list):
                pieces[name] = _trim_comments(value)
    try:
        serialized = json.dumps(entry, separators=(",", ":"))
    except (TypeError, ValueError):
        return entry, None
    if len(serialized) <= ENTRY_SERIALIZED_MAX:
        return entry, serialized
    # Last-resort bound: drop the body of every comment but keep the parsed
    # lanes (which is what the surfaces render). A reader that wanted the
    # bodies gets the note instead of a blown entry.
    pieces = entry.get("pieces")
    if isinstance(pieces, dict):
        for name, value in pieces.items():
            if isinstance(value, list):
                pieces[name] = [
                    {**item, "body": ""} if isinstance(item, Mapping) else item for item in value
                ]
        entry["comments_truncated"] = True
    try:
        return entry, json.dumps(entry, separators=(",", ":"))
    except (TypeError, ValueError):
        return entry, None


def _bound(entry: dict[str, Any]) -> dict[str, Any]:
    """Apply the size bounds: comment count, comment body length, total size.

    The comment arrays live INSIDE the piece mapping (``comments``/``reviews``
    on GitHub, ``notes`` on GitLab), and each is trimmed independently:
    bodies are capped, and over-cap lists keep the newest
    :data:`COMMENT_KEEP_MAX` (the round parser reads the newest passes for
    every lane decision, and old rounds are exactly what no reader needs).
    This is what keeps a normal entry far under :data:`ENTRY_SERIALIZED_MAX`;
    the last-resort pass below is for a pathological thread, not routine work.
    """
    bounded, _serialized = _bound_serialized(entry)
    return bounded


def _trim_comments(items: list[Any]) -> list[dict[str, Any]]:
    """One comment list bounded: body caps first, then the newest kept."""
    trimmed: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        body = str(item.get("body") or "")
        if len(body) > COMMENT_BODY_MAX:
            item = {**item, "body": body[:COMMENT_BODY_MAX] + "\n[truncated]"}
        trimmed.append(dict(item))
    if len(trimmed) > COMMENT_KEEP_MAX:
        trimmed = trimmed[-COMMENT_KEEP_MAX:]
    return trimmed


def drop_entry(config_dir: str | Path, ref: Ref) -> None:
    """Remove one entry from memory and disk (best-effort)."""
    with _LOCK:
        bucket = _MEMORY.get(ref.host)
        if bucket is not None:
            bucket.pop(ref.key, None)
    try:
        entry_path(config_dir, host=ref.host, project=ref.project, number=ref.number).unlink()
    except OSError:
        pass


def merge_pieces(
    stored: Mapping[str, Any] | None,
    outcome: FetchOutcome,
) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    """Combine stored pieces with a fetch outcome: replaced + revalidated + kept.

    The rule is per ENDPOINT: a piece in ``outcome.pieces`` replaces; a piece
    in ``outcome.not_modified`` keeps the stored value verbatim; anything else
    the adapter did not mention keeps the stored value too (a partial fetch
    must not erase a piece it did not touch).
    """
    pieces: dict[str, Any] = {}
    stored_pieces = stored.get("pieces") if isinstance(stored, Mapping) else None
    if isinstance(stored_pieces, Mapping):
        pieces.update(stored_pieces)
    for piece, value in outcome.pieces.items():
        pieces[piece] = value
    validators: dict[str, dict[str, str]] = {}
    stored_validators = stored.get("validators") if isinstance(stored, Mapping) else None
    if isinstance(stored_validators, Mapping):
        for piece, value in stored_validators.items():
            if isinstance(value, Mapping):
                validators[str(piece)] = {str(k): str(v) for k, v in value.items()}
    for piece, value in outcome.validators.items():
        validators[piece] = {str(k): str(v) for k, v in value.items()}
    return pieces, validators


# ---------------------------------------------------------------------------
# Freshness (TTL) and dirty marks
# ---------------------------------------------------------------------------


def ttl_seconds(entry: Mapping[str, Any] | None, *, forge: str) -> float | None:
    """The ref's steady-state revalidation interval, from its stored state.

    ``None`` means "never on a TTL" — which only the never-fetched case hits
    (the caller fetches it on first need, not on a timer).
    """
    if entry is None:
        return None
    state = str(entry.get("state") or "")
    if state in ("merged", "closed"):
        return TTL_SETTLED_S
    ci = entry.get("ci")
    ci_status = str(ci.get("status") or "") if isinstance(ci, Mapping) else ""
    if ci_status == "pending":
        return _TTL_OPEN_PENDING_BY_FORGE.get(forge, TTL_OPEN_PENDING_GITHUB_S)
    return TTL_OPEN_SETTLED_S


def is_expired(entry: Mapping[str, Any] | None, *, forge: str, now: float | None = None) -> bool:
    """Whether the entry's TTL has elapsed since its last successful check."""
    if entry is None:
        return True
    moment = time.time() if now is None else now
    checked = entry.get("checked_at")
    if not isinstance(checked, (int, float)):
        return True
    ttl = ttl_seconds(entry, forge=forge)
    if ttl is None:
        return True
    return (moment - float(checked)) >= ttl


def mark_dirty(
    config_dir: str | Path,
    session_id: str,
    *,
    keys: Iterable[str] = (),
    all_rows: bool = False,
) -> bool:
    """Record that ''this session's rows may have moved''; no fetch happens here.

    Read-modify-write so an acted event's key and a turn-end's all-flag cannot
    clobber one another; best-effort on failure (a dirty mark is an
    optimisation over the TTL, never correctness).

    An ``all_rows`` mark with no keys is a sweep over whatever the session has,
    so it is a no-op for a session with no rows: writing it for every session
    on every turn end would litter the store with files no reader ever needs.
    """
    if not session_id:
        return False
    if all_rows and not keys:
        from local_operator.code_requests import ledger

        entry = ledger.read_index(config_dir, session_id)
        if not entry or not entry.get("rows"):
            return False
    path = dirty_path(config_dir, session_id)
    try:
        current = _read_json(path) or {}
        merged_keys = [str(item) for item in current.get("keys") or [] if str(item)]
        for key in keys:
            text = str(key or "")
            if text and text not in merged_keys:
                merged_keys.append(text)
        payload = {
            "keys": merged_keys[-512:],
            "all": bool(all_rows or current.get("all")),
            "at": round(time.time(), 3),
        }
        return _write_json(path, payload)
    except Exception:  # noqa: BLE001 - a mark never breaks a turn
        logger.debug("could not mark code-request rows dirty", exc_info=True)
        return False


def read_dirty(config_dir: str | Path, session_id: str) -> dict[str, Any]:
    """The session's dirty marks, normalised: ``{keys: [...], all: bool, at: float}``."""
    data = _read_json(dirty_path(config_dir, session_id)) or {}
    keys = [str(item) for item in data.get("keys") or [] if str(item)]
    at = data.get("at")
    return {
        "keys": keys,
        "all": bool(data.get("all")),
        "at": float(at) if isinstance(at, (int, float)) else 0.0,
    }


def clear_dirty(
    config_dir: str | Path,
    session_id: str,
    *,
    keys: Iterable[str] | None = None,
    since: float | None = None,
    consume_all: bool = False,
) -> None:
    """Consume consumed keys, or the whole mark when ``keys is None``.

    Called on the refresh ATTEMPT (not its success): a failed refresh lands in
    the per-key backoff, and re-arming the dirty mark would bypass that bound.

    ``since`` guards the consume-then-a-new-mark race: the file is only
    removed/edited when its own ``at`` is not NEWER than the snapshot the
    refresher took, so a mark that landed while the refresh ran survives.

    ``consume_all`` additionally clears the ``all`` flag (review round 1, F2):
    the refresher sets it when its pass PLANNED AND ATTEMPTED every row the
    mark could select, so the mark has been serviced — leaving it in place is
    what made every later GET refetch the whole session (QA round 1, Q2). A
    pass truncated at ``MAX_REFS_PER_PASS`` simply does not pass it.
    """
    path = dirty_path(config_dir, session_id)
    try:
        data = _read_json(path)
        if data is None:
            return
        if since is not None:
            at = data.get("at")
            if isinstance(at, (int, float)) and at > since:
                return
        if keys is None:
            path.unlink()
            return
        drop = {str(item) for item in keys}
        remaining = [str(item) for item in data.get("keys") or [] if str(item) not in drop]
        all_flag = bool(data.get("all")) and not consume_all
        if not remaining and not all_flag:
            path.unlink()
            return
        data["keys"] = remaining
        data["all"] = all_flag
        _write_json(path, data)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Cooling (per host) and backoff (per key)
# ---------------------------------------------------------------------------

_COOLING: dict[str, float] = {}
_COOLING_STEP: dict[str, int] = {}
_KEY_BACKOFF: dict[str, "tuple[float, float]"] = {}


def cooling_until(host: str, *, now: float | None = None) -> float | None:
    """When ``host`` becomes usable again, or ``None`` while it is usable."""
    moment = time.time() if now is None else now
    until = _COOLING.get(host)
    if until is None or until <= moment:
        return None
    return until


def cooling_map() -> dict[str, float]:
    """Every cooling host and its until-epoch, for the route payload."""
    moment = time.time()
    return {host: until for host, until in sorted(_COOLING.items()) if until > moment}


def note_rate_limited(
    host: str,
    *,
    reset_at: float | None = None,
    retry_after: float | None = None,
    now: float | None = None,
) -> float:
    """Cool ``host`` after a 403/429; returns the until-epoch.

    Priority: ``Reset`` (epoch seconds; used only when it is plausibly in the
    future and within :data:`MAX_COOLING_S`), then ``Retry-After`` seconds,
    then the exponential fallback 30 s doubling to 15 min. The step survives
    within the process so repeated offences lengthen the pause; a success
    clears it.
    """
    moment = time.time() if now is None else now
    if reset_at is not None and moment < reset_at <= moment + MAX_COOLING_S:
        until = float(reset_at)
    elif retry_after is not None and 0 < retry_after <= MAX_COOLING_S:
        until = moment + float(retry_after)
    else:
        step = _COOLING_STEP.get(host, 0)
        until = moment + min(BACKOFF_BASE_S * (2**step), BACKOFF_MAX_S)
        _COOLING_STEP[host] = min(step + 1, 20)
    _COOLING[host] = until
    return until


def note_host_success(host: str) -> None:
    """A usable response from ``host`` clears its cooling and reset its step."""
    _COOLING.pop(host, None)
    _COOLING_STEP.pop(host, None)


def key_backoff_until(key: str, *, now: float | None = None) -> float | None:
    moment = time.time() if now is None else now
    entry = _KEY_BACKOFF.get(key)
    if entry is None or entry[0] <= moment:
        return None
    return entry[0]


def note_key_failure(key: str, *, now: float | None = None) -> float:
    """Raise one key's exponential backoff after a 5xx or network failure.

    The stored pair is ``(until, delay)``: keeping the DELAY beside the
    deadline is what makes the next offence double it, without a parallel step
    dict to prune. 30 s -> 15 min, then flat.
    """
    moment = time.time() if now is None else now
    previous = _KEY_BACKOFF.get(key)
    if previous is not None and previous[0] > moment:
        delay = min(BACKOFF_MAX_S, max(BACKOFF_BASE_S, previous[1] * 2))
    else:
        delay = BACKOFF_BASE_S
    until = moment + delay
    _KEY_BACKOFF[key] = (until, delay)
    return until


def clear_key_backoff(key: str) -> None:
    _KEY_BACKOFF.pop(key, None)


def _reset_for_tests() -> None:
    """Drop every in-memory layer. Tests that force cooling/backoff call this."""
    global _SWEPT_AT, _SWEEP_CURSOR
    with _LOCK:
        _MEMORY.clear()
        _MISSING.clear()
        _MISSING_MTIME.clear()
        _SWEPT_AT = 0.0
        _SWEEP_CURSOR = 0
        _SWEEP_HOST_CURSORS.clear()
    _cached_project_prefix.cache_clear()
    _COOLING.clear()
    _COOLING_STEP.clear()
    _KEY_BACKOFF.clear()


# ---------------------------------------------------------------------------
# The opportunistic sweep
# ---------------------------------------------------------------------------

_SWEPT_AT = 0.0

#: The rotating walk's resume point: the INDEX of the host the next sweep
#: starts at. A store holding more files than :data:`_SWEEP_LIMIT` visits a
#: different prefix each pass rather than the same one forever (review round
#: 1, F10). Module state guarded by :data:`_LOCK`.
_SWEEP_CURSOR = 0
#: Per-host filename cursor (``str(host_dir) -> last_visited_name``) so a single
#: host with more entries than :data:`_SWEEP_LIMIT` (e.g. ``github.com`` with
#: 15k cached PR files) advances through its full directory across passes.
_SWEEP_HOST_CURSORS: dict[str, str] = {}


def sweep(
    config_dir: str | Path,
    *,
    now: float | None = None,
    min_interval_s: float = 3600.0,
    max_bytes: int = CACHE_MAX_BYTES,
) -> int:
    """Remove stale entries and enforce :data:`CACHE_MAX_BYTES`, at most hourly.

    Phase 1 removes entries untouched for :data:`SWEEP_AGE_S` using a bounded
    rotating walk (:data:`_SWEEP_LIMIT`) across hosts and filenames. Phase 2
    enforces ``max_bytes`` (default 64 MiB), evicting oldest entries older than
    7 days first and then oldest overall until within budget. Unlinks regular
    files only (``S_ISREG`` via ``lstat``).
    """
    global _SWEPT_AT, _SWEEP_CURSOR
    moment = time.time() if now is None else now
    with _LOCK:
        if moment - _SWEPT_AT < min_interval_s:
            return 0
        _SWEPT_AT = moment
        cursor_snapshot = _SWEEP_CURSOR
        host_cursors = dict(_SWEEP_HOST_CURSORS)
    limit = max(0, int(_SWEEP_LIMIT))
    removed = 0
    seen = 0
    root = fetch_dir(config_dir)
    try:
        with os.scandir(root) as it:
            hosts = sorted(
                entry.name
                for entry in it
                if not entry.name.startswith(".") and entry.is_dir(follow_symlinks=False)
            )
    except OSError:
        return 0
    if hosts:
        start = cursor_snapshot % len(hosts)
        next_cursor = (start + len(hosts)) % len(hosts)
        cursor_updates: dict[str, str | None] = {}
        for offset, host_name in enumerate(hosts[start:] + hosts[:start]):
            host_dir = root / host_name
            host_key = str(host_dir)
            resume_after = host_cursors.get(host_key, "")
            remaining = limit - seen
            try:
                with os.scandir(host_dir) as it:
                    if remaining <= 0:
                        # Mirror the exact limit-hit semantics when entering a non-empty host.
                        if any(entry.name > resume_after for entry in it):
                            next_cursor = (start + offset + 1) % len(hosts)
                            break
                        if resume_after:
                            cursor_updates[host_key] = None
                        continue
                    selected = heapq.nsmallest(
                        remaining + 1,
                        (entry for entry in it if entry.name > resume_after),
                        key=lambda entry: entry.name,
                    )
            except OSError:
                continue
            has_more = len(selected) > remaining
            batch = selected[:remaining]
            for entry in batch:
                seen += 1
                try:
                    st = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                if moment - st.st_mtime > SWEEP_AGE_S:
                    try:
                        Path(entry.path).unlink()
                        removed += 1
                    except OSError:
                        continue
            if has_more:
                if batch:
                    cursor_updates[host_key] = batch[-1].name
                # Resume PAST the host the limit fired in so other hosts still get a
                # turn; when rotation returns here, ``cursor_updates`` resumes past
                # ``batch[-1].name``.
                next_cursor = (start + offset + 1) % len(hosts)
                break
            if resume_after:
                cursor_updates[host_key] = None
        with _LOCK:
            _SWEEP_CURSOR = next_cursor
            for host_key, marker in cursor_updates.items():
                if marker is None:
                    _SWEEP_HOST_CURSORS.pop(host_key, None)
                else:
                    _SWEEP_HOST_CURSORS[host_key] = marker

    removed += _enforce_byte_cap(config_dir, root, hosts, moment=moment, max_bytes=max_bytes)
    return removed


def _enforce_byte_cap(
    config_dir: str | Path,
    root: Path,
    hosts: list[str],
    *,
    moment: float,
    max_bytes: int,
) -> int:
    """Evict regular cache files over ``max_bytes`` across hosts and top-level scan caches.

    Eviction order:
      0. Orphaned top-level ``<sid>.json`` scan-cache files whose session
         directory ``<config_dir>/sessions/<sid>`` no longer exists (oldest first).
      1. Remaining regular files (host ref caches and live ``<sid>.json`` scan
         caches) older than :data:`LRU_PREFER_AGE_S` (7 days), oldest first.
      2. Remaining regular files (``<= 7d``), oldest first, until ``<= max_bytes``.
    """
    cap = max(0, max_bytes)
    files: list[tuple[int, int, int, Path]] = []
    total = 0
    sessions_dir = Path(config_dir) / "sessions"

    # Top-level ``<sid>.json`` scan-cache files directly under ``cache/code_requests/``.
    try:
        with os.scandir(root) as it:
            for entry in it:
                if entry.name.startswith(".") or not entry.name.endswith(".json"):
                    continue
                path = Path(entry.path)
                try:
                    st = os.lstat(path)
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                total += st.st_size
                sid = entry.name[:-5]
                orphaned = False
                if sid and sid not in (".", ".."):
                    try:
                        sst = os.stat(sessions_dir / sid)
                        orphaned = not stat.S_ISDIR(sst.st_mode)
                    except (FileNotFoundError, NotADirectoryError):
                        orphaned = True
                    except OSError:
                        # Fail closed on unreadable sessions/: treat as non-orphaned.
                        orphaned = False
                if orphaned:
                    prefer_bucket = 0
                elif (moment - st.st_mtime) > LRU_PREFER_AGE_S:
                    prefer_bucket = 1
                else:
                    prefer_bucket = 2
                files.append((prefer_bucket, st.st_mtime_ns, st.st_size, path))
    except OSError:
        pass

    for host_name in hosts:
        host_dir = root / host_name
        try:
            with os.scandir(host_dir) as it:
                for entry in it:
                    path = Path(entry.path)
                    try:
                        st = os.lstat(path)
                    except OSError:
                        continue
                    if not stat.S_ISREG(st.st_mode):
                        continue
                    total += st.st_size
                    prefer_bucket = 1 if (moment - st.st_mtime) > LRU_PREFER_AGE_S else 2
                    files.append((prefer_bucket, st.st_mtime_ns, st.st_size, path))
        except OSError:
            continue
    if total <= cap:
        return 0
    files.sort(key=lambda item: (item[0], item[1]))
    removed = 0
    for _bucket, _mtime_ns, size, path in files:
        if total <= cap:
            break
        try:
            st = os.lstat(path)
            if not stat.S_ISREG(st.st_mode):
                continue
            path.unlink(missing_ok=True)
        except OSError:
            continue
        total -= size
        removed += 1
    return removed


_SWEEP_LIMIT = 500


__all__ = [
    "CACHE_MAX_BYTES",
    "COMMENT_BODY_MAX",
    "COMMENT_KEEP_MAX",
    "ENTRY_SCHEMA",
    "LRU_PREFER_AGE_S",
    "MEM_ENTRIES_PER_HOST",
    "clear_dirty",
    "clear_key_backoff",
    "cooling_map",
    "cooling_until",
    "dirty_path",
    "drop_entry",
    "entry_path",
    "fetch_dir",
    "is_expired",
    "key_backoff_until",
    "mark_dirty",
    "merge_pieces",
    "note_host_success",
    "note_key_failure",
    "note_rate_limited",
    "read_dirty",
    "read_entry",
    "sweep",
    "ttl_seconds",
    "write_entry",
]
