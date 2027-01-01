"""The viewer's bounded, evictable cache of bytes pulled from a peer's session.

docs/design/remote-files-parity.md §4. Laid out in the AttachmentStore format
(``<d>.bin`` + ``<d>.json`` + an optional ``<d>.peaks.json``) so the store's own
``adopt_file`` lands into it and ``waveform_payload`` reads it unchanged — but it
is a SEPARATE directory from ``<config>/attachments``: that store is unbounded and
authoritative (a local transcript resolves its images from it), so evicting there
could delete a local session's only copy. Everything here can be re-fetched by
construction, which is what makes deleting it safe.
"""

from __future__ import annotations

import contextlib
import io
import json
import logging
import os
import re
import stat
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Iterator

logger = logging.getLogger(__name__)

#: ``desktop.remote_files_cache_bytes``'s default. Basis (§4): a typical active set
#: of 16 sessions x median 6 referenced digests x p90 187.5 KiB is ~18 MiB, so 1 GiB
#: is ~55x that, 3.8x the largest measured pad (269 MiB) and 32 files at the
#: per-file preview ceiling (32 MiB).
REMOTE_FILES_CACHE_BYTES = 1024 * 1024 * 1024

#: The configuration key and its nested path in ``config.yml``.
CACHE_BYTES_KEY = ("desktop", "remote_files_cache_bytes")

#: Where the cache lives, relative to the config root.
CACHE_PARTS: tuple[str, ...] = ("cache", "remote-files")

_SIDECARS = (".json", ".peaks.json")
_GUARD = threading.Lock()
#: Parsed budgets by config path: ``(stamp, budget)`` where the stamp is
#: ``config.config_file_key`` (``(ino, dev, size, mtime_ns, ctime_ns)``). Bounded;
#: a fresh process starts empty and every entry dies with its file.
_BUDGET_CACHE: dict[str, tuple[tuple[int, ...], int]] = {}
_BUDGET_CACHE_MAX = 256

#: The AttachmentStore's content address (``sha256[:32]``, lower-case hex).
DIGEST = re.compile(r"[0-9a-f]{32}")
#: ``desktop_sessions.SESSION_ID``'s shape, restated (as ``session_files.family``
#: does) so this module stays off the desktop module's import path.
SESSION_ID = re.compile(r"[a-f0-9]{12}")


def is_digest(value: object) -> bool:
    return isinstance(value, str) and DIGEST.fullmatch(value) is not None


def is_session_id(value: object) -> bool:
    return isinstance(value, str) and SESSION_ID.fullmatch(value) is not None


def cache_root(root: Path) -> Path:
    return Path(root).joinpath(*CACHE_PARTS)


def configured_budget(root: Path) -> int:
    """The byte budget from ``config.yml``, read per pass (the key is LIVE).

    RAW YAML, never ``ConfigManager``: its constructor can move a malformed file
    aside, and an eviction pass must never be what renames a user's config (the
    rule ``desktop_feed._read_config_values`` documents). Anything unreadable or
    out of range reads as the default.

    A config state is parsed ONCE, not once per caller: the value is kept against
    ``config.config_file_key`` — the file's ``(inode, device, size, mtime_ns,
    ctime_ns)`` identity — so every other pass pays a ``stat`` (microseconds) and
    an edit to the key is still taken by the very next pass. The read + YAML
    parse measured 1.4-15 ms on a loaded host and the desktop catalogue poll and
    every Files-panel request land here: paying it per call was milliseconds of
    work per route, on the event loop.
    """
    keyed = _config_key(root)
    if keyed is None:
        return REMOTE_FILES_CACHE_BYTES
    key, stamp = keyed
    cached = _BUDGET_CACHE.get(key)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    value = _read_budget_file(Path(key))
    if len(_BUDGET_CACHE) >= _BUDGET_CACHE_MAX:
        _BUDGET_CACHE.clear()
    _BUDGET_CACHE[key] = (stamp, value)
    return value


def fresh_budget(root: Path) -> int | None:
    """The budget already parsed for THIS config state, or ``None`` if it moved.

    A ``stat`` only (measured 10 us), so the event-loop callers — the desktop
    catalogue poll and every Files-panel request — use this first and pay
    :func:`configured_budget` on a worker thread only when it answers ``None``
    (the config appeared, was edited, or was never read in this process). A
    missing config is the default, exactly as ``configured_budget`` answers it.
    """
    keyed = _config_key(root)
    if keyed is None:
        return REMOTE_FILES_CACHE_BYTES
    key, stamp = keyed
    cached = _BUDGET_CACHE.get(key)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    return None


def _config_key(root: Path) -> tuple[str, tuple[int, ...]] | None:
    """``(config path, config.config_file_key)``, or ``None`` for no readable config."""
    try:
        from local_operator.config import CONFIG_FILE_NAME, config_file_key

        path = Path(root) / CONFIG_FILE_NAME
        stamp = config_file_key(path)
    except Exception:  # noqa: BLE001 — a missing or broken config is the default
        return None
    if stamp is None:
        return None
    return str(path), stamp


def _read_budget_file(path: Path) -> int:
    """One read and parse of ``path``; any failure reads as the default budget."""
    try:
        from local_operator.yaml_io import yaml_safe_load

        data = yaml_safe_load(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 — a missing or broken config is the default
        return REMOTE_FILES_CACHE_BYTES
    value: Any = data
    for part in CACHE_BYTES_KEY:
        value = value.get(part) if isinstance(value, dict) else None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return REMOTE_FILES_CACHE_BYTES
    return value


@dataclass(frozen=True)
class CachedBlob:
    """One blob a lookup found: where, how big, and what it is."""

    path: Path
    size: int
    mime: str
    #: Which step of the lookup order found it: ``store``, ``replica`` or ``cache``.
    source: str
    #: On-disk encoding (``raw`` or ``zstd``) from the co-located sidecar.
    encoding: str = "raw"
    #: Storage tier (``raw``, ``lossless``, or ``lossy``) from the sidecar.
    tier: str = "raw"
    #: Full 64-hex ``stored_sha256`` when present in the sidecar.
    stored_sha256: str = ""
    #: True when a pull moved these bytes into the cache now. False for a lookup
    #: hit, and for a fetch of bytes the cache already held (a pull HIT): such a
    #: fetch must not be charged again against a budget the bytes already occupy.
    landed: bool = False


def _store_root_for_blob_path(path: Path, digest: str) -> Path:
    parent = path.parent
    if len(parent.name) == 2 and parent.name == digest[:2]:
        return parent.parent
    return parent


def _mime_beside(path: Path) -> str:
    try:
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "application/octet-stream"
    if isinstance(meta, dict) and isinstance(meta.get("mime_type"), str) and meta["mime_type"]:
        return str(meta["mime_type"])
    return "application/octet-stream"


def locations(root: Path, session_id: str, digest: str) -> list[tuple[str, Path]]:
    """The lookup order of §1, as ``(source, path)``: store, replica, cache.

    Both names become path components, and a digest can arrive from ANOTHER device
    (an owner's listing or row reply), so the shapes are checked here as well as at
    the callers: no caller can build a path out of ``../..`` (#3872 R1-1).
    """
    from local_operator.network import sync
    from local_operator.session.attachments import ATTACHMENTS_DIRNAME, AttachmentStore

    if not is_digest(digest):
        raise ValueError("not a content digest")
    if not is_session_id(session_id):
        raise ValueError("not a session id")
    root = Path(root)
    return [
        ("store", AttachmentStore(root / ATTACHMENTS_DIRNAME).path_for(digest)),
        (
            "replica",
            AttachmentStore(sync.replica_dir(root, session_id) / ATTACHMENTS_DIRNAME).path_for(
                digest
            ),
        ),
        ("cache", cache_root(root) / f"{digest}.bin"),
    ]


def lookup(root: Path, session_ids: tuple[str, ...], digest: str) -> CachedBlob | None:
    """The first local copy of ``digest`` in the lookup order, by ``stat`` only.

    ``session_ids`` names every replica that may hold it (a child's bytes may sit in
    its own replica or its parent's). A cache hit is touched, because LRU is by
    ``.bin`` mtime: atime is unreliable under ``relatime``/``noatime``.

    A malformed digest names nothing on this disk, so it is a miss; malformed
    session ids are skipped (their replica cannot exist).
    """
    from local_operator.session.attachments import AttachmentStore

    if not is_digest(digest):
        return None
    seen: set[Path] = set()
    for session_id in session_ids:
        if not is_session_id(session_id):
            continue
        for source, path in locations(root, session_id, digest):
            if path in seen:
                continue
            seen.add(path)
            try:
                info = path.stat()
            except OSError:
                continue
            if not path.is_file():
                continue
            sidecar = path.with_suffix(".json")
            if sidecar.is_file():
                store_root = _store_root_for_blob_path(path, digest)
                desc = AttachmentStore(store_root).describe_blob(digest)
                if desc is None:
                    # Sidecar exists but is invalid or uses an unsupported
                    # encoding/tier — fail closed rather than serving raw bytes.
                    continue
                if source == "cache":
                    touch(path)
                size = (
                    desc.original_bytes
                    if desc.encoding == "zstd" and desc.original_bytes is not None
                    else info.st_size
                )
                stored_sha = (
                    desc.expected_disk_sha256 if len(desc.expected_disk_sha256) == 64 else ""
                )
                return CachedBlob(
                    path=desc.path,
                    size=size,
                    mime=desc.mime_type,
                    source=source,
                    encoding=desc.encoding,
                    tier=desc.tier,
                    stored_sha256=stored_sha,
                )
            if source == "cache":
                touch(path)
            return CachedBlob(path=path, size=info.st_size, mime=_mime_beside(path), source=source)
    return None


def open_blob(blob: CachedBlob) -> BinaryIO:
    """Open ``blob`` for reading, transparently decoding Tier-1 zstd store hits."""
    if getattr(blob, "encoding", "raw") == "zstd":
        from local_operator.session.attachments import AttachmentStore

        digest = Path(blob.path).stem
        store_root = _store_root_for_blob_path(Path(blob.path), digest)
        resolved = AttachmentStore(store_root).get_bytes(digest)
        if resolved is None:
            raise FileNotFoundError(blob.path)
        decoded, _mime = resolved
        if blob.source == "cache":
            touch(blob.path)
        return io.BytesIO(decoded)
    handle = open(blob.path, "rb")  # noqa: SIM115 — the caller closes it
    if blob.source == "cache":
        touch(blob.path)
    return handle


def touch(path: Path) -> None:
    with contextlib.suppress(OSError):
        os.utime(path)


@contextlib.contextmanager
def _locked(root: Path) -> Iterator[int | None]:
    """Pin the cache directory no-follow before locking or removing any entry."""
    from local_operator.network import sync

    try:
        scope = sync.write_scope(root, cache_root(root))
        directory = sync.open_directory(scope, Path("."), ".lock", create=False)
    except (OSError, sync.SyncRefused):
        yield None
        return
    try:
        with _GUARD:
            try:
                import fcntl
            except ImportError:  # pragma: no cover - Windows: the thread guard alone
                yield directory
                return
            flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(".lock", flags, 0o600, dir_fd=directory)
            with os.fdopen(fd, "a+b") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield directory
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        os.close(directory)


def total_bytes(root: Path) -> int:
    directory = cache_root(root)
    total = 0
    with contextlib.suppress(OSError):
        for entry in os.scandir(directory):
            if entry.name.endswith(".bin"):
                with contextlib.suppress(OSError):
                    total += entry.stat().st_size
    return total


def evict(root: Path, *, budget: int | None = None, keep: frozenset[str] = frozenset()) -> int:
    """Delete the least recently used blobs until the cache fits ``budget``.

    Returns the bytes freed. ``keep`` names digests a pass must not evict (a precache
    pass never evicts what it landed itself). No in-flight pin is needed: staging
    parts live under ``network/staging/files`` and a route serves from an fd it
    already opened, which an unlink cannot take away (POSIX keeps the inode alive).
    """
    limit = configured_budget(root) if budget is None else budget
    freed = 0
    with _locked(root) as directory:
        if directory is None:
            return 0
        blobs: list[tuple[int, int, str]] = []
        total = 0
        with contextlib.suppress(OSError):
            for entry in os.scandir(directory):
                if not entry.name.endswith(".bin") or not is_digest(entry.name[:-4]):
                    continue
                with contextlib.suppress(OSError):
                    info = entry.stat(follow_symlinks=False)
                    if not stat.S_ISREG(info.st_mode):
                        continue
                    blobs.append((info.st_mtime_ns, info.st_size, entry.name[:-4]))
                    total += info.st_size
        for _mtime, size, digest in sorted(blobs):
            if total <= limit:
                break
            if digest in keep:
                continue
            for suffix in (".bin", *_SIDECARS):
                with contextlib.suppress(FileNotFoundError):
                    # The held no-follow directory fd keeps a renamed cache path
                    # from redirecting removal into sessions or the attachment store.
                    os.unlink(f"{digest}{suffix}", dir_fd=directory)
            total -= size
            freed += size
    if freed:
        logger.debug("remote files cache: evicted %d bytes (budget %d)", freed, limit)
    return freed
