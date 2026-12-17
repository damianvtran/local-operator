"""Query, projection and content for the Library.

The service is the ONE place that decides what a row means:
``effective name = user > librarian > derived`` and the same for description;
``origin_group`` is the three-way projection of the scanner's raw origins; a
``display=True`` projection drops absolute paths for phone/mesh readers.

Content is resolved from an asset id ONLY. A caller never supplies a path:
the id is looked up in the derived catalog, the indexed path is re-checked
against the sensitive-path denylist, and digest rows read the attachment store
by digest. That is the whole security model (§8) and it is enforced here rather
than in each of the four surface routes.

Blocking: every function in this module may touch the filesystem or SQLite.
Callers on the event loop run them through ``asyncio.to_thread``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import stat
import subprocess
import sys
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from local_operator.library import classify, identity
from local_operator.library import index as library_index
from local_operator.library import previews as library_previews
from local_operator.library import store as library_store
from local_operator.library.atomic import unique_temp
from local_operator.library.indexer import ensure_started
from local_operator.library.metadata import FIELD_SOURCES, MetadataStore, TagRefused
from local_operator.library.store import LibraryStore
from local_operator.session.attachments import AttachmentStore
from local_operator.session_files import service as files_service
from local_operator.session_files.scan import ORIGINS as _SCAN_ORIGINS

logger = logging.getLogger(__name__)

SORTS: Final = ("recent", "name", "kind", "size", "created", "modified", "organized")
ORDERS: Final = ("asc", "desc")
DEFAULT_ORDER: Final = {
    "recent": "desc",
    "name": "asc",
    "kind": "asc",
    "size": "desc",
    "created": "desc",
    "modified": "desc",
    "organized": "desc",
}
DEFAULT_LIMIT: Final = 100
MAX_LIMIT: Final = 200
MAX_QUERY_CHARS: Final = 256

TAG_MODES: Final = ("all", "any")
#: What the listing is for. ``all`` is the whole catalog; ``final`` is what the
#: operator actually kept — a highlight or a generated artifact — and excludes
#: scratch files that were merely mentioned or created in a conversation.
SCOPES: Final = ("all", "final")
SESSION_ID_SHAPE: Final = re.compile(r"^[a-f0-9]{12}$")

THUMB_MAX_WIDTH: Final = 480
#: Hard bounds for read-only in-memory preview extraction on cold list misses.
_FAST_PREVIEW_MAX_ROWS: Final = 12
_FAST_PREVIEW_BUDGET_S: Final = 0.015
#: Listing pages return the 5 most recent occurrences; detail caps defensively at 200.
LIST_OCCURRENCE_CAP: Final = 5
DETAIL_OCCURRENCE_CAP: Final = 200

#: Re-exported so a route validates against the SAME vocabulary the service
#: filters with; a second tuple in the route is how a filter it accepts starts
#: returning nothing.
CATEGORIES: Final = classify.CATEGORIES
KINDS: Final = classify.KINDS
ORIGINS: Final = _SCAN_ORIGINS


class InvalidCursor(ValueError):
    """The cursor was not minted by this query (HTTP 422)."""


class InvalidFilter(ValueError):
    """A filter value is outside its vocabulary (HTTP 422)."""


class AssetNotFound(LookupError):
    """No asset with that id is in the catalog."""


class LibraryUnavailable(Exception):
    """The derived index cannot be read, and could not be rebuilt (HTTP 503).

    Distinct from :class:`AssetNotFound`: the asset may well exist, the index
    just cannot answer yet. A route maps it to the same ``unavailable``
    envelope it already uses for an unwritable metadata store.
    """


class ContentUnavailable(Exception):
    """The bytes cannot be served. ``code`` is the wire machine token."""

    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(message or code)
        self.code = code


@dataclass(frozen=True)
class Query:
    q: str = ""
    categories: frozenset[str] = frozenset()
    kinds: frozenset[str] = frozenset()
    origin_groups: frozenset[str] = frozenset()
    origins: frozenset[str] = frozenset()
    tag: str | None = None
    tag_mode: str = "all"
    highlighted: bool | None = None
    organized: bool | None = None
    favorite: bool | None = None
    session: str | None = None
    #: The same filter as a comma list, for a conversation picker that offers
    #: several at once. ``session`` stays because the frozen design names it.
    session_ids: frozenset[str] = frozenset()
    #: ``all`` (default, the API contract) or ``final`` (the UI's default view).
    scope: str = "all"
    sort: str = "recent"
    order: str | None = None
    limit: int = DEFAULT_LIMIT
    cursor: str | None = None

    @property
    def effective_order(self) -> str:
        return self.order or DEFAULT_ORDER[self.sort]

    def fingerprint(self) -> str:
        """Stable identity of the query, cursor and limit excluded."""
        body = {
            "q": self.q,
            "categories": sorted(self.categories),
            "kinds": sorted(self.kinds),
            "origin_groups": sorted(self.origin_groups),
            "origins": sorted(self.origins),
            "tag": self.tag,
            "tag_mode": self.tag_mode,
            "highlighted": self.highlighted,
            "organized": self.organized,
            "favorite": self.favorite,
            "session": self.session,
            "session_ids": sorted(self.session_ids),
            "scope": self.scope,
            "sort": self.sort,
            "order": self.effective_order,
        }
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def parse_csv(raw: str | None, *, vocabulary: tuple[str, ...] | None = None) -> frozenset[str]:
    if not raw:
        return frozenset()
    tokens = [part.strip().lower() for part in raw.split(",") if part.strip()]
    if len(tokens) > 32 or any(not re.fullmatch(r"[a-z0-9_]{1,24}", token) for token in tokens):
        raise InvalidFilter(raw[:80])
    if vocabulary is not None:
        unknown = [token for token in tokens if token not in vocabulary]
        if unknown:
            raise InvalidFilter(",".join(unknown)[:80])
    return frozenset(tokens)


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------


def _effective(metadata: dict[str, Any] | None, derived: str, field: str) -> str:
    """user > librarian > derived, exactly; an empty stored value is not a choice."""
    if metadata:
        value = metadata.get(field)
        source = metadata.get(f"{field}_source")
        # `agent` is an ordinary agent's own write (not the Librarian): it is
        # still a deliberate human-facing choice, so derived refreshes must not
        # overwrite it. Precedence stays user > librarian > agent > derived.
        if isinstance(value, str) and value and source in ("user", "librarian", "agent"):
            return value
    return derived or ""


def _preview(
    asset: library_index.Asset, stored_preview: dict[str, Any] | None = None
) -> dict[str, Any]:
    ready = asset.kind in (
        "image",
        "audio",
        "video",
        "pdf",
        "pptx",
        "markdown",
        "html",
        "spreadsheet",
        "text",
        "code",
    )
    snippet: str | None = None
    meta: dict[str, Any] | None = None
    pages: int | None = None
    has_thumb = asset.kind == "image"
    if stored_preview is not None:
        raw_snippet = stored_preview.get("snippet")
        if isinstance(raw_snippet, str) and raw_snippet:
            snippet = raw_snippet
        raw_meta = stored_preview.get("meta")
        if isinstance(raw_meta, dict) and raw_meta:
            meta = raw_meta
        raw_pages = stored_preview.get("pages")
        if isinstance(raw_pages, int) and not isinstance(raw_pages, bool):
            pages = raw_pages
        if asset.kind in ("pptx", "docx") and stored_preview.get("has_thumb"):
            has_thumb = True
    return {
        "state": "ready" if ready else "unsupported",
        "mime_type": asset.content_type,
        "pages": pages,
        "snippet": snippet,
        "meta": meta,
        "has_thumbnail": has_thumb,
    }


def _exists(
    config_dir: Path,
    asset: library_index.Asset,
    *,
    attachments: AttachmentStore | None = None,
    now: float | None = None,
) -> bool:
    if asset.remote is not None:
        # The owner listed it; whether its bytes are cached HERE is not existence,
        # and asking the owner per row is the per-view fetch §5 forbids.
        return True
    if asset.digest:
        store = attachments or AttachmentStore(Path(config_dir) / "attachments")
        facts = files_service.stat_path(str(store.path_for(asset.digest)), now=now)
        return bool(facts.exists)
    if not asset.path:
        return False
    facts = files_service.stat_path(asset.path, now=now)
    return bool(facts.exists and facts.size is not None)


def _cold_fast_previews(
    config: Path,
    assets: list[library_index.Asset],
    stored: dict[str, dict[str, Any]],
    *,
    attachments: AttachmentStore,
    now: float | None = None,
) -> dict[str, dict[str, Any]]:
    """Bounded read-only in-memory preview fallback for cold local misses.

    Never writes SQLite (preserves single-writer flock discipline); enqueues
    all missing existing previewable ids to the background worker for durable
    storage. Reuses ``files_service.stat_path`` (already cached for ``_exists``)
    so missing or oversized files never pay denylist or open() overhead.
    """
    missing_ids: list[str] = []
    fast_candidates: list[tuple[library_index.Asset, Path]] = []
    for asset in assets:
        if asset.remote is not None or asset.kind not in library_previews.PREVIEWABLE_KINDS:
            continue
        if asset.id in stored:
            continue
        local_path = (
            attachments.path_for(asset.digest)
            if asset.digest
            else (Path(asset.path) if asset.path else None)
        )
        if local_path is None:
            continue
        facts = files_service.stat_path(str(local_path), now=now)
        if not facts.exists or facts.size is None:
            continue
        missing_ids.append(asset.id)
        if (
            len(fast_candidates) < _FAST_PREVIEW_MAX_ROWS
            and facts.size <= library_previews.MAX_FAST_FILE_BYTES
            and library_previews.is_fast_previewable(asset.kind, asset.derived_name)
        ):
            fast_candidates.append((asset, local_path))
    if missing_ids:
        with suppress(Exception):
            worker = ensure_started(config)
            enqueue = getattr(worker, "enqueue_previews", None)
            if callable(enqueue):
                enqueue(missing_ids, priority=True)
    if not fast_candidates:
        return {}
    deny = files_service.make_deny(config)
    deadline = time.monotonic() + _FAST_PREVIEW_BUDGET_S
    ephemeral: dict[str, dict[str, Any]] = {}
    for asset, local_path in fast_candidates:
        if time.monotonic() >= deadline:
            break
        extracted = library_previews.extract_preview(
            local_path,
            asset.kind,
            asset.derived_name,
            config_dir=config,
            deny=deny,
            allow_heavy=False,
        )
        if extracted is not None:
            ephemeral[asset.id] = {
                "snippet": extracted.snippet,
                "meta": extracted.meta,
                "pages": extracted.pages,
                "has_thumb": False,
            }
    return ephemeral


def _occurrence_row(
    occurrence: library_index.Occurrence, asset: library_index.Asset
) -> dict[str, Any]:
    # ``intent``/``tool`` are carried on the occurrence from the scan record; the
    # index currently keeps tool but not intent, so a missing value is honest.
    return {
        "session_id": occurrence.session_id,
        "session_title": occurrence.title,
        "origin": occurrence.origin,
        "tool": occurrence.tool,
        "at": occurrence.last_ts,
        "intent": occurrence.intent,
        # The message ordinals are provenance: a surface can jump back to the
        # exact turn that mentioned or produced the asset, not merely the file.
        "first_seq": occurrence.first_seq,
        "last_seq": occurrence.last_seq,
        "child_id": occurrence.child_id,
        "label": occurrence.label,
    }


def _row(
    config_dir: Path,
    asset: library_index.Asset,
    metadata: dict[str, Any] | None,
    tags: list[dict[str, Any]],
    primary: str | None,
    chat: dict[str, Any] | None,
    *,
    display: bool,
    home: str,
    stored_preview: dict[str, Any] | None = None,
    attachments: AttachmentStore | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    name = _effective(metadata, asset.derived_name, "name")
    description = _effective(metadata, "", "description")
    shown = (
        files_service.display_path(asset.path, "", home)
        if asset.path
        else (asset.derived_name or "")
    )
    organized = None
    if metadata and metadata.get("organized_at"):
        organized = {
            "at": metadata["organized_at"],
            "by": metadata.get("organized_by"),
            "confidence": metadata.get("confidence"),
        }
    return {
        "id": asset.id,
        "ref": {
            "type": asset.ref_type,
            # ``display=True`` is the phone/mesh projection: the absolute spelling
            # never leaves the desktop, and the display form still names the file.
            "path": None if display else asset.path,
            "display_path": shown,
            "digest": asset.digest,
            "content_type": asset.content_type,
        },
        "name": name,
        "derived_name": asset.derived_name,
        "description": description,
        "kind": asset.kind,
        "category": asset.category,
        "origin": asset.origin,
        "origin_group": asset.origin_group,
        "origins": list(asset.origins),
        "tags": [
            {"id": tag["id"], "name": tag["name"], "category": tag["category"]} for tag in tags
        ],
        "primary_tag": primary,
        "size_bytes": asset.size_bytes,
        "width": asset.width,
        "height": asset.height,
        "duration_s": asset.duration_s,
        "created_at": asset.first_ts,
        "modified_at": asset.last_ts,
        "last_seen_at": asset.last_ts,
        "exists": _exists(config_dir, asset, attachments=attachments, now=now),
        "highlighted": asset.highlighted,
        "highlight_why": None,
        "occurrences": [_occurrence_row(occurrence, asset) for occurrence in asset.occurrences],
        "session_count": asset.session_count,
        "chat": chat,
        "preview": _preview(asset, stored_preview),
        "organized": organized,
        "locked": bool(metadata.get("locked")) if metadata else False,
        "favorite": bool(metadata.get("favorite")) if metadata else False,
        "archived": bool(metadata.get("archived")) if metadata else False,
        # Remote files parity §5: every occurrence is a peer session's. ``ref.path`` is
        # then null by construction; the content route fetches through the owner.
        "remote": dict(asset.remote) if asset.remote is not None else None,
    }


def _chat_projection(
    config_dir: Path, store: MetadataStore, asset_id: str
) -> dict[str, Any] | None:
    link = store.chat(asset_id)
    if not link:
        return None
    session_id = str(link.get("session_id") or "")
    session_dir = config_dir / "sessions" / session_id
    if not SESSION_ID_SHAPE.match(session_id) or not session_dir.is_dir():
        # A deleted conversation must not leave a dead chip on the row.
        store.clear_chat(asset_id)
        return None
    return {
        "session_id": session_id,
        "title": _session_title(session_dir),
        "updated_at": float(link.get("last_used_at") or 0.0),
    }


def _session_title(session_dir: Path) -> str:
    """The stored title, never a transcript scan.

    ``resume.session_name`` falls back to scanning the journal and costs a cold
    2-6 s on the first call; a list/detail request cannot pay that per row. A
    session with no title sidecar shows its id here, while occurrence titles
    take the same stored title and fall back to the scanner's opening-line
    capture only for a session that was never titled.
    """
    try:
        from local_operator import resume

        return resume.stored_session_title(session_dir) or session_dir.name
    except Exception:  # noqa: BLE001 - a title is a label, never a request failure
        return session_dir.name


def _metadata_for(
    store: MetadataStore, assets: list[library_index.Asset]
) -> dict[str, dict[str, Any]]:
    found = store.assets(asset.id for asset in assets)
    # ``store.assets`` returns only existing rows; a row absent from SQLite is
    # simply still derived, which the projection already handles.
    return found


def _is_final(asset: library_index.Asset) -> bool:
    """The operator's kept set; defined beside the index it is written into."""
    return library_store.is_final(asset)


def _cursor(query: Query, revision: int, offset: int) -> str:
    return f"{query.fingerprint()}.{revision}.{offset}"


def _read_cursor(cursor: str, query: Query, revision: int) -> tuple[int, bool]:
    parts = cursor.split(".")
    if len(parts) != 3 or not parts[0] or not parts[1].isdigit() or not parts[2].isdigit():
        raise InvalidCursor(cursor[:80])
    if parts[0] != query.fingerprint():
        raise InvalidCursor(cursor[:80])
    if int(parts[1]) != revision:
        # The catalog moved between pages. Restart at the top rather than skip
        # rows; every other list surface in this codebase uses this rule.
        return 0, True
    return int(parts[2]), False


def empty_listing(state: str = "ready") -> dict[str, Any]:
    return {
        "state": state,
        "revision": 0,
        "total": 0,
        "counts": {"category": {}, "origin_group": {}, "kind": {}},
        "tags": [],
        "rows": [],
        "next_cursor": None,
        "cursor_reset": False,
        "scan": {"sessions_total": 0, "sessions_scanned": 0},
    }


def _scoped_tags(
    tags: list[dict[str, Any]], tag_map: dict[str, list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    """Tag vocabulary of the scoped asset set, with counts within that scope.

    ``MetadataStore.list_tags`` counts every asset in the store, so a final
    listing would otherwise advertise tags only scratch assets carry.
    """
    used: dict[str, int] = {}
    for asset_tags in tag_map.values():
        for tag in asset_tags:
            used[tag["id"]] = used.get(tag["id"], 0) + 1
    return [{**tag, "count": used[tag["id"]]} for tag in tags if tag["id"] in used]


#: How long a failed recovery suppresses the next attempt. A persistently
#: unreadable file (a bad sector, a full disk) would otherwise run DROP/CREATE
#: on every request, and the recovery itself is the hammer.
RECOVERY_COOLDOWN_S: Final = 5.0
#: One bounded wait before the list retries an index it could not read. Long
#: enough for a concurrent writer's DDL to commit, short enough not to stall a
#: request that is about to be answered from a rebuilt index anyway.
INDEX_RETRY_S: Final = 0.05

_RECOVERY_ATTEMPTS: dict[str, float] = {}
_RECOVERY_LOCK = threading.Lock()


def _recover_index(config: Path) -> bool:
    """One rebuild attempt after a corrupt derived index. Never raises.

    Derived tables are discardable by design; this is the path that makes that
    true at runtime instead of only in the module docstring. Metadata is
    untouched, so names and tags survive. ``ensure_started`` then backfills,
    because recovery resets ``backfill_done``.

    A failed attempt suppresses the next one for :data:`RECOVERY_COOLDOWN_S`:
    the caller turns that into the typed 503, which is the honest answer while
    the file is unreadable, and the cooldown is what stops every request from
    re-running the DDL.
    """
    key = str(Path(config).resolve())
    now = time.monotonic()
    with _RECOVERY_LOCK:
        last = _RECOVERY_ATTEMPTS.get(key)
        if last is not None and now - last < RECOVERY_COOLDOWN_S:
            return False
        _RECOVERY_ATTEMPTS[key] = now
    try:
        if not LibraryStore(config).recover_derived():
            return False
        # Wake it: the worker may be parked on the 6 h idle timeout, and a
        # rebuilt index would otherwise stay empty until that tick.
        ensure_started(config).wake()
        return True
    except Exception:  # noqa: BLE001 - a failed recovery is a typed refusal
        logger.warning("library: index recovery failed", exc_info=True)
        return False


def list_assets(
    config_dir: str | Path,
    query: Query,
    *,
    display: bool = False,
    home: str | None = None,
    budget_s: float | None = library_index.DEFAULT_BUDGET_S,
) -> dict[str, Any]:
    """The whole answer for one list request. Blocking.

    ``budget_s`` is accepted and IGNORED: it used to bound a session scan on the
    request path, and there is no longer a scan here. The parameter stays so a
    caller written against the old signature keeps working; removing it would
    turn a build-on-read budget into an ImportError at the call site.
    """
    del budget_s
    config = Path(config_dir)
    home = home or str(Path.home())
    # TUI and phone callers reach the service without the server lifespan, so
    # the index has to be able to start from a read. Idempotent and cheap.
    ensure_started(config)
    store = LibraryStore(config)

    def attempt() -> dict[str, Any]:
        return _list(config, store, query, display=display, home=home)

    try:
        return attempt()
    except library_store.IndexUnavailable:
        # A torn page or a table a concurrent recovery is dropping is transient:
        # one bounded wait, then one retry, before declaring the index unreadable.
        time.sleep(INDEX_RETRY_S)
        try:
            return attempt()
        except library_store.IndexUnavailable as error:
            if not getattr(error, "corrupt", True):
                # A busy lock or an I/O hiccup is not damage: rebuilding here
                # would DISCARD a healthy index to answer a transient error.
                # The typed refusal is the honest answer; the caller retries.
                raise LibraryUnavailable(str(config)) from None
            # Still unreadable: the derived file is rebuildable by contract. One
            # recovery, then an empty BUILDING page the indexer repopulates; a
            # failed recovery is a 503, never a 500.
            logger.warning("library: derived index unreadable; rebuilding", exc_info=True)
            if not _recover_index(config):
                raise LibraryUnavailable(str(config)) from None
            return empty_listing("building")


def librarian_stats(config_dir: str | Path) -> dict[str, Any]:
    """O(1) catalog total + unorganized count + state for ``/v1/desktop/librarian``."""
    config = Path(config_dir)
    ensure_started(config)
    store = LibraryStore(config)
    try:
        return store.librarian_counts()
    except library_store.IndexUnavailable:
        time.sleep(INDEX_RETRY_S)
        try:
            return store.librarian_counts()
        except library_store.IndexUnavailable as error:
            if getattr(error, "corrupt", True) and _recover_index(config):
                return {"total": 0, "unorganized": 0, "state": "building"}
            raise LibraryUnavailable(str(config)) from None


def _list(
    config: Path,
    store: LibraryStore,
    query: Query,
    *,
    display: bool,
    home: str,
) -> dict[str, Any]:
    # Single read snapshot: revision, cursor check, page rows, capped
    # occurrences, metadata, tags, primary tags, chats, previews, counts,
    # tag vocabulary, and build progress all come from ONE SQLite connection.
    def _resolve(revision: int) -> tuple[int, bool]:
        if not query.cursor:
            return 0, False
        return _read_cursor(query.cursor, query, revision)

    bundle = store.list_bundle(
        query,
        offset=0,
        limit=query.limit,
        occurrence_cap=LIST_OCCURRENCE_CAP,
        cursor_resolver=_resolve,
    )
    attachments = AttachmentStore(config / "attachments")
    clock = time.monotonic()
    ephemeral_previews = _cold_fast_previews(
        config, bundle.assets, bundle.previews, attachments=attachments, now=clock
    )
    stale_chats: list[str] = []
    rows: list[dict[str, Any]] = []
    for asset in bundle.assets:
        chat = None
        link = bundle.chats.get(asset.id)
        if link:
            session_id = str(link.get("session_id") or "")
            session_dir = config / "sessions" / session_id
            if SESSION_ID_SHAPE.match(session_id) and session_dir.is_dir():
                chat = {
                    "session_id": session_id,
                    "title": _session_title(session_dir),
                    "updated_at": float(link.get("last_used_at") or 0.0),
                }
            else:
                stale_chats.append(asset.id)
        stored_preview = bundle.previews.get(asset.id) or ephemeral_previews.get(asset.id)
        rows.append(
            _row(
                config,
                asset,
                bundle.metas.get(asset.id),
                bundle.tag_map.get(asset.id, []),
                bundle.primary_map.get(asset.id),
                chat,
                display=display,
                home=home,
                stored_preview=stored_preview,
                attachments=attachments,
                now=clock,
            )
        )
    if stale_chats:
        metadata = MetadataStore(config)
        for stale_id in stale_chats:
            metadata.clear_chat(stale_id)
    next_offset = bundle.offset + query.limit
    return {
        "state": bundle.state,
        "revision": bundle.revision,
        "total": bundle.total,
        # Counts are wide within the request's scope on purpose: the filter rail
        # must not empty itself while the user is narrowing a search. They come
        # from ``idx_counts``, which triggers keep exact as rows move.
        "counts": bundle.counts,
        "tags": bundle.tags,
        "rows": rows,
        "next_cursor": (
            _cursor(query, bundle.revision, next_offset) if next_offset < bundle.total else None
        ),
        "cursor_reset": bundle.cursor_reset,
        "scan": {
            "sessions_total": bundle.sessions_total,
            "sessions_scanned": bundle.sessions_scanned,
        },
    }


def get_asset(
    config_dir: str | Path,
    asset_id: str,
    *,
    display: bool = False,
    home: str | None = None,
) -> dict[str, Any]:
    """One asset row with its tags, chat and preview. Raises :class:`AssetNotFound`.

    Pure read: never inserts a derived stub into authoritative ``assets``.
    """
    if not identity.is_asset_id(asset_id):
        raise AssetNotFound(asset_id)
    config = Path(config_dir)
    home = home or str(Path.home())
    try:
        bundle = LibraryStore(config).asset_detail_bundle(
            asset_id, occurrence_cap=DETAIL_OCCURRENCE_CAP
        )
    except library_store.IndexUnavailable as error:
        if error.corrupt:
            _recover_index(config)
        raise LibraryUnavailable(asset_id) from None
    if bundle is None:
        raise AssetNotFound(asset_id)
    chat = None
    if bundle.chat:
        session_id = str(bundle.chat.get("session_id") or "")
        session_dir = config / "sessions" / session_id
        if SESSION_ID_SHAPE.match(session_id) and session_dir.is_dir():
            chat = {
                "session_id": session_id,
                "title": _session_title(session_dir),
                "updated_at": float(bundle.chat.get("last_used_at") or 0.0),
            }
        else:
            MetadataStore(config).clear_chat(asset_id)
    attachments = AttachmentStore(config / "attachments")
    stored_preview = bundle.preview
    if stored_preview is None:
        ephemeral = _cold_fast_previews(config, [bundle.asset], {}, attachments=attachments)
        stored_preview = ephemeral.get(asset_id)
    return _row(
        config,
        bundle.asset,
        bundle.metadata,
        bundle.tags,
        bundle.primary,
        chat,
        display=display,
        home=home,
        stored_preview=stored_preview,
        attachments=attachments,
    )


# ---------------------------------------------------------------------------
# Metadata writes
# ---------------------------------------------------------------------------


def _known_asset(
    config_dir: Path, asset_id: str, *, ensure_metadata: bool = True
) -> library_index.Asset:
    """Resolve an id against the derived catalog; writes may not invent assets.

    A syntactically valid id that names nothing is a 404, not a metadata row:
    otherwise a typo would create a permanent orphan the Librarian keeps seeing.
    ``ensure_metadata=True`` creates the ``assets`` row lazily at real write
    boundaries; read-only/delete helpers pass ``ensure_metadata=False``.
    """
    if not identity.is_asset_id(asset_id):
        raise AssetNotFound(asset_id)
    try:
        asset = LibraryStore(config_dir).asset(asset_id, occurrence_cap=0)
    except library_store.IndexUnavailable as error:
        if error.corrupt:
            _recover_index(config_dir)
        raise LibraryUnavailable(asset_id) from None
    if asset is None:
        raise AssetNotFound(asset_id)
    if ensure_metadata:
        MetadataStore(config_dir).ensure_asset(asset_id, asset.key, derived_name=asset.derived_name)
    return asset


def update_asset(
    config_dir: str | Path,
    asset_id: str,
    fields: dict[str, Any],
    *,
    actor: str = "user",
    source: str | None = None,
    confidence: float | None = None,
) -> dict[str, Any]:
    """Apply editable metadata. Records an edit row; returns the refreshed row.

    ``source`` defaults to ``actor``: a caller that names the writer but omits
    the provenance must not accidentally claim a USER edit and outrank a user's
    own value. The route passes both explicitly; the tool passes both.
    """
    config = Path(config_dir)
    _known_asset(config, asset_id)
    source = source or actor
    if source not in FIELD_SOURCES:
        raise TagRefused("bad_source", source)
    if actor not in ("user", "librarian", "agent", "system"):
        raise TagRefused("bad_actor", actor)
    cleaned: dict[str, Any] = {}
    for name in ("name", "description"):
        if name in fields:
            value = fields[name]
            if value is not None and not isinstance(value, str):
                raise TagRefused(f"bad_{name}", str(value)[:40])
            cleaned[name] = value
    for name in ("favorite", "locked", "archived"):
        if name in fields:
            value = fields[name]
            if not isinstance(value, bool):
                raise TagRefused(f"bad_{name}", str(value)[:40])
            cleaned[name] = value
    if "organized" in fields:
        value = fields["organized"]
        if not isinstance(value, bool):
            raise TagRefused("bad_organized", str(value)[:40])
        if value:
            cleaned["organized_at"] = time.time()
            cleaned["organized_by"] = actor
            if confidence is not None:
                cleaned["confidence"] = confidence
        else:
            cleaned["organized_at"] = None
            cleaned["organized_by"] = None
            cleaned["confidence"] = None
    if not cleaned:
        return get_asset(config, asset_id)
    if actor == "librarian" and ("name" in cleaned or "description" in cleaned):
        # Applying metadata IS the organization the daily run is measured by;
        # a row the Librarian only favorited is not "organized".
        cleaned["organized_at"] = time.time()
        cleaned["organized_by"] = actor
        if confidence is not None:
            cleaned["confidence"] = confidence
    store = MetadataStore(config)
    store.update_fields(asset_id, cleaned, actor=actor, source=source)
    return get_asset(config, asset_id)


def set_tags(
    config_dir: str | Path,
    asset_id: str,
    tag_ids: list[str],
    primary: str | None = None,
    *,
    actor: str = "user",
    source: str | None = None,
    confidence: float | None = None,
) -> dict[str, Any]:
    """Replace an asset's tag set and return the refreshed row.

    ``source`` defaults to ``actor`` for the same reason as :func:`update_asset`.
    """
    config = Path(config_dir)
    _known_asset(config, asset_id, ensure_metadata=True)
    store = MetadataStore(config)
    store.set_asset_tags(
        asset_id,
        tag_ids,
        primary=primary,
        actor=actor,
        source=source or actor,
        confidence=confidence,
        # Her tag set IS organizing work (the same rule update_asset applies to a
        # name/description); an EMPTY set is a clear, which organizes nothing
        # and, for the same reason, un-organizes nothing.
        mark_organized=actor == "librarian" and bool(tag_ids),
    )
    return get_asset(config, asset_id)


def chat_link(config_dir: str | Path, asset_id: str) -> dict[str, Any] | None:
    config = Path(config_dir)
    _known_asset(config, asset_id, ensure_metadata=False)
    return _chat_projection(config, MetadataStore(config), asset_id)


def set_chat_link(config_dir: str | Path, asset_id: str, session_id: str) -> dict[str, Any]:
    """Record a chat link after the caller has created a REAL session.

    The route is not a session-creation path: it verifies the directory exists
    and the id has the session shape, then stores the link. That keeps one
    creation path per surface (and no second runner in the library route).
    """
    config = Path(config_dir)
    _known_asset(config, asset_id, ensure_metadata=True)
    if not SESSION_ID_SHAPE.match(session_id or ""):
        raise TagRefused("bad_session_id", (session_id or "")[:40])
    if not (config / "sessions" / session_id).is_dir():
        raise TagRefused("session_not_found", session_id)
    MetadataStore(config).set_chat(asset_id, session_id)
    return _chat_projection(config, MetadataStore(config), asset_id) or {}


def clear_chat_link(config_dir: str | Path, asset_id: str) -> bool:
    config = Path(config_dir)
    _known_asset(config, asset_id, ensure_metadata=False)
    return MetadataStore(config).clear_chat(asset_id)


# ---------------------------------------------------------------------------
# Content and thumbnails
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContentRef:
    path: Path
    content_type: str
    name: str
    digest: bool = False
    modified_at: float = 0.0
    #: The bytes are this device's copy of ANOTHER device's file (the remote-files
    #: cache), so ``content_type`` is the owner's declaration, not ours. The
    #: content route must serve it the way it serves an uncached remote open.
    remote: bool = False
    #: Resolved file size from the worker-thread ``stat()`` so async routes never
    #: call ``Path.stat()`` on the event loop.
    size_bytes: int | None = None
    #: Decoded bytes when the stored digest blob is zstd-compressed on disk and
    #: cannot be streamed directly from ``path``.
    data: bytes | None = None
    #: Content hash of the served representation (for ETag / revalidation).
    etag: str | None = None


def _catalog_asset(config: Path, asset_id: str) -> library_index.Asset:
    """Resolve an id header for content/waveform reads without fetching occurrences."""
    if not identity.is_asset_id(asset_id):
        raise AssetNotFound(asset_id)
    try:
        asset = LibraryStore(config).asset(asset_id, occurrence_cap=0)
    except library_store.IndexUnavailable as error:
        if error.corrupt:
            _recover_index(config)
        raise LibraryUnavailable(asset_id) from None
    if asset is None:
        raise AssetNotFound(asset_id)
    return asset


def _resolve_content_for_asset(config: Path, asset: library_index.Asset) -> ContentRef:
    """Resolve a previously loaded asset header to local bytes without re-querying SQLite."""
    name = asset.derived_name or asset.id
    if asset.digest:
        root = AttachmentStore(config / "attachments")
        desc = root.describe_blob(asset.digest)
        if desc is None:
            from local_operator.remote_files.cache import cache_root

            cached = cache_root(config) / f"{asset.digest}.bin"
            try:
                cached_info = cached.stat()
                cached_reg = stat.S_ISREG(cached_info.st_mode)
            except OSError:
                cached_info = None
                cached_reg = False
            if cached_reg and cached_info is not None:
                cached_desc = AttachmentStore(cache_root(config)).describe_blob(asset.digest)
                cached_mime = (
                    cached_desc.mime_type
                    if cached_desc is not None and cached_desc.tier == "lossy"
                    else asset.content_type
                )
                # Thumbnails and waveforms read the cached bytes without dialing;
                # the content ROUTE sees ``remote`` and takes the remote path.
                return ContentRef(
                    path=cached,
                    content_type=cached_mime,
                    name=name,
                    digest=True,
                    modified_at=cached_info.st_mtime,
                    remote=True,
                    size_bytes=cached_info.st_size,
                )
            elif _remote_occurrence(config, asset.id) is not None:
                # Not here; a peer session holds it. The ROUTE fetches (async, §1),
                # never this resolver, so a thumbnail or list read can never dial.
                raise ContentUnavailable("content_remote")
            else:
                raise ContentUnavailable("content_missing")
        # Lossy WebP transcoding changes the stored format while leaving the
        # indexed SQLite metadata untouched, so the sidecar's MIME must win.
        effective_mime = desc.mime_type if desc.tier == "lossy" else asset.content_type
        if desc.encoding == "zstd":
            resolved = root.get_bytes(asset.digest)
            if resolved is None:
                raise ContentUnavailable("content_missing")
            decoded, _decoded_mime = resolved
            try:
                mtime = desc.path.stat().st_mtime
            except OSError:
                mtime = 0.0
            return ContentRef(
                path=desc.path,
                content_type=effective_mime,
                name=name,
                digest=True,
                modified_at=mtime,
                size_bytes=len(decoded),
                data=decoded,
                etag=desc.expected_disk_sha256,
            )
        # Raw & lossy-WebP blobs stream directly from disk after verifying the
        # physical bytes against expected_disk_sha256 (64-hex stored_sha256 or
        # legacy 32-hex digest prefix).
        try:
            before = desc.path.stat()
            if not stat.S_ISREG(before.st_mode):
                raise ContentUnavailable("content_missing")
            hasher = hashlib.sha256()
            with desc.path.open("rb") as handle:
                while chunk := handle.read(1 << 20):
                    hasher.update(chunk)
            after = desc.path.stat()
        except OSError:
            raise ContentUnavailable("content_missing") from None
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ):
            raise ContentUnavailable("content_missing")
        computed_sha = hasher.hexdigest()
        if not desc.matches_disk_sha256(computed_sha):
            raise ContentUnavailable("content_missing")
        return ContentRef(
            path=desc.path,
            content_type=effective_mime,
            name=name,
            digest=True,
            modified_at=after.st_mtime,
            size_bytes=after.st_size,
            etag=computed_sha,
        )
    if not asset.path:
        if asset.key.startswith("r:"):
            raise ContentUnavailable("content_remote")
        raise ContentUnavailable("content_missing")
    # Re-check the sensitive-path denylist on EVERY read. A path that passed
    # when it was indexed can become sensitive later (a config dir moved, a
    # symlink swapped); the indexed set is the only path the route may serve.
    deny = files_service.make_deny(config)
    if deny(asset.path):
        raise ContentUnavailable("content_denied")
    try:
        info = os.stat(asset.path)
    except OSError:
        raise ContentUnavailable("content_missing") from None
    if not stat.S_ISREG(info.st_mode):
        raise ContentUnavailable("content_missing")
    if os.path.realpath(asset.path) != identity.path_key(asset.path)[2:]:
        # The indexed spelling no longer resolves to the indexed file.
        raise ContentUnavailable("content_missing")
    return ContentRef(
        path=Path(asset.path),
        content_type=asset.content_type,
        name=name,
        digest=False,
        modified_at=info.st_mtime,
        size_bytes=info.st_size,
    )


def resolve_content(config_dir: str | Path, asset_id: str) -> ContentRef:
    """Resolve an asset id to bytes ON THIS DEVICE. Never accepts a caller path."""
    config = Path(config_dir)
    asset = _catalog_asset(config, asset_id)
    return _resolve_content_for_asset(config, asset)


def _remote_occurrence(config: Path, asset_id: str) -> dict[str, Any] | None:
    """One peer occurrence of ``asset_id`` (``session_id``, ``child_id``,
    ``origin_device``, ``remote_file_id``), or ``None``. Index read only."""
    try:
        with LibraryStore(config).read() as connection:
            row = connection.execute(
                "SELECT session_id, child_id, origin_device, remote_file_id FROM "
                "idx_occurrences WHERE asset_id = ? AND origin_device != '' "
                "ORDER BY last_ts DESC LIMIT 1",
                (asset_id,),
            ).fetchone()
    except library_store.IndexUnavailable:
        return None
    return dict(row) if row is not None else None


def remote_occurrence(config_dir: str | Path, asset_id: str) -> dict[str, Any] | None:
    return _remote_occurrence(Path(config_dir), asset_id)


def thumbnail(config_dir: str | Path, asset_id: str, width: int = THUMB_MAX_WIDTH) -> ContentRef:
    """Best-effort raster thumbnail (images + cached OOXML ``docProps/thumbnail``).

    Single SQLite read: fetches asset header + ``idx_thumbnails`` together and
    never fetches ``idx_occurrences``. NEVER resizes inline: a live cached WebP
    (or raw JPEG/PNG for OOXML when Pillow is absent) is served immediately;
    cold images return the original while nudging the background worker.
    """
    config = Path(config_dir)
    width = max(1, min(int(width), THUMB_MAX_WIDTH))
    if not identity.is_asset_id(asset_id):
        raise AssetNotFound(asset_id)
    store = LibraryStore(config)
    try:
        lookup = store.thumb_lookup(asset_id, width)
    except library_store.IndexUnavailable as error:
        if error.corrupt:
            _recover_index(config)
        raise LibraryUnavailable(asset_id) from None
    if lookup is None:
        raise AssetNotFound(asset_id)
    asset = lookup.asset
    if lookup.live_path is not None:
        try:
            info = lookup.live_path.stat()
        except OSError:
            info = None
        if info is not None and stat.S_ISREG(info.st_mode):
            ext = lookup.live_path.suffix or ".webp"
            return ContentRef(
                path=lookup.live_path,
                content_type=lookup.live_content_type or "image/webp",
                name=f"{Path(asset.derived_name or asset.id).stem}{ext}",
                digest=asset.digest is not None,
                modified_at=info.st_mtime,
                size_bytes=info.st_size,
            )
    if asset.kind != "image":
        raise ContentUnavailable("not_an_image")
    ensure_started(config).enqueue_thumbnail(asset_id, width)
    try:
        return _resolve_content_for_asset(config, asset)
    except ContentUnavailable as error:
        # A peer's image whose bytes are not here yet is the designed 404 (the card
        # shows its glyph): a thumbnail read never dials the owner (§5, I5-2).
        if error.code == "content_remote":
            raise ContentUnavailable("content_missing") from None
        raise


def _waveform_shape(raw: Any) -> dict[str, Any] | None:
    """A ``{version, bars, peaks}`` payload that is safe to hand a renderer, or ``None``.

    Validated on READ (the cache is a file on disk, not a value this process holds):
    exactly ``PEAK_BARS`` finite numbers in 0..1 under the frozen version. A damaged or
    stale cache answers ``None`` and is recomputed; a damaged SIDECAR is the attachment
    store's own validator (``AttachmentStore.get_peaks``), which this mirrors.
    """
    from local_operator.audiogen.peaks import PEAK_BARS, PEAKS_VERSION

    if not isinstance(raw, dict):
        return None
    version, bars, peaks = raw.get("version"), raw.get("bars"), raw.get("peaks")
    if isinstance(bars, bool) or not isinstance(bars, int) or isinstance(version, bool):
        return None
    if version != PEAKS_VERSION or bars != PEAK_BARS or not isinstance(peaks, list):
        return None
    if len(peaks) != bars:
        return None
    values: list[float] = []
    for value in peaks:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        number = float(value)
        if not math.isfinite(number) or number < 0.0 or number > 1.0:
            return None
        values.append(number)
    return {"version": version, "bars": bars, "peaks": values}


def _decode_peaks_bounded(raw: bytes) -> list[float] | None:
    """Peaks for ``raw``, decoded in a CHILD process under the recovery module's bounds.

    A native codec cannot be interrupted inside this process: a malformed clip could pin
    an HTTP worker for good. ``audiogen.recovery`` already owns exactly this problem for
    legacy attachment repair -- an input cap in the child, a deadline in the parent, and
    no fabricated silence on failure -- so its module entry point is reused rather than
    a second decoder being written here. ``None`` is the honest "no waveform".

    The decode also takes the recovery module's ONE decode slot: a Library grid of path
    audio assets asks for many waveforms at once, and without the slot each tile would
    spawn its own interpreter (measured 1.71 s wall each). A caller that cannot get the
    slot within the same deadline answers its own no-waveform 404 instead.
    """
    from local_operator.audiogen.peaks import PEAK_BARS
    from local_operator.audiogen.recovery import (
        MAX_RECOVERY_BYTES,
        RECOVERY_TIMEOUT_SECONDS,
        decode_slot,
        release_decode_slot,
    )

    if not raw or len(raw) > MAX_RECOVERY_BYTES:
        return None
    if not decode_slot():
        logger.debug("library: no decoder slot within the deadline; answering no-waveform")
        return None
    try:
        result = subprocess.run(
            [sys.executable, "-m", "local_operator.audiogen.recovery"],
            input=raw,
            capture_output=True,
            timeout=RECOVERY_TIMEOUT_SECONDS,
            check=True,
        )
        payload = json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        logger.debug("library: bounded decode unavailable", exc_info=True)
        return None
    finally:
        release_decode_slot()
    if not isinstance(payload, list) or len(payload) != PEAK_BARS:
        return None
    peaks: list[float] = []
    for value in payload:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        number = float(value)
        # The same 0..1/finite rule the sidecar and cache readers enforce: the child
        # clamps today, but a decoder is not the place a renderer's contract lives.
        if not math.isfinite(number) or number < 0.0 or number > 1.0:
            return None
        peaks.append(number)
    return peaks


def waveform(config_dir: str | Path, asset_id: str) -> dict[str, Any]:
    """``{version, bars, peaks}`` for one audio asset. See the module docstring's rule.

    NO RENDERER EVER DECODES AUDIO (``audiogen.peaks``): peaks are computed once and
    read afterwards. Two kinds of asset, two sources of truth:

    * digest-backed -- the bytes live in the content-addressed store, so the
      ``<digest>.peaks.json`` sidecar written at creation IS the answer; the bounded
      legacy repair behind ``waveform_payload`` covers artifacts stored before a
      decoder was installed.
    * path-backed -- an indexed user file has no sidecar, so the first request decodes
      it ONCE and caches the payload under ``cache/library/peaks/<id>-<stamp>.json``
      (stamp = the source's mtime, the thumbnail cache's own invalidation key). The
      cache file is validated on read, so a stale/half-written one is recomputed
      rather than served.

    A refusal is ``ContentUnavailable`` -- an ordinary 404 on the route. There is no
    fabricated flat waveform: a surface draws its no-waveform state, exactly as a
    missing thumbnail degrades to a placeholder.
    """
    config = Path(config_dir)
    asset = _catalog_asset(config, asset_id)
    if asset.digest:
        # A digest sidecar is AUDIO's sidecar. An image or video digest asset may hold
        # a stale/foreign peaks file, and the repair path behind ``waveform_payload``
        # would spend the one decoder slot rejecting it; refuse before either.
        if asset.kind != "audio":
            raise ContentUnavailable("content_missing")
        from local_operator.audiogen.recovery import waveform_payload

        # The store validates its own sidecar; ``_waveform_shape`` re-imposes the
        # renderer's contract here, so the route and the path-asset cache serve the
        # same checked shape.
        payload = _waveform_shape(
            waveform_payload(AttachmentStore(config / "attachments"), asset.digest)
        )
        if payload is None:
            raise ContentUnavailable("content_missing")
        return payload

    source = _resolve_content_for_asset(config, asset)
    stamp = int(source.modified_at or 0)
    cache_dir = config / "cache" / "library" / "peaks"
    target = cache_dir / f"{asset.id}-{stamp}.json"
    try:
        cached = _waveform_shape(json.loads(target.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        cached = None
    if cached is not None:
        return cached

    from local_operator.audiogen.recovery import MAX_RECOVERY_BYTES

    try:
        if source.path.stat().st_size > MAX_RECOVERY_BYTES:
            # A partial decode of a truncated file would summarise the first seconds
            # as if they were the whole clip -- a wrong waveform is worse than none.
            raise ContentUnavailable("content_missing")
        raw = source.path.read_bytes()
    except OSError:
        raise ContentUnavailable("content_missing") from None
    peaks = _decode_peaks_bounded(raw)
    if peaks is None:
        raise ContentUnavailable("content_missing")
    from local_operator.audiogen.peaks import peaks_payload

    payload = peaks_payload(peaks)
    # Atomic: two grid renders can ask for the same waveform at once, and a
    # half-written JSON is a broken player, not a stale one (thumbnail's rule).
    # Those renders are threads of one process, so the temp is per WRITE.
    temp = unique_temp(target)
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        temp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        os.replace(temp, target)
    except OSError:
        # The payload is already in hand; a read-only cache is not a failed request.
        logger.debug("library: waveform cache write failed for %s", asset_id, exc_info=True)
        with suppress(OSError):
            temp.unlink(missing_ok=True)
    return payload


__all__ = [
    "AssetNotFound",
    "ContentRef",
    "ContentUnavailable",
    "DEFAULT_LIMIT",
    "DEFAULT_ORDER",
    "InvalidCursor",
    "InvalidFilter",
    "LibraryUnavailable",
    "MAX_LIMIT",
    "ORDERS",
    "Query",
    "SCOPES",
    "SORTS",
    "TAG_MODES",
    "THUMB_MAX_WIDTH",
    "chat_link",
    "clear_chat_link",
    "empty_listing",
    "get_asset",
    "librarian_stats",
    "list_assets",
    "parse_csv",
    "resolve_content",
    "set_chat_link",
    "set_tags",
    "thumbnail",
    "update_asset",
    "waveform",
]
