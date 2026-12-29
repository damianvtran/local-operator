"""Derived Library index tables: schema, SQL query builder and read projections.

WHY A SECOND SET OF TABLES IN THE SAME DATABASE. The catalog was rebuilt in
Python on every list request: 620 session journals scanned, 22,485 ``Asset``
objects constructed, filtered, sorted and counted by iteration. On the
operator's real config that measured 26.5 s cold and 2.8-9.5 s warm, and the
desktop grid polls. Everything here is DERIVED — the ``assets``/``asset_tags``
tables in :mod:`local_operator.library.metadata` stay authoritative and a
``DELETE FROM idx_*`` costs one rebuild, never a lost edit.

WHY THE SAME FILE. Two databases would need a two-phase write to keep a rename
or a tag change visible to search (the FTS table is fed from the effective
name), and a reader would need two connections per query. One file gives the
metadata triggers in :data:`_SCHEMA` atomicity for free: a user rename lands in
``assets``, the trigger rewrites ``idx_assets.effective_name`` and the FTS row
in the same transaction.

WHY FTS5 WITH A STANDALONE TABLE. Search used to be ``q.lower() in haystack``
over every row. The index keeps token-prefix semantics (see
:func:`fts_expression`), which is what a search-as-you-type box needs and what
the old substring match could not give in SQL; prefix matching is an intentional
behaviour change, documented at the function.

``idx_counts`` exists because the sidebar counts used to iterate the whole
catalog to produce six integers. Triggers keep it exact across inserts,
updates, deletes and ``is_final`` transitions, so a listing pays one indexed
primary-key lookup per bucket instead of a scan.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import shutil
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

from local_operator.atomic_files import is_link
from local_operator.library import classify, identity
from local_operator.library import index as library_index
from local_operator.library import previews as library_previews
from local_operator.library.atomic import unique_temp
from local_operator.library.metadata import (
    _KEEPERS,
    AUTHORITATIVE_TABLES,
    DB_DIRNAME,
    DB_FILENAME,
)
from local_operator.library.metadata import SCHEMA_VERSION as _METADATA_SCHEMA_VERSION
from local_operator.library.metadata import (
    MetadataStore,
    _keep_open,
    drop_foreign_siblings,
    release_keepers,
    schema_sql,
)
from local_operator.sqlite_file_identity import decode_stat, encode_stat

logger = logging.getLogger(__name__)

#: The derived schema. Derived tables only: v3 -> v4 migrates in place without
#: discarding existing occurrences/FTS/counts; older or future versions rebuild.
SCHEMA_VERSION: Final = 4

#: Bit position per raw origin in ``idx_assets.origins_mask``. Derived directly
#: from ``library_index.ORIGINS`` so the filter bitmask never drifts from scan.
ORIGIN_BITS: Final[dict[str, int]] = {
    name: 1 << index for index, name in enumerate(library_index.ORIGINS)
}


def origins_to_mask(origins: Iterable[str]) -> int:
    """Encode raw origin names as a SQLite integer bitmask."""
    mask = 0
    for origin in origins:
        mask |= ORIGIN_BITS.get(origin, 0)
    return mask


#: Re-exported for the indexer and for ``library doctor``-style callers.
DB_PATH_PARTS: Final = (DB_DIRNAME, DB_FILENAME)

#: The ``idx_state`` keys the service and the indexer agree on.
STATE_SCHEMA: Final = "schema_version"
STATE_REVISION: Final = "revision"
STATE_BACKFILL_DONE: Final = "backfill_done"
STATE_SESSIONS_TOTAL: Final = "sessions_total"
STATE_SESSIONS_SCANNED: Final = "sessions_scanned"
STATE_BUILT_AT: Final = "built_at"
STATE_LAST_RECONCILE: Final = "last_reconcile_at"
#: Set when recovery found the AUTHORITATIVE tables unreadable. Persisted so the
#: NEXT process cannot bootstrap an empty derived index and serve it as
#: "building" with every asset 404 (QA Q-R5-1).
STATE_RECOVERY_FAILED: Final = "recovery_failed"

#: Count buckets the sidebar asks for, and the scope each listing uses.
COUNT_SCOPES: Final = ("all", "final")
COUNT_BUCKETS: Final = ("category", "kind", "origin_group")

#: Token shape for the FTS query. ``[^\W_]+`` is "letters and digits" in any
#: script, which is the tokenizer's own rule, so a query token can never be
#: split into two MATCH terms by the indexer.
_Q_TOKEN: Final = re.compile(r"[^\W_]+", re.UNICODE)
#: A pasted paragraph is not a search. The cap keeps one request from building a
#: thousand-term MATCH expression (the route already caps the string at 256).
_MAX_Q_TERMS: Final = 16

#: The derived table whose presence proves the migration ran for the file a
#: connection has open. ``idx_sessions`` is the one every read touches first
#: (``reconcile`` opens with ``sessions()``), so its absence is the state that
#: used to surface as ``no such table: idx_sessions``.
_SCHEMA_SENTINEL: Final = "idx_sessions"


#: Incremental vacuum page budget and one-time conversion thresholds for
#: ``library/library.sqlite3``.
_INCREMENTAL_VACUUM_PAGES: Final = 2048
_FULL_VACUUM_MIN_FREELIST_BYTES: Final = 16 * 1024 * 1024
_FULL_VACUUM_MIN_FREELIST_RATIO: Final = 0.15
_FULL_VACUUM_MIN_FREE_DISK_BYTES: Final = 1024 * 1024 * 1024

#: One whole-database rebuild per process at a time. Two requests that both see
#: a broken file must not build two replacements and swap them in some order.
_REBUILD_LOCK: Final = threading.Lock()


class IndexUnavailable(RuntimeError):
    """The derived index cannot be read or written (corrupt, I/O, future schema).

    ``corrupt`` distinguishes the ONE class recovery may answer — damage to the
    file, where discarding the derived tables loses nothing — from transient
    failures (a busy lock, an I/O hiccup) that must NOT trigger a rebuild: the
    index is healthy and a rebuild would throw it away.
    """

    def __init__(self, message: str, *, corrupt: bool = True) -> None:
        super().__init__(message)
        self.corrupt = corrupt


#: ``SQLITE_CORRUPT`` and ``SQLITE_NOTADB``. BUSY (5) and IOERR (10) are
#: deliberately absent: they say "try again", not "this file is damaged".
_CORRUPT_CODES: Final = frozenset({11, 26})

#: The two primary codes that mean "try again": ``SQLITE_BUSY`` and
#: ``SQLITE_IOERR``. Only these license the one bounded reconnect in
#: :meth:`LibraryStore._connect`; a corrupt file, a constraint failure or any
#: other sqlite error surfaces unchanged. Extended codes are compared by their
#: low byte for the same reason as ``_CORRUPT_CODES``.
_TRANSIENT_CODES: Final = frozenset({5, 10})


def _is_corruption(error: sqlite3.Error) -> bool:
    code = getattr(error, "sqlite_errorcode", None)
    if code is not None:
        # CPython exposes EXTENDED codes (a constraint failure is 2067, not
        # 19), so compare the low byte: the primary code is what names damage.
        return (code & 0xFF) in _CORRUPT_CODES
    # Older SQLite builds do not expose ``sqlite_errorcode``; the message is the
    # only signal left, and only these two phrases mean damage.
    text = str(error).lower()
    return "malformed" in text or "not a database" in text


def _is_transient(error: sqlite3.Error) -> bool:
    """Whether this error is the retry class, never a damage claim.

    A missing code is not transient: older SQLite builds cannot distinguish a
    busy/IOERR condition from any other database failure here, and guessing from
    the message would make the retry predicate a second, substring-based copy of
    SQLite's own classification.
    """
    code = getattr(error, "sqlite_errorcode", None)
    return code is not None and (code & 0xFF) in _TRANSIENT_CODES


class ListingQuery(Protocol):
    """The subset of :class:`local_operator.library.service.Query` the SQL reads.

    Structural on purpose: ``store`` must not import ``service`` (the service
    imports this module), and a protocol keeps the filter list in one place
    instead of a converted copy that can silently drop a field.
    """

    # Read-only properties, not attributes: a Protocol with writable
    # attributes is invariant, and the frozen dataclass that satisfies it is not.
    @property
    def q(self) -> str: ...

    @property
    def categories(self) -> frozenset[str]: ...

    @property
    def kinds(self) -> frozenset[str]: ...

    @property
    def origin_groups(self) -> frozenset[str]: ...

    @property
    def origins(self) -> frozenset[str]: ...

    @property
    def tag(self) -> str | None: ...

    @property
    def tag_mode(self) -> str: ...

    @property
    def highlighted(self) -> bool | None: ...

    @property
    def organized(self) -> bool | None: ...

    @property
    def favorite(self) -> bool | None: ...

    @property
    def session(self) -> str | None: ...

    @property
    def session_ids(self) -> frozenset[str]: ...

    @property
    def scope(self) -> str: ...

    @property
    def sort(self) -> str: ...

    @property
    def order(self) -> str | None: ...

    @property
    def effective_order(self) -> str: ...

    @property
    def limit(self) -> int: ...

    @property
    def cursor(self) -> str | None: ...


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


def _count_statements(*, verb: str, row: str, sign: int) -> list[str]:
    """The ``idx_counts`` statements for one row transition.

    ``verb`` is ``insert`` (add at NEW), ``delete`` (subtract at OLD) or
    ``update`` (both: OLD's buckets leave, NEW's arrive — the only way an
    ``is_final`` transition can move a count between scopes for all three
    buckets without a per-column WHEN clause for each).
    """
    statements: list[str] = []
    for bucket, column in (
        ("category", "category"),
        ("kind", "kind"),
        ("origin_group", "origin_group"),
    ):
        for target_scope in COUNT_SCOPES:
            guard = " AND {row}.is_final = 1".format(row=row) if target_scope == "final" else ""
            if verb in ("insert", "update"):
                statements.append(
                    "INSERT INTO idx_counts(scope, bucket, value, n) "
                    "SELECT '{scope}', '{bucket}', {row}.{column}, {sign} "
                    "WHERE 1{guard} "
                    "ON CONFLICT(scope, bucket, value) DO UPDATE SET n = n + {sign};".format(
                        scope=target_scope,
                        bucket=bucket,
                        row=row,
                        column=column,
                        sign=sign,
                        guard=guard,
                    )
                )
            if verb in ("delete", "update"):
                statements.append(
                    "UPDATE idx_counts SET n = n - {sign} "
                    "WHERE scope = '{scope}' AND bucket = '{bucket}' "
                    "AND value = {row}.{column}{guard};".format(
                        scope=target_scope,
                        bucket=bucket,
                        row=row,
                        column=column,
                        sign=sign,
                        guard=guard,
                    )
                )
    # One sweep at the end of the trigger: a bucket that reached zero while the
    # row moved has left the vocabulary, and a zero row is a lie in JSON.
    statements.append("DELETE FROM idx_counts WHERE n <= 0;")
    return statements


def _fts_values(row: str) -> str:
    """The four FTS columns for a row of ``idx_assets``.

    ``name`` carries the effective name AND the derived file name: a rename must
    not make the original filename unfindable. They are equal on most rows, so
    the concat is conditional rather than a permanent duplication.
    """
    return (
        "CASE WHEN {row}.effective_name = {row}.derived_name "
        "THEN {row}.effective_name "
        "ELSE {row}.effective_name || ' ' || {row}.derived_name END, "
        "{row}.description, {row}.tag_names, {row}.session_titles, "
        # The absolute path, which the old haystack reached through
        # ``display_path``: a folder name like ``CameraRoll`` is a token of it,
        # and dropping the column silently made that search return nothing.
        "{row}.path"
    ).format(row=row)


def _schema_statements() -> list[str]:
    """Every DDL statement of the derived v4 schema, one statement per entry.

    Split into individual statements so :meth:`LibraryStore._migrate_v3_to_v4`
    can run them via ``connection.execute`` inside one ``BEGIN IMMEDIATE``
    transaction (``executescript`` implicitly commits before running).
    """
    return [
        """
CREATE TABLE IF NOT EXISTS idx_assets(
    asset_id TEXT PRIMARY KEY,
    key TEXT NOT NULL UNIQUE,
    path TEXT,
    digest TEXT,
    derived_name TEXT NOT NULL DEFAULT '',
    effective_name TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL DEFAULT 'other',
    kind TEXT NOT NULL DEFAULT 'other',
    content_type TEXT NOT NULL DEFAULT 'application/octet-stream',
    origin TEXT NOT NULL DEFAULT 'mentioned',
    origin_group TEXT NOT NULL DEFAULT 'mentioned',
    origins TEXT NOT NULL DEFAULT '[]',
    origins_mask INTEGER NOT NULL DEFAULT 0,
    highlighted INTEGER NOT NULL DEFAULT 0,
    favorite INTEGER NOT NULL DEFAULT 0,
    organized_at REAL,
    session_count INTEGER NOT NULL DEFAULT 0,
    size_bytes INTEGER,
    width INTEGER,
    height INTEGER,
    duration_s REAL,
    first_ts REAL NOT NULL DEFAULT 0,
    last_ts REAL NOT NULL DEFAULT 0,
    is_final INTEGER NOT NULL DEFAULT 0,
    tag_names TEXT NOT NULL DEFAULT '',
    session_titles TEXT NOT NULL DEFAULT '',
    -- Remote files parity §5 (schema 3): 1 iff EVERY occurrence is a peer
    -- session's, with the first such occurrence's device for the card's badge.
    remote INTEGER NOT NULL DEFAULT 0,
    remote_device TEXT NOT NULL DEFAULT '',
    remote_device_name TEXT NOT NULL DEFAULT '',
    indexed_at REAL NOT NULL
)
""",
        "CREATE INDEX IF NOT EXISTS idx_assets_recent ON idx_assets(last_ts DESC, asset_id DESC)",
        "CREATE INDEX IF NOT EXISTS idx_assets_final_recent "
        "ON idx_assets(is_final, last_ts DESC, asset_id DESC)",
        "CREATE INDEX IF NOT EXISTS idx_assets_category_recent "
        "ON idx_assets(category, last_ts DESC, asset_id DESC)",
        "CREATE INDEX IF NOT EXISTS idx_assets_final_category_recent "
        "ON idx_assets(is_final, category, last_ts DESC, asset_id DESC)",
        "CREATE INDEX IF NOT EXISTS idx_assets_name "
        "ON idx_assets(effective_name COLLATE NOCASE, asset_id)",
        "CREATE INDEX IF NOT EXISTS idx_assets_kind_name "
        "ON idx_assets(kind, effective_name COLLATE NOCASE, asset_id)",
        "CREATE INDEX IF NOT EXISTS idx_assets_created ON idx_assets(first_ts DESC, asset_id DESC)",
        "CREATE INDEX IF NOT EXISTS idx_assets_size_sort "
        "ON idx_assets(COALESCE(size_bytes, 0) DESC, asset_id DESC)",
        "CREATE INDEX IF NOT EXISTS idx_assets_origin_group "
        "ON idx_assets(origin_group, last_ts DESC, asset_id DESC)",
        "CREATE INDEX IF NOT EXISTS idx_assets_origins_recent "
        "ON idx_assets(origins_mask, last_ts DESC, asset_id DESC)",
        "CREATE INDEX IF NOT EXISTS idx_assets_remote ON idx_assets(remote)",
        "CREATE INDEX IF NOT EXISTS idx_assets_favorite_recent "
        "ON idx_assets(last_ts DESC, asset_id DESC) WHERE favorite = 1",
        "CREATE INDEX IF NOT EXISTS idx_assets_organized_sort "
        "ON idx_assets(organized_at DESC, asset_id DESC) "
        "WHERE organized_at IS NOT NULL AND organized_at != 0",
        "CREATE INDEX IF NOT EXISTS idx_assets_final_organized "
        "ON idx_assets(asset_id) "
        "WHERE is_final = 1 AND organized_at IS NOT NULL AND organized_at != 0",
        """
CREATE TABLE IF NOT EXISTS idx_occurrences(
    asset_id TEXT NOT NULL,
    -- The canonical key, not just its hash: an asset's aggregate is rebuilt
    -- from occurrences alone, and ``a:<digest>`` rows carry no path to recover
    -- the key from (``asset_id`` is a one-way hash of it).
    key TEXT NOT NULL DEFAULT '',
    session_id TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    origin TEXT NOT NULL DEFAULT 'mentioned',
    child_id TEXT NOT NULL DEFAULT '',
    label TEXT,
    tool TEXT NOT NULL DEFAULT '',
    intent TEXT,
    first_ts REAL NOT NULL DEFAULT 0,
    last_ts REAL NOT NULL DEFAULT 0,
    first_seq INTEGER NOT NULL DEFAULT 0,
    last_seq INTEGER NOT NULL DEFAULT 0,
    touches INTEGER NOT NULL DEFAULT 1,
    highlighted INTEGER NOT NULL DEFAULT 0,
    name TEXT NOT NULL DEFAULT '',
    path TEXT,
    kind TEXT NOT NULL DEFAULT 'other',
    -- Nullable on purpose: the aggregate replays ``classify`` with the RECORD's
    -- MIME, and substituting a default here would make every text file
    -- "application/octet-stream".
    content_type TEXT,
    size_bytes INTEGER,
    width INTEGER,
    height INTEGER,
    duration_s REAL,
    -- '' for a local session. A peer session's rows name the owner device and
    -- the owner's Files-index row id (the content route's handle for a path row,
    -- whose path is NULL by construction: it names a file on THAT disk).
    origin_device TEXT NOT NULL DEFAULT '',
    origin_device_name TEXT NOT NULL DEFAULT '',
    remote_file_id TEXT NOT NULL DEFAULT '',
    PRIMARY KEY(asset_id, session_id, child_id)
)
""",
        "CREATE INDEX IF NOT EXISTS idx_occurrences_session ON idx_occurrences(session_id)",
        "CREATE INDEX IF NOT EXISTS idx_occurrences_asset_recent "
        "ON idx_occurrences(asset_id, last_ts DESC, session_id, child_id)",
        """
CREATE TABLE IF NOT EXISTS idx_sessions(
    session_id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT '',
    sig_size INTEGER NOT NULL DEFAULT -1,
    sig_mtime REAL NOT NULL DEFAULT -1,
    sig_inode INTEGER NOT NULL DEFAULT -1,
    -- The stored-title and roster identities, not just the transcript's: a
    -- ``/rename`` and a roster-only membership edit both leave the journal
    -- untouched, and both change what the Library lists and searches.
    title_key TEXT NOT NULL DEFAULT '',
    roster_key TEXT NOT NULL DEFAULT '',
    revision REAL NOT NULL DEFAULT 0,
    complete INTEGER NOT NULL DEFAULT 0,
    indexed_at REAL NOT NULL DEFAULT 0,
    last_error TEXT,
    -- '' for a local session; the owner device for a peer session the remote
    -- feeder indexed (``library/remote.py``), whose ``revision`` is the OWNER's
    -- files revision and ``misses`` its consecutive absences from the catalogue.
    origin_device TEXT NOT NULL DEFAULT '',
    misses INTEGER NOT NULL DEFAULT 0
)
""",
        "CREATE TABLE IF NOT EXISTS idx_state(key TEXT PRIMARY KEY, value TEXT NOT NULL)",
        "CREATE TABLE IF NOT EXISTS idx_counts("
        "scope TEXT NOT NULL, bucket TEXT NOT NULL, value TEXT NOT NULL, n INTEGER NOT NULL, "
        "PRIMARY KEY(scope, bucket, value))",
        """
CREATE TABLE IF NOT EXISTS idx_thumbnails(
    asset_id TEXT NOT NULL,
    width INTEGER NOT NULL,
    path TEXT NOT NULL,
    key TEXT NOT NULL,
    src TEXT NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY(asset_id, width)
)
""",
        """
CREATE TABLE IF NOT EXISTS idx_previews(
    asset_id TEXT PRIMARY KEY,
    src TEXT NOT NULL,
    snippet TEXT,
    meta_json TEXT,
    pages INTEGER,
    has_thumb INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL
)
""",
        "CREATE VIRTUAL TABLE IF NOT EXISTS idx_assets_fts USING fts5("
        "name, description, tags, sessions, path, "
        "tokenize = 'unicode61 remove_diacritics 2')",
        # -- counts, maintained by the database rather than by a caller --------
        "CREATE TRIGGER IF NOT EXISTS idx_assets_counts_ins AFTER INSERT ON idx_assets BEGIN "
        + " ".join(_count_statements(verb="insert", row="NEW", sign=1))
        + " END",
        "CREATE TRIGGER IF NOT EXISTS idx_assets_counts_del AFTER DELETE ON idx_assets BEGIN "
        + " ".join(_count_statements(verb="delete", row="OLD", sign=1))
        + " END",
        "CREATE TRIGGER IF NOT EXISTS idx_assets_counts_upd AFTER UPDATE ON idx_assets "
        "WHEN OLD.category IS NOT NEW.category OR OLD.kind IS NOT NEW.kind "
        "OR OLD.origin_group IS NOT NEW.origin_group OR OLD.is_final IS NOT NEW.is_final "
        "BEGIN "
        + " ".join(
            _count_statements(verb="delete", row="OLD", sign=1)
            + _count_statements(verb="insert", row="NEW", sign=1)
        )
        + " END",
        # -- full text ---------------------------------------------------------
        "CREATE TRIGGER IF NOT EXISTS idx_assets_fts_ins AFTER INSERT ON idx_assets BEGIN "
        "INSERT INTO idx_assets_fts(rowid, name, description, tags, sessions, path) "
        "VALUES (NEW.rowid, {values}); END".format(values=_fts_values("NEW")),
        "CREATE TRIGGER IF NOT EXISTS idx_assets_fts_del AFTER DELETE ON idx_assets BEGIN "
        "DELETE FROM idx_assets_fts WHERE rowid = OLD.rowid; END",
        "CREATE TRIGGER IF NOT EXISTS idx_assets_fts_upd AFTER UPDATE ON idx_assets "
        "WHEN OLD.effective_name IS NOT NEW.effective_name "
        "OR OLD.derived_name IS NOT NEW.derived_name "
        "OR OLD.path IS NOT NEW.path "
        "OR OLD.description IS NOT NEW.description "
        "OR OLD.tag_names IS NOT NEW.tag_names "
        "OR OLD.session_titles IS NOT NEW.session_titles "
        "BEGIN "
        "DELETE FROM idx_assets_fts WHERE rowid = OLD.rowid; "
        "INSERT INTO idx_assets_fts(rowid, name, description, tags, sessions, path) "
        "VALUES (NEW.rowid, {values}); END".format(values=_fts_values("NEW")),
        "CREATE TRIGGER IF NOT EXISTS idx_assets_previews_del AFTER DELETE ON idx_assets BEGIN "
        "DELETE FROM idx_previews WHERE asset_id = OLD.asset_id; END",
        # -- authoritative metadata flows INTO the index -----------------------
        #
        # Mirror effective_name, description, favorite, and organized_at onto
        # idx_assets so query_page() never needs LEFT JOIN assets. WHEN guards
        # on INSERT/DELETE prevent bare stub inserts or pure-stub compaction
        # from touching idx_assets pages unnecessarily.
        "CREATE TRIGGER IF NOT EXISTS meta_assets_idx_ins AFTER INSERT ON assets "
        "WHEN (NEW.name IS NOT NULL AND NEW.name != '' "
        "      AND NEW.name_source IN ('user', 'librarian', 'agent')) "
        "  OR (NEW.description IS NOT NULL AND NEW.description != '' "
        "      AND NEW.description_source IN ('user', 'librarian', 'agent')) "
        "  OR NEW.favorite != 0 "
        "  OR (NEW.organized_at IS NOT NULL AND NEW.organized_at != 0) "
        "BEGIN " + _METADATA_REFRESH_TRIGGER_BODY + " END",
        "CREATE TRIGGER IF NOT EXISTS meta_assets_idx_upd "
        "AFTER UPDATE OF name, description, name_source, description_source, "
        "favorite, organized_at ON assets BEGIN " + _METADATA_REFRESH_TRIGGER_BODY + " END",
        "CREATE TRIGGER IF NOT EXISTS meta_assets_idx_del AFTER DELETE ON assets "
        "WHEN OLD.name_source IN ('user', 'librarian', 'agent') "
        "  OR OLD.description_source IN ('user', 'librarian', 'agent') "
        "  OR OLD.favorite != 0 "
        "  OR (OLD.organized_at IS NOT NULL AND OLD.organized_at != 0) "
        "BEGIN "
        "UPDATE idx_assets SET "
        "  effective_name = idx_assets.derived_name, "
        "  description = '', "
        "  favorite = 0, "
        "  organized_at = NULL "
        "WHERE asset_id = OLD.asset_id; "
        "END",
        # A tag link, an unlink, and a tag rename each rewrite the joined names
        # for exactly the assets affected. ``merge_tags`` re-inserts and deletes
        # rows rather than updating ``tag_id``, so insert/delete covers it.
        "CREATE TRIGGER IF NOT EXISTS meta_asset_tags_ins AFTER INSERT ON asset_tags BEGIN "
        + _TAG_REFRESH_SQL.format(session="NEW")
        + " END",
        "CREATE TRIGGER IF NOT EXISTS meta_asset_tags_del AFTER DELETE ON asset_tags BEGIN "
        + _TAG_REFRESH_SQL.format(session="OLD")
        + " END",
        "CREATE TRIGGER IF NOT EXISTS meta_asset_tags_upd AFTER UPDATE ON asset_tags BEGIN "
        + _TAG_REFRESH_SQL.format(session="NEW")
        + _TAG_REFRESH_SQL.format(session="OLD")
        + " END",
        "CREATE TRIGGER IF NOT EXISTS meta_tags_rename AFTER UPDATE OF name ON tags BEGIN "
        "UPDATE idx_assets SET tag_names = ("
        "  SELECT COALESCE(GROUP_CONCAT(t.name, ' '), '') FROM asset_tags at "
        "  JOIN tags t ON t.id = at.tag_id WHERE at.asset_id = idx_assets.asset_id) "
        "WHERE asset_id IN (SELECT asset_id FROM asset_tags WHERE tag_id = NEW.id); END",
    ]


def _schema_sql() -> str:
    return "".join(statement.strip() + ";\n" for statement in _schema_statements())


#: Effective name/description/favorite/organized_at precedence, in SQL. Mirrors
#: ``service._effective`` and authoritative flags onto ``idx_assets``.
_METADATA_REFRESH_TRIGGER_BODY: Final = """
UPDATE idx_assets SET
  effective_name = CASE
    WHEN NEW.name IS NOT NULL AND NEW.name != ''
     AND NEW.name_source IN ('user', 'librarian', 'agent') THEN NEW.name
    ELSE idx_assets.derived_name END,
  description = CASE
    WHEN NEW.description IS NOT NULL AND NEW.description != ''
     AND NEW.description_source IN ('user', 'librarian', 'agent') THEN NEW.description
    ELSE '' END,
  favorite = CASE WHEN NEW.favorite != 0 THEN 1 ELSE 0 END,
  organized_at = CASE
    WHEN NEW.organized_at IS NOT NULL AND NEW.organized_at != 0 THEN NEW.organized_at
    ELSE NULL END
WHERE asset_id = NEW.asset_id;
"""

_TAG_REFRESH_SQL: Final = (
    "UPDATE idx_assets SET tag_names = ("
    "  SELECT COALESCE(GROUP_CONCAT(t.name, ' '), '') FROM asset_tags at "
    "  JOIN tags t ON t.id = at.tag_id WHERE at.asset_id = {session}.asset_id) "
    "WHERE asset_id = {session}.asset_id;"
)

#: Derived tables, dropped together when the schema version moves. Ordered so a
#: drop never trips a trigger on a table that still exists.
_DERIVED_TABLES: Final = (
    "idx_assets_fts",
    "idx_previews",
    "idx_thumbnails",
    "idx_counts",
    "idx_occurrences",
    "idx_sessions",
    "idx_assets",
)


#: Every trigger this module creates. ``recover_derived`` drops these BEFORE
#: the tables: three of them live on the authoritative metadata tables, so
#: dropping ``idx_assets`` alone would leave a rename trigger writing to a table
#: that no longer exists and turn every metadata edit into an error.
_DERIVED_TRIGGERS: Final = (
    "idx_assets_counts_ins",
    "idx_assets_counts_del",
    "idx_assets_counts_upd",
    "idx_assets_fts_ins",
    "idx_assets_fts_del",
    "idx_assets_fts_upd",
    "idx_assets_previews_del",
    "meta_assets_idx_ins",
    "meta_assets_idx_upd",
    "meta_assets_idx_del",
    "meta_asset_tags_ins",
    "meta_asset_tags_del",
    "meta_asset_tags_upd",
    "meta_tags_rename",
)

#: Legacy v3 indexes dropped during in-place v3 -> v4 migration.
_OBSOLETE_V3_INDEXES: Final = (
    "idx_assets_recent",
    "idx_assets_name",
    "idx_assets_size",
    "idx_assets_kind",
    "idx_assets_category",
    "idx_assets_origin_group",
    "idx_assets_final",
    "idx_occurrences_asset",
    "idx_thumbnails_asset",
)


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


def search_tokens(q: str) -> list[str]:
    """The terms a search box's text breaks into. Empty means "no text filter"."""
    return _Q_TOKEN.findall(q or "")[:_MAX_Q_TERMS]


def fts_expression(q: str) -> str | None:
    """An AND of quoted prefix terms, or ``None`` when the text has no term.

    INTENTIONAL CHANGE FROM SUBSTRING SEARCH. The old filter was
    ``q.lower() in haystack``: ``reen`` found ``screen.png``, and ``cat dog``
    found nothing unless that exact pair appeared in order. A search-as-you-type
    box wants token-prefix: each token must START a word (``scr`` finds
    ``screen``), and several tokens must all appear somewhere in the row. The
    change is deliberate — the old semantics are not expressible as an index
    lookup, and they surprised users by matching inside words.
    """
    tokens = search_tokens(q)
    if not tokens:
        return None
    # Every token is quoted, so FTS5 operators inside user text (``OR``, ``NEAR``,
    # ``-``, ``*``) stay literal text rather than becoming query syntax.
    return " AND ".join(f'"{token}"*' for token in tokens)


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


#: ``idx_assets`` columns ``recompute_assets`` derives, in its value order:
#: everything except the key and ``indexed_at``. Comparing exactly these is
#: what lets an unchanged aggregate skip its write.
_ASSET_COMPARED_COLUMNS: Final = (
    "key",
    "path",
    "digest",
    "derived_name",
    "effective_name",
    "description",
    "category",
    "kind",
    "content_type",
    "origin",
    "origin_group",
    "origins",
    "origins_mask",
    "highlighted",
    "favorite",
    "organized_at",
    "session_count",
    "size_bytes",
    "width",
    "height",
    "duration_s",
    "first_ts",
    "last_ts",
    "is_final",
    "tag_names",
    "session_titles",
    "remote",
    "remote_device",
    "remote_device_name",
)


@dataclass(frozen=True, slots=True)
class ListingBundle:
    """Everything ``service._list()`` needs, fetched on one SQLite read snapshot."""

    revision: int
    offset: int
    cursor_reset: bool
    assets: list[library_index.Asset]
    total: int
    metas: dict[str, dict[str, Any]]
    tag_map: dict[str, list[dict[str, Any]]]
    primary_map: dict[str, str]
    chats: dict[str, dict[str, Any]]
    previews: dict[str, dict[str, Any]]
    counts: dict[str, dict[str, int]]
    tags: list[dict[str, Any]]
    state: str
    sessions_scanned: int
    sessions_total: int


@dataclass(frozen=True, slots=True)
class AssetDetailBundle:
    """Everything ``service.get_asset()`` needs, fetched on one SQLite read snapshot."""

    asset: library_index.Asset
    metadata: dict[str, Any] | None
    tags: list[dict[str, Any]]
    primary: str | None
    chat: dict[str, Any] | None
    preview: dict[str, Any] | None


@dataclass(frozen=True, slots=True)
class ThumbLookup:
    """Single-connection header + live cached thumbnail lookup for ``/thumbnail``."""

    asset: library_index.Asset
    live_path: Path | None
    live_content_type: str | None
    source_path: Path | None
    source_suffix: str


#: ``idx_occurrences`` columns in the order :func:`_occurrence_values` builds
#: them; the diff in ``replace_session_occurrences`` compares tuples read back
#: in this same order, so the two must never drift apart.
_OCCURRENCE_COLUMNS: Final = (
    "asset_id",
    "key",
    "session_id",
    "title",
    "origin",
    "child_id",
    "label",
    "tool",
    "intent",
    "first_ts",
    "last_ts",
    "first_seq",
    "last_seq",
    "touches",
    "highlighted",
    "name",
    "path",
    "kind",
    "content_type",
    "size_bytes",
    "width",
    "height",
    "duration_s",
    "origin_device",
    "origin_device_name",
    "remote_file_id",
)


def _occurrence_values(session_id: str, row: dict[str, Any]) -> tuple[Any, ...]:
    """One scan row normalised to exactly what SQLite stores and returns.

    The coercions are the ones the column affinities apply anyway, done here so
    a stored row compares EQUAL to its rescanned twin: a mismatch would rewrite
    the row on every scan and quietly bring the write churn back.
    """
    return (
        row["asset_id"],
        row.get("key") or "",
        session_id,
        row.get("title") or "",
        row.get("origin") or "mentioned",
        row.get("child_id") or "",
        row.get("label"),
        row.get("tool") or "",
        row.get("intent"),
        float(row.get("first_ts") or 0.0),
        float(row.get("last_ts") or 0.0),
        int(row.get("first_seq") or 0),
        int(row.get("last_seq") or 0),
        int(row.get("touches") or 1),
        1 if row.get("highlighted") else 0,
        row.get("name") or "",
        row.get("path"),
        row.get("kind") or "other",
        # NULL, not the column default: a recorded MIME wins in ``classify``,
        # so substituting one here would make every text file
        # "application/octet-stream".
        row.get("content_type") or None,
        row.get("size_bytes"),
        row.get("width"),
        row.get("height"),
        row.get("duration_s"),
        row.get("origin_device") or "",
        row.get("origin_device_name") or "",
        row.get("remote_file_id") or "",
    )


class LibraryStore:
    """The derived index. One connection per call, like the metadata store.

    Construct per config root; it is cheap. ``ensure_schema`` is called lazily
    by every connection so a process that only reads still creates the tables it
    needs, and a schema-version move drops the derived tables and rebuilds.
    """

    _bootstrap_lock = threading.Lock()
    #: Paths whose derived schema this PROCESS has verified. Class-level for
    #: the same reason as ``MetadataStore._ready_paths``: one store per list
    #: request must not re-run DDL on the read path. A stored verdict is only
    #: ever trusted for a connection whose file proves it — see
    #: :meth:`_schema_present`.
    _ready_paths: set[str] = set()
    #: Paths whose recovery FAILED. A torn authoritative table leaves the derived
    #: tables empty and readable, so a request would otherwise answer an endless
    #: "building" with zero rows instead of the typed 503 (R4-1). Every read and
    #: write refuses until a later recovery attempt succeeds.
    _failed_paths: set[str] = set()

    def __init__(self, config_dir: str | Path) -> None:
        self.config_dir = Path(config_dir)
        self.path = self.config_dir / DB_DIRNAME / DB_FILENAME
        self._key = str(self.path.resolve())

    # -- connections --------------------------------------------------------

    def _schema_present(self, connection: sqlite3.Connection) -> bool:
        """Is the derived schema present in the file THIS handle has open?

        WHY THE CONNECTION AND NOT THE PATH. ``_ready_paths`` is keyed by PATH,
        but readiness belongs to the FILE, and the path outlives it: a config
        root cleared under a live process, a stale-tmp reaper, a cache reset, a
        crash recovery swinging a rebuilt database in, a test removing its own
        root. ``sqlite3.connect`` then creates an EMPTY database, and a cached
        verdict keyed by path skips every CREATE — the first read answers ``no
        such table: idx_sessions`` for an index that only needs its migration.
        A stat of ``self.path`` cannot close that: it describes a path that may
        no longer be the file ``_connect`` opens a moment later, in either
        direction — the check can pass and the file be replaced before the open
        (one failing read), or the DDL can commit and the file be replaced
        before a path-level record is written, which marks the REPLACEMENT as
        migrated and makes the bad state durable. Asking the open handle
        (``SELECT 1 FROM sqlite_master``) is atomic with respect to the file
        being read, and costs single-digit microseconds against the ~1.4 ms
        connect it follows.

        The version row is part of the question: a move to a new derived schema
        by another process drops and recreates these tables, and a table-only
        probe would serve the old projection until the next process.
        """
        if self._key not in self._ready_paths:
            return False
        try:
            table = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (_SCHEMA_SENTINEL,),
            ).fetchone()
            if table is None:
                return False
            version = self._state_value(connection, STATE_SCHEMA)
        except sqlite3.DatabaseError as error:
            raise IndexUnavailable(str(error), corrupt=_is_corruption(error)) from error
        return version is not None and version.isdigit() and int(version) == SCHEMA_VERSION

    def _open_connection(self) -> sqlite3.Connection:
        """Open and configure one handle, closing it if setup fails.

        The close on the setup failure is what makes the one retry in
        :meth:`_connect` a genuinely fresh handle rather than a second use of a
        connection whose pragma already failed.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=5.0)
        try:
            connection.row_factory = sqlite3.Row
            # journal_mode is a DATABASE property, not a connection one: it is
            # persisted in the file, so switching it on every connect only
            # buys a write lock another connection may already hold (observed
            # as ``database is locked`` under the librarian's concurrent
            # reads). ``_ensure_schema`` sets it once, at bootstrap.
            connection.execute("PRAGMA busy_timeout=5000")
            connection.execute("PRAGMA synchronous=NORMAL")
            # Statement journals and sorter spills go to RAM, not ``etilqs_*``
            # temp files. Every multi-row write here runs inside BEGIN
            # IMMEDIATE with FTS/facet triggers, so SQLite opens a statement
            # journal per statement; on disk that was the largest remaining
            # write source in ``lop serve`` (2026-11-10 rig: ~110 -> ~18 MiB
            # per 15 s with only this pragma changed). Temp data is never
            # durable, so nothing is lost; the RAM it takes is bounded by one
            # statement's undo or one sort, a few MB at the 50k-asset catalog.
            connection.execute("PRAGMA temp_store=MEMORY")
            connection.execute("PRAGMA cache_size=-16000")
            connection.execute("PRAGMA mmap_size=67108864")
        except BaseException:
            try:
                connection.close()
            except sqlite3.Error:
                pass
            raise
        if self._key in self._ready_paths:
            _keep_open(self.path)
        return connection

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if self._key in self._failed_paths:
            raise IndexUnavailable("library index is unreadable", corrupt=True)
        if self._key not in self._ready_paths:
            self._recover_if_flagged()
        connection: sqlite3.Connection | None = None
        for attempt in range(2):
            try:
                connection = self._open_connection()
                break
            except (OSError, sqlite3.Error) as error:
                # A busy lock or a transient I/O error gets exactly one fresh
                # connection. The retry is deliberately not applied to any other
                # error: a corrupt database must surface, and a non-SQLite OSError
                # has no SQLite code with which to prove it is retryable.
                if (
                    attempt == 0
                    and isinstance(error, sqlite3.DatabaseError)
                    and not isinstance(error, sqlite3.ProgrammingError)
                    and _is_transient(error)
                ):
                    continue
                corrupt = (
                    _is_corruption(error) if isinstance(error, sqlite3.DatabaseError) else False
                )
                raise IndexUnavailable(str(error), corrupt=corrupt) from error
        if connection is None:
            # Unreachable after the loop above (it either breaks with a handle or
            # raises), but kept as a real branch so ``-O`` cannot erase the guard.
            raise IndexUnavailable("library index connection was not established", corrupt=False)
        try:
            if not self._schema_present(connection):
                # The verdict this process stored was about a file, and this
                # handle names the file that is about to be read. Discard and
                # migrate HERE, inside the same connection, so no window exists
                # between deciding the schema is there and using it.
                self._ready_paths.discard(self._key)
                # ``_ensure_schema`` answers True or raises; a False return
                # would be a silent "serve an empty index" no caller could
                # distinguish.
                self._ensure_schema(connection)
            yield connection
        finally:
            try:
                connection.close()
            except sqlite3.Error:
                pass

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        """One read, with a torn page translated into ``IndexUnavailable``.

        A corrupted b-tree raises ``sqlite3.DatabaseError`` from whichever
        statement touches it — ``database disk image is malformed`` out of an
        occurrence lookup, for instance. Translated HERE so every read path is
        covered once, and the service's one-shot recovery can act on it instead
        of a bare 500 reaching the route.
        """
        with self._connect() as connection:
            try:
                yield connection
            except sqlite3.DatabaseError as error:
                raise IndexUnavailable(str(error), corrupt=_is_corruption(error)) from error

    @contextmanager
    def write(self) -> Iterator[sqlite3.Connection]:
        """One ``BEGIN IMMEDIATE`` transaction: a session's rows land together."""
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
            except BaseException as error:
                connection.rollback()
                if isinstance(error, sqlite3.DatabaseError):
                    raise IndexUnavailable(str(error), corrupt=_is_corruption(error)) from error
                raise
            connection.commit()

    def ensure_schema(self) -> bool:
        """Create or migrate the derived schema. Idempotent."""
        with self._connect() as connection:
            return self._ensure_schema(connection)

    def _ensure_schema(self, connection: sqlite3.Connection) -> bool:
        if self._key in self._ready_paths:
            return True
        with self._bootstrap_lock:
            if self._key in self._ready_paths:
                return True
            try:
                # Bootstrap only, and inside the guard: WAL mode needs no open
                # transaction, and a dead connection must surface as the typed
                # refusal, not as a bare ``ProgrammingError``.
                #
                # Before the switch, drop a ``-wal``/``-shm`` the file this path
                # USED to name left behind: this bootstrap is also the heal for a
                # database removed under a live process, and the switch would
                # otherwise adopt the old file's wal-index while a handle on it
                # is still open (``drop_foreign_siblings`` has the mechanism).
                # Set INCREMENTAL auto_vacuum BEFORE ``drop_foreign_siblings``
                # (whose ``BEGIN EXCLUSIVE; ROLLBACK`` primes SQLite's pager
                # header) so brand-new library databases start in mode 2.
                try:
                    if not self.path.exists() or self.path.stat().st_size == 0:
                        connection.execute("PRAGMA auto_vacuum=INCREMENTAL")
                except (OSError, sqlite3.Error):
                    pass
                drop_foreign_siblings(connection, self.path)
                connection.execute("PRAGMA journal_mode=WAL")
                self._clean_stale_rebuilds()
                # The metadata tables are AUTHORITATIVE and owned by
                # ``MetadataStore``; three triggers below attach to them, so they
                # must exist before this script runs. A derived table may never
                # be the thing that creates ``assets``.
                if not MetadataStore(self.config_dir).ensure_schema():
                    raise IndexUnavailable("library metadata schema is unavailable")
                row = self._state_value(connection, STATE_SCHEMA)
                current = int(row) if row and row.isdigit() else None
                migrated_in_place = False
                if current == 3 and SCHEMA_VERSION == 4:
                    migrated_in_place = self._migrate_v3_to_v4(connection)
                if not migrated_in_place:
                    # Re-read schema_version before dropping: another process may
                    # have completed the v3 -> v4 upgrade between our pre-check
                    # and fallback.
                    row = self._state_value(connection, STATE_SCHEMA)
                    current = int(row) if row and row.isdigit() else None
                    if current is not None and current != SCHEMA_VERSION:
                        # These tables are derived: an older (<3) or future
                        # version discards them and the indexer rebuilds. Never
                        # touched: the authoritative metadata tables.
                        self._drop_derived(connection)
                        # The COUNTERS are derived too. Left behind,
                        # ``backfill_done`` still said "1" and ``sessions_total``
                        # still described the dropped rows, so a rebuilding index
                        # reported state=ready with scanned=0.
                        for key in (STATE_REVISION, STATE_BACKFILL_DONE):
                            connection.execute("DELETE FROM idx_state WHERE key = ?", (key,))
                        for key in (STATE_SESSIONS_TOTAL, STATE_SESSIONS_SCANNED):
                            connection.execute("DELETE FROM idx_state WHERE key = ?", (key,))
                        connection.commit()
                    connection.executescript(_schema_sql())
                    connection.execute(
                        "INSERT INTO idx_state(key, value) VALUES(?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                        (STATE_SCHEMA, str(SCHEMA_VERSION)),
                    )
                    connection.execute(
                        "INSERT OR IGNORE INTO idx_state(key, value) VALUES(?, '0')",
                        (STATE_REVISION,),
                    )
                    connection.execute(
                        "INSERT OR IGNORE INTO idx_state(key, value) VALUES(?, '0')",
                        (STATE_BACKFILL_DONE,),
                    )
                    connection.commit()
                # Best-effort passive checkpoint after DDL/migration so page 1
                # lands in the main database file even if another connection
                # (such as a metadata keeper) holds the file open.
                with suppress(sqlite3.Error):
                    connection.execute("PRAGMA wal_checkpoint(PASSIVE)")
                self._ready_paths.add(self._key)
                return True
            except IndexUnavailable:
                raise
            except sqlite3.Error as error:
                logger.warning("library index schema failure", exc_info=True)
                raise IndexUnavailable(str(error), corrupt=_is_corruption(error)) from error

    @staticmethod
    def _migrate_v3_to_v4(connection: sqlite3.Connection) -> bool:
        """Upgrade a v3 derived index to v4 in place without rescanning journals.

        Runs atomically inside a single ``BEGIN IMMEDIATE`` transaction. Adds
        the four mirrored columns on ``idx_assets``, backfills them in pure SQL,
        replaces obsolete indexes and metadata triggers, creates ``idx_previews``,
        and advances ``schema_version`` to 4 while preserving ``idx_occurrences``,
        ``idx_counts``, ``idx_assets_fts``, ``idx_sessions``, ``idx_thumbnails``,
        and ``backfill_done``. Returns ``False`` on error so the caller falls
        back to a clean derived rebuild.
        """
        try:
            connection.execute("BEGIN IMMEDIATE")
            # Re-read schema_version AFTER acquiring the write lock: if a peer
            # process finished migrating v3 -> v4 while we waited, observe v4
            # cleanly without re-running DDL or touching the migrated tables.
            live_row = LibraryStore._state_value(connection, STATE_SCHEMA)
            live_ver = int(live_row) if live_row and live_row.isdigit() else None
            if live_ver == SCHEMA_VERSION:
                connection.rollback()
                return True
            if live_ver != 3:
                connection.rollback()
                return False
            existing_cols = {
                str(row[1]) for row in connection.execute("PRAGMA table_info(idx_assets)")
            }
            if not existing_cols:
                connection.rollback()
                return False
            for index_name in _OBSOLETE_V3_INDEXES:
                connection.execute(f"DROP INDEX IF EXISTS {index_name}")
            for column, ddl in (
                ("origins_mask", "INTEGER NOT NULL DEFAULT 0"),
                ("favorite", "INTEGER NOT NULL DEFAULT 0"),
                ("organized_at", "REAL"),
                ("session_count", "INTEGER NOT NULL DEFAULT 0"),
            ):
                if column not in existing_cols:
                    connection.execute(f"ALTER TABLE idx_assets ADD COLUMN {column} {ddl}")
            # Pre-aggregate distinct session_count in a memory-backed temp table
            # (PRAGMA temp_store=MEMORY) so origins_mask and session_count land in
            # ONE single-pass UPDATE over idx_assets instead of two full rewrites.
            connection.execute(
                "CREATE TEMP TABLE IF NOT EXISTS _v4_sess("
                "asset_id TEXT PRIMARY KEY, n INTEGER NOT NULL) WITHOUT ROWID"
            )
            connection.execute("DELETE FROM _v4_sess")
            connection.execute(
                "INSERT INTO _v4_sess(asset_id, n) "
                "SELECT asset_id, COUNT(DISTINCT session_id) FROM idx_occurrences "
                "GROUP BY asset_id"
            )
            mask_terms = " | ".join(
                f"(CASE WHEN instr(origins, '\"{name}\"') > 0 THEN {bit} ELSE 0 END)"
                for name, bit in ORIGIN_BITS.items()
            )
            connection.execute(
                f"UPDATE idx_assets SET origins_mask = {mask_terms}, "
                "session_count = COALESCE("
                "  (SELECT n FROM _v4_sess WHERE _v4_sess.asset_id = idx_assets.asset_id), 0)"
            )
            connection.execute("DROP TABLE IF EXISTS _v4_sess")
            # Backfill mirrored favorite / organized_at only for rows that have
            # non-default values in authoritative ``assets`` (fast even when
            # ``assets`` holds 280k pre-compaction derived stubs).
            connection.execute(
                "UPDATE idx_assets "
                "SET favorite = COALESCE("
                "      (SELECT CASE WHEN m.favorite != 0 THEN 1 ELSE 0 END "
                "       FROM assets m WHERE m.asset_id = idx_assets.asset_id), 0), "
                "    organized_at = ("
                "      SELECT CASE WHEN m.organized_at IS NOT NULL AND m.organized_at != 0 "
                "             THEN m.organized_at ELSE NULL END "
                "      FROM assets m WHERE m.asset_id = idx_assets.asset_id) "
                "WHERE asset_id IN ("
                "  SELECT asset_id FROM assets "
                "  WHERE favorite != 0 OR (organized_at IS NOT NULL AND organized_at != 0)"
                ")"
            )
            for trigger_name in (
                "meta_assets_idx_ins",
                "meta_assets_idx_upd",
                "meta_assets_idx_del",
                "idx_assets_previews_del",
            ):
                connection.execute(f"DROP TRIGGER IF EXISTS {trigger_name}")
            for statement in _schema_statements():
                connection.execute(statement)
            connection.execute(
                "INSERT INTO idx_state(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (STATE_SCHEMA, str(SCHEMA_VERSION)),
            )
            connection.execute(
                "INSERT OR IGNORE INTO idx_state(key, value) VALUES(?, '0')",
                (STATE_REVISION,),
            )
            connection.execute(
                "INSERT OR IGNORE INTO idx_state(key, value) VALUES(?, '0')",
                (STATE_BACKFILL_DONE,),
            )
            connection.commit()
            logger.info("library: migrated derived index schema v3 -> v4 in place")
            return True
        except sqlite3.Error as error:
            with suppress(sqlite3.Error):
                connection.rollback()
            if _is_transient(error):
                # Lock contention (e.g. peer process currently migrating v3 -> v4)
                # is NEVER schema corruption: surface a transient refusal so the
                # caller retries instead of falling back to ``_drop_derived``.
                raise IndexUnavailable(str(error), corrupt=False) from error
            logger.warning(
                "library: in-place v3 -> v4 migration failed; rebuilding derived tables",
                exc_info=True,
            )
            return False

    @staticmethod
    def _drop_derived_statements() -> list[str]:
        """``DROP`` for every derived trigger and table, metadata untouched.

        Triggers first: three of them hang off ``assets``/``asset_tags``/``tags``
        and would reference a table that no longer exists.
        """
        return [f"DROP TRIGGER IF EXISTS {trigger}" for trigger in _DERIVED_TRIGGERS] + [
            f"DROP TABLE IF EXISTS {table}" for table in _DERIVED_TABLES
        ]

    @classmethod
    def _drop_derived(cls, connection: sqlite3.Connection) -> None:
        for statement in cls._drop_derived_statements():
            connection.execute(statement)
        connection.commit()

    def recover_derived(self) -> bool:
        """Discard the derived index and recreate an empty one. Never raises.

        Two paths, because a damaged index fails in two different ways:

        * A MALFORMED table cannot be repaired through ``_connect`` — its
          ``_ensure_schema`` fails on the very table recovery must drop — so the
          fast path opens a raw connection and runs DROP + CREATE + the counter
          reset as ONE script inside one ``BEGIN IMMEDIATE``. A failure halfway
          rolls back and the next attempt starts from the same state.
        * A TORN b-tree cannot even be dropped: SQLite cannot free a page whose
          root or header is damage, so the DROP itself answers ``database disk
          image is malformed`` (QA Q-1). That case falls back to
          :meth:`_rebuild_database`, which copies the authoritative tables into
          a fresh file and swaps it in.

        AUTHORITATIVE tables are never discarded, so names, tags, favourites and
        edits survive a corrupt index.

        The authoritative tables are read BEFORE anything is dropped. If they
        cannot be read, the derived tables are left exactly as they were and the
        refusal is written to ``idx_state``: dropping them first is what made the
        NEXT process bootstrap an empty index and serve it as "building" with
        every asset 404 (QA Q-R5-1). Given a readable metadata half, only the
        derived half is rebuilt; the whole-file rebuild is for the case where the
        derived tables cannot even be dropped.
        """
        try:
            # The cached readiness would short-circuit the schema work.
            self._ready_paths.discard(self._key)
            # The derived triggers attach to these; they are authoritative and
            # ``MetadataStore`` owns them.
            if not MetadataStore(self.config_dir).ensure_schema():
                return False
            if not self._probe_authoritative():
                # Do NOT touch the derived tables: leaving the last index in
                # place is what keeps the NEXT process on the typed-503 path.
                # Dropping them here is how a relaunch ended up serving an empty
                # "building" catalog with 404s (QA Q-R5-1).
                self._refuse("authoritative tables are unreadable")
                return False
            self._recreate_derived()
            if not self._integrity_ok():
                raise sqlite3.DatabaseError("integrity check failed after recreating the index")
            self._ready_paths.add(self._key)
            self._failed_paths.discard(self._key)
            self._persist_recovery_failure(False)
            logger.info("library: derived index rebuilt after an unreadable file")
            return True
        except sqlite3.DatabaseError as error:
            # The damage is inside a b-tree this script must free. Only a new
            # file can be built from what is still readable.
            logger.warning(
                "library: derived tables cannot be dropped (%s); rebuilding the database",
                error,
            )
        except Exception:  # noqa: BLE001 - a failed recovery is a 503, not a crash
            logger.warning("library: derived index recovery failed", exc_info=True)
            return False
        rebuilt = self._rebuild_database()
        if not rebuilt:
            self._refuse("the database cannot be rebuilt from its metadata")
            return False
        # The replacement carries no ``recovery_failed`` ROW (only the
        # authoritative rows are copied into a freshly created derived schema),
        # so record the healthy verdict explicitly: a later boot must not have to
        # guess whether an absent row means "never failed".
        self._ready_paths.add(self._key)
        self._persist_recovery_failure(False)
        return True

    def _refuse(self, reason: str) -> None:
        """Refuse every read AND leave the refusal on disk for the next process."""
        self._failed_paths.add(self._key)
        self._persist_recovery_failure(True)
        logger.warning("library: index unavailable (%s); answering 503", reason)

    def _clean_stale_rebuilds(self) -> None:
        """Remove rebuild temp files a crash left beside the database.

        A rebuild writes ``library.sqlite3.rebuild-<pid>-<tid>`` and only removes
        it on failure; a process killed mid-copy leaves a full-size file that
        nothing would ever collect. Bounded to this one directory and this one
        filename prefix, once per process at schema bootstrap.
        """
        mine = f"-{os.getpid()}-"
        for path in self.path.parent.glob(f"{self.path.name}.rebuild-*"):
            if mine in path.name:
                # A rebuild in THIS process may be alive on another thread; its
                # own failure path removes it. Only other processes' flakes are
                # safe to collect here.
                continue
            try:
                path.unlink()
            except OSError:
                continue

    def _probe_authoritative(self) -> bool:
        """Can the authoritative tables be READ? ``False`` on any database failure.

        DDL never reads rows, so a torn ``assets`` b-tree survives DROP+CREATE
        and the fast path would report a successful recovery while serving an
        empty library forever (R4-1). A probe that cannot even run its SELECT is
        a refusal, not a pass — hence the ``except`` here rather than letting the
        caller distinguish.
        """
        try:
            connection = sqlite3.connect(self.path, timeout=5.0)
        except sqlite3.Error:
            return False
        try:
            connection.execute("PRAGMA busy_timeout=5000")
            for table in AUTHORITATIVE_TABLES:
                # ``SELECT *``, not ``SELECT 1``: a covering index would answer
                # the latter without ever reading the table's own b-tree, which
                # is exactly where the damage is.
                connection.execute(f"SELECT * FROM {table} LIMIT 1").fetchone()
            return True
        except sqlite3.DatabaseError:
            return False
        finally:
            connection.close()

    def _integrity_ok(self) -> bool:
        """Whole-file ``quick_check``. Run only AFTER the derived tables exist.

        It walks every page, so it is the check that separates "the metadata
        reads" from "the file is healthy". It is deliberately NOT part of the
        pre-drop probe: a torn DERIVED page is repairable by recreating those
        tables, and letting the check refuse first would leave the rebuild path
        unreachable for the case it was written for. Gated to recovery: 1.24 s
        measured on a 38 MB index is too much for a healthy request.
        """
        try:
            connection = sqlite3.connect(self.path, timeout=5.0)
        except sqlite3.Error:
            return False
        try:
            connection.execute("PRAGMA busy_timeout=5000")
            rows = connection.execute("PRAGMA quick_check(1)").fetchall()
            return bool(rows) and str(rows[0][0]) == "ok"
        except sqlite3.DatabaseError:
            return False
        finally:
            connection.close()

    def _recover_if_flagged(self) -> None:
        """A previous process refused this file: try ONE real repair before serving.

        The flag must be cleared only on the evidence that SET it. A shallow
        ``SELECT * LIMIT 1`` per table used to clear it, and a tear in a
        non-leftmost leaf passes that probe — the process then served
        ``building`` with zero rows on a file it had just refused (R6-1).
        ``recover_derived`` is the only thing allowed to clear the flag: it
        proves the metadata, recreates or rebuilds the derived half, and clears
        the flag only when the whole file checks out. It uses raw connections,
        so this cannot recurse through ``_connect``.

        Cost: on a healthy file this is ONE small ``idx_state`` read, because the
        flag row is absent; on a flagged file it is one recovery (a 1.24 s check
        measured on a 38 MB index), which is the price of not serving damage.
        """
        try:
            probe = sqlite3.connect(self.path, timeout=5.0)
        except sqlite3.Error:
            return
        try:
            probe.execute("PRAGMA busy_timeout=5000")
            row = probe.execute(
                "SELECT value FROM idx_state WHERE key = ?", (STATE_RECOVERY_FAILED,)
            ).fetchone()
        except sqlite3.Error:
            # No idx_state yet (a fresh file) or an unreadable one: the normal
            # bootstrap decides, and it cannot serve derived rows it does not
            # have.
            return
        finally:
            probe.close()
        if row is None or str(row[0]) != "1":
            return
        if not self.recover_derived():
            raise IndexUnavailable("library metadata is unreadable", corrupt=True)
        # Recovery resets ``sessions_total``/``backfill_done``. The worker may be
        # parked on its next tick, and the reset can even land AFTER an in-flight
        # reconcile wrote the real count — either way the catalog then serves
        # every row as `building` until the 60 s tick (measured: 61.46 s, QA
        # Q-1). Wake it so a fresh reconcile re-writes the denominator and its
        # end-of-reconcile finish check flips the build to done.
        try:
            from local_operator.library import indexer as library_indexer

            library_indexer.ensure_started(self.config_dir).wake()
        except Exception:  # noqa: BLE001 - a failed wake must not fail the read
            logger.warning("library: could not wake the indexer after recovery", exc_info=True)

    def _persist_recovery_failure(self, failed: bool) -> None:
        """Record the refusal in ``idx_state`` so it survives the process.

        ``_failed_paths`` is a class attribute: the NEXT launch bootstraps the
        derived tables successfully (DDL never reads rows), its read path only
        touches those empty tables, and the app served 200/building with every
        asset 404 for as long as it ran (QA Q-R5-1). The flag makes the next
        process prove the metadata before it may serve. Best effort — an
        unwritable or absent ``idx_state`` leaves the in-process refusal.
        """
        try:
            connection = sqlite3.connect(self.path, timeout=5.0)
        except sqlite3.Error:
            return
        try:
            connection.execute("PRAGMA busy_timeout=5000")
            connection.execute(
                "INSERT INTO idx_state(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (STATE_RECOVERY_FAILED, "1" if failed else "0"),
            )
            connection.commit()
        except sqlite3.Error:
            # A fresh or damaged file may have no idx_state at all; the flag is
            # an optimisation for the next process, never the only guard.
            pass
        finally:
            connection.close()

    def _recreate_derived(self) -> None:
        """DROP + CREATE + reset in one transaction. Raises on failure."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=5.0)
        try:
            connection.execute("PRAGMA busy_timeout=5000")
            connection.executescript(self._recreate_derived_script())
        finally:
            connection.close()

    def _recreate_derived_script(self) -> str:
        return "\n".join(
            [
                "BEGIN IMMEDIATE;",
                # Statements carry no trailing ";" of their own, and the schema
                # block below starts with one: without it the script reads
                # "DROP ... CREATE ..." and SQLite refuses.
                *[f"{statement};" for statement in self._drop_derived_statements()],
                # ``_schema_sql`` is ONE script string, not a list of
                # statements: unpacking it would feed SQLite its letters.
                _schema_sql(),
                *[f"{statement};" for statement in self._state_reset_statements()],
                "COMMIT;",
            ]
        )

    @staticmethod
    def _state_reset_statements() -> list[str]:
        return [
            "INSERT INTO idx_state(key, value) VALUES('{0}', '{1}') "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value;".format(key, value)
            for key, value in (
                (STATE_SCHEMA, SCHEMA_VERSION),
                # ``STATE_SESSIONS_TOTAL`` is left UNSET rather than 0 by callers
                # that know better; the rebuild has no way to know the visible
                # set, so 0 is honest here and ``_maybe_finish_backfill`` treats
                # "0 owed" as unknown while journals exist.
                (STATE_REVISION, "0"),
                (STATE_BACKFILL_DONE, "0"),
                (STATE_SESSIONS_TOTAL, "0"),
                (STATE_SESSIONS_SCANNED, "0"),
            )
        ]

    def _rebuild_database(self) -> bool:
        """Copy the authoritative tables into a fresh file and swap it in.

        The metadata tables live in their own btrees, so a torn DERIVED table
        leaves them readable. This builds the replacement beside the original,
        copies row-for-row through ``ATTACH``, and ``os.replace``s it — the
        original is never edited, so a failure leaves it exactly as it was.

        Transactions and locking: one process-wide lock means two requests in
        THIS process cannot swap at once, and the caller's cooldown keeps a
        persistently unreadable file from paying this repeatedly.

        KNOWN LOSS WINDOW (review R4-3): the copy is a snapshot. A metadata
        commit that lands between the copy and the swap is written to the file
        being replaced and is lost with it, and the process-wide lock does not
        cover other processes at all. Making this lossless needs a shared lock
        every ``MetadataStore`` write takes, which is a change of its own; the
        window is milliseconds and is only reachable while the file is already
        damaged, but it is not lossless and this docstring must not claim it is.
        """
        with _REBUILD_LOCK:
            try:
                # A second request may have waited on this lock while the first
                # rebuilt the file. If the DDL now runs, the repair is done and
                # a second copy would only churn the disk.
                self._recreate_derived()
                if not self._integrity_ok():
                    raise sqlite3.DatabaseError("authoritative tables are unreadable")
                self._ready_paths.add(self._key)
                self._failed_paths.discard(self._key)
                self._persist_recovery_failure(False)
                return True
            except sqlite3.DatabaseError:
                pass
            temp = self.path.with_name(
                f"{self.path.name}.rebuild-{os.getpid()}-{threading.get_ident()}"
            )
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                for suffix in ("", "-wal", "-shm", "-journal"):
                    Path(f"{temp}{suffix}").unlink(missing_ok=True)
                fresh = sqlite3.connect(temp)
                try:
                    fresh.executescript(schema_sql())
                    fresh.execute("ATTACH DATABASE ? AS old", (str(self.path),))
                    try:
                        fresh.execute("BEGIN IMMEDIATE")
                        for table in AUTHORITATIVE_TABLES:
                            columns = self._copy_columns(fresh, table)
                            if not columns:
                                continue
                            listing = ", ".join(columns)
                            fresh.execute(
                                f"INSERT INTO main.{table}({listing}) "
                                f"SELECT {listing} FROM old.{table}"
                            )
                        fresh.execute("COMMIT")
                    finally:
                        fresh.execute("DETACH DATABASE old")
                    # Derived tables and triggers, then the reset. Authoritative
                    # rows are already in place, so the triggers fire on nothing.
                    fresh.executescript(_schema_sql())
                    fresh.executescript(
                        "BEGIN IMMEDIATE;" + "".join(self._state_reset_statements()) + "COMMIT;"
                    )
                finally:
                    fresh.close()
                self._swap_in_database(temp)
                logger.info("library: rebuilt the database from its metadata tables")
                return True
            except Exception:  # noqa: BLE001 - refusal, never a crash
                logger.warning("library: database rebuild failed", exc_info=True)
                for suffix in ("", "-wal", "-shm", "-journal"):
                    try:
                        Path(f"{temp}{suffix}").unlink(missing_ok=True)
                    except OSError:
                        continue
                return False

    def _swap_in_database(self, temp: Path) -> None:
        """Replace the database with ``temp`` and drop the old file's WAL.

        The ``-wal``/``-shm`` are removed BEFORE ``os.replace``: after it they
        would belong to the NEW file by name, and a stale WAL replayed over it
        is exactly the corruption this avoids. That order is load-bearing.
        A method of its own so the tests can prove two concurrent recoveries
        swap exactly once.
        """
        release_keepers(self.path)
        for suffix in ("-wal", "-shm"):
            Path(f"{self.path}{suffix}").unlink(missing_ok=True)
        os.replace(temp, self.path)

    @staticmethod
    def _copy_columns(connection: sqlite3.Connection, table: str) -> list[str]:
        """Columns present in BOTH files: a migrated table may differ by one."""
        fresh = [str(row[1]) for row in connection.execute(f"PRAGMA main.table_info({table})")]
        old = [str(row[1]) for row in connection.execute(f"PRAGMA old.table_info({table})")]
        return [name for name in fresh if name in set(old)]

    @staticmethod
    def _state_value(connection: sqlite3.Connection, key: str) -> str | None:
        try:
            row = connection.execute("SELECT value FROM idx_state WHERE key = ?", (key,)).fetchone()
        except sqlite3.Error:
            return None
        return str(row["value"]) if row is not None else None

    # -- state --------------------------------------------------------------

    def state(self) -> dict[str, str]:
        with self.read() as connection:
            return self._state(connection)

    def set_state(self, connection: sqlite3.Connection, **values: Any) -> None:
        for key, value in values.items():
            connection.execute(
                "INSERT INTO idx_state(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, str(value)),
            )

    def revision(self) -> int:
        with self.read() as connection:
            return self._revision(connection)

    @staticmethod
    def _revision(connection: sqlite3.Connection) -> int:
        raw = LibraryStore._state_value(connection, STATE_REVISION)
        try:
            return int(raw or 0)
        except (TypeError, ValueError):
            return 0

    def bump_revision(self, connection: sqlite3.Connection) -> int:
        """Advance the catalog revision a list cursor binds to."""
        value = self._revision(connection) + 1
        self.set_state(connection, **{STATE_REVISION: value})
        return value

    def listing_state(self) -> tuple[str, int, int]:
        """``(state, sessions_scanned, sessions_total)`` for the list envelope.

        One connection for all three: a second one could observe a different
        moment and report ``scanned`` > ``total`` mid-write.
        """
        with self.read() as connection:
            state = self._state(connection)
            scanned = self._count_sessions(connection, complete=True)
            total = self._int_state(state, STATE_SESSIONS_TOTAL)
        if state.get(STATE_BACKFILL_DONE, "0") == "1" or self.sessions_dir_empty():
            # An EMPTY journal directory is a finished empty index, not a build
            # in progress: a fresh install must open on "ready" with an empty
            # Library, not on a scanning spinner that never ends.
            return ("ready", scanned, total)
        return ("building", scanned, total)

    def sessions_dir_empty(self) -> bool:
        """One ``scandir`` probe; it answers on the first entry of a real store."""
        try:
            with os.scandir(self.config_dir / "sessions") as entries:
                return next(entries, None) is None
        except OSError:
            return True

    @staticmethod
    def _state(connection: sqlite3.Connection) -> dict[str, str]:
        return {
            str(row["key"]): str(row["value"])
            for row in connection.execute("SELECT key, value FROM idx_state")
        }

    def complete_session_count(self) -> int:
        """Sessions with a complete checkpoint — the build's numerator.

        Public because the indexer must compare it against the denominator
        before it may call the build finished; rows on disk are not proof that
        every session was scanned (QA Q-R4-1).
        """
        with self.read() as connection:
            return self._count_sessions(connection, complete=True)

    def _count_sessions(self, connection: sqlite3.Connection, *, complete: bool) -> int:
        clause = " WHERE complete = 1" if complete else ""
        row = connection.execute(f"SELECT COUNT(*) AS n FROM idx_sessions{clause}").fetchone()
        return int(row["n"]) if row is not None else 0

    @staticmethod
    def _int_state(state: dict[str, str], key: str) -> int:
        try:
            return int(state.get(key, "0"))
        except (TypeError, ValueError):
            return 0

    # -- sessions -----------------------------------------------------------

    @staticmethod
    def _session_checkpoint(row: sqlite3.Row) -> dict[str, Any]:
        # The indexer compares the checkpoint directly with the journal stat.
        checkpoint = dict(row)
        try:
            checkpoint["sig_inode"] = decode_stat(checkpoint["sig_inode"])
        except sqlite3.DataError:
            # The column's "no signature" default, which no journal can equal:
            # this session is rescanned and its row rewritten, instead of one
            # damaged checkpoint making the whole index unavailable.
            checkpoint["sig_inode"] = -1
        return checkpoint

    def sessions(self) -> dict[str, dict[str, Any]]:
        """Every recorded session checkpoint, keyed by id."""
        with self.read() as connection:
            return {
                str(row["session_id"]): self._session_checkpoint(row)
                for row in connection.execute("SELECT * FROM idx_sessions")
            }

    def session(self, session_id: str) -> dict[str, Any] | None:
        with self.read() as connection:
            row = connection.execute(
                "SELECT * FROM idx_sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            return self._session_checkpoint(row) if row is not None else None

    def record_session(
        self,
        connection: sqlite3.Connection,
        session_id: str,
        *,
        title: str,
        sig: dict[str, Any] | None,
        complete: bool,
        title_key: str = "",
        roster_key: str = "",
        revision: float = 0.0,
        error: str | None = None,
        origin_device: str = "",
    ) -> None:
        """Store the checkpoint for one scanned session.

        ``revision`` is the ledger's own journal revision, not this index's
        counter: it is what tells the next run whether the journal moved even
        when size and mtime happen to repeat.
        """
        sig = sig or {}
        connection.execute(
            "INSERT INTO idx_sessions(session_id, title, sig_size, sig_mtime, sig_inode, "
            "title_key, roster_key, revision, complete, indexed_at, last_error, "
            "origin_device, misses) "
            "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0) "
            "ON CONFLICT(session_id) DO UPDATE SET title = excluded.title, "
            "sig_size = excluded.sig_size, sig_mtime = excluded.sig_mtime, "
            "sig_inode = excluded.sig_inode, title_key = excluded.title_key, "
            "roster_key = excluded.roster_key, revision = excluded.revision, "
            "complete = excluded.complete, indexed_at = excluded.indexed_at, "
            "last_error = excluded.last_error, origin_device = excluded.origin_device, "
            "misses = 0",
            (
                session_id,
                title,
                int(sig.get("size", -1)),
                float(sig.get("mtime", -1)),
                encode_stat(int(sig.get("inode", -1))),
                title_key,
                roster_key,
                float(revision),
                1 if complete else 0,
                time.time(),
                error,
                origin_device,
            ),
        )

    def forget_session(self, connection: sqlite3.Connection, session_id: str) -> set[str]:
        """Drop a session's occurrences; return the asset ids that lost one."""
        affected = {
            str(row["asset_id"])
            for row in connection.execute(
                "SELECT DISTINCT asset_id FROM idx_occurrences WHERE session_id = ?",
                (session_id,),
            )
        }
        connection.execute("DELETE FROM idx_occurrences WHERE session_id = ?", (session_id,))
        connection.execute("DELETE FROM idx_sessions WHERE session_id = ?", (session_id,))
        return affected

    # -- write path ---------------------------------------------------------

    def replace_session_occurrences(
        self,
        connection: sqlite3.Connection,
        session_id: str,
        rows: Sequence[dict[str, Any]],
    ) -> set[str]:
        """Make one session's occurrence rows equal ``rows``; return the assets that CHANGED.

        Why a diff and not ``DELETE`` + reinsert: the watcher rescans a session
        on every journal append and every roster-sidecar replace, ~2 scans/s
        across ~25 live sessions on the operator's Mac (measured 2026-11-10,
        ``idx_state.revision`` advancing 1.95/s). The old full rewrite deleted
        and re-inserted every row of the session (up to 2,286 for one session)
        on each scan and the caller then rewrote every one of those assets
        (plus their FTS and facet-count rows through the triggers), so a scan
        that found nothing new still wrote megabytes: ``lop serve`` sustained
        ~1 GiB/min of disk writes. Only rows whose content differs are written
        now, so a scan's write cost follows what the journal actually added.

        The returned set is every asset whose occurrence rows were inserted,
        updated or deleted — including assets the session STOPPED touching:
        their aggregate is now different (a dropped origin can demote
        ``origin_group``), so the caller must recompute them. An asset whose
        rows are byte-identical has an unchanged aggregate (the aggregate is a
        function of the occurrence set alone; name/description/tag edits reach
        ``idx_assets`` through the metadata triggers), so it is left alone.

        ``rows`` may repeat a primary key; the last one wins, exactly as the
        ``INSERT OR REPLACE`` it replaced behaved.
        """
        desired: dict[tuple[str, str], tuple[Any, ...]] = {}
        for row in rows:
            values = _occurrence_values(session_id, row)
            desired[(values[0], values[5])] = values
        existing: dict[tuple[str, str], tuple[Any, ...]] = {}
        for row in connection.execute(
            "SELECT " + ", ".join(_OCCURRENCE_COLUMNS) + " FROM idx_occurrences "
            "WHERE session_id = ?",
            (session_id,),
        ):
            values = tuple(row)
            existing[(values[0], values[5])] = values
        affected: set[str] = set()
        stale = [key for key in existing if key not in desired]
        if stale:
            connection.executemany(
                "DELETE FROM idx_occurrences WHERE asset_id = ? AND session_id = ? "
                "AND child_id = ?",
                [(asset_id, session_id, child_id) for asset_id, child_id in stale],
            )
            affected.update(asset_id for asset_id, _ in stale)
        changed = [values for key, values in desired.items() if existing.get(key) != values]
        if changed:
            connection.executemany(
                "INSERT OR REPLACE INTO idx_occurrences(" + ", ".join(_OCCURRENCE_COLUMNS) + ") "
                "VALUES(" + ", ".join(["?"] * len(_OCCURRENCE_COLUMNS)) + ")",
                changed,
            )
            affected.update(values[0] for values in changed)
        return affected

    def recompute_assets(
        self,
        connection: sqlite3.Connection,
        asset_ids: Iterable[str],
    ) -> None:
        """Rewrite ``idx_assets`` for the given ids from their occurrences.

        An asset with no occurrences left is deleted (and its counts/FTS row go
        with it through the triggers). The effective name/description are read
        from the ``assets`` table ON THIS CONNECTION, never passed in: a caller
        that forgot to would recompute from the derived name alone and silently
        undo a user's rename the next time any journal touched the asset.
        """
        for asset_id in asset_ids:
            rows = list(
                connection.execute(
                    # ``rowid`` is insertion order, so rescanning ONE session
                    # moved its rows to the end and flipped a shared asset's
                    # last-wins fields (derived name, kind, content type) to
                    # whatever that session recorded. The aggregate must be a
                    # function of the occurrence SET, not of scan history.
                    "SELECT * FROM idx_occurrences WHERE asset_id = ? "
                    "ORDER BY first_ts, session_id, child_id",
                    (asset_id,),
                )
            )
            existing = connection.execute(
                "SELECT " + ", ".join(_ASSET_COMPARED_COLUMNS) + " FROM idx_assets "
                "WHERE asset_id = ?",
                (asset_id,),
            ).fetchone()
            if not rows:
                connection.execute("DELETE FROM idx_assets WHERE asset_id = ?", (asset_id,))
                continue
            aggregate = _aggregate(
                asset_id, str(existing["key"]) if existing else str(rows[0]["key"]), rows
            )
            if aggregate is None:
                connection.execute("DELETE FROM idx_assets WHERE asset_id = ?", (asset_id,))
                continue
            meta = connection.execute(
                "SELECT name, name_source, description, description_source, "
                "favorite, organized_at FROM assets WHERE asset_id = ?",
                (asset_id,),
            ).fetchone()
            effective_name = _effective_from_row(
                meta["name"] if meta else None,
                meta["name_source"] if meta else None,
                aggregate.derived_name,
            )
            description = _effective_from_row(
                meta["description"] if meta else None,
                meta["description_source"] if meta else None,
                "",
            )
            favorite = 1 if (meta and meta["favorite"]) else 0
            raw_organized = meta["organized_at"] if meta else None
            organized_at = float(raw_organized) if raw_organized else None
            session_count = len({occ.session_id for occ in aggregate.occurrences})
            # Tag names are the metadata store's, not the previous idx row's:
            # an asset whose metadata row survived a rebuild must come back
            # searchable by its tags without waiting for the next tag write.
            tag_row = connection.execute(
                "SELECT COALESCE((SELECT GROUP_CONCAT(t.name, ' ') FROM asset_tags at "
                "JOIN tags t ON t.id = at.tag_id WHERE at.asset_id = ?), '')",
                (asset_id,),
            ).fetchone()
            values = (
                aggregate.key,
                aggregate.path,
                aggregate.digest,
                aggregate.derived_name,
                effective_name,
                description,
                aggregate.category,
                aggregate.kind,
                aggregate.content_type,
                aggregate.origin,
                aggregate.origin_group,
                json.dumps(aggregate.origins),
                origins_to_mask(aggregate.origins),
                1 if aggregate.highlighted else 0,
                favorite,
                organized_at,
                session_count,
                aggregate.size_bytes,
                aggregate.width,
                aggregate.height,
                aggregate.duration_s,
                aggregate.first_ts,
                aggregate.last_ts,
                1 if is_final(aggregate) else 0,
                str(tag_row[0]) if tag_row else "",
                " ".join(aggregate.session_titles),
                1 if aggregate.remote else 0,
                str((aggregate.remote or {}).get("device_id") or ""),
                str((aggregate.remote or {}).get("device_name") or ""),
            )
            if existing is not None and tuple(existing) == values:
                # Unchanged aggregate: skip the upsert. ``indexed_at`` is the
                # only column that would differ, and rewriting the row for it
                # also fires the FTS delete+insert and facet-count triggers —
                # that per-asset rewrite on every rescan was most of the
                # ``lop serve`` write churn measured on 2026-11-10. Nothing
                # reads ``indexed_at`` as a freshness signal for listings.
                continue
            connection.execute(
                "INSERT INTO idx_assets(asset_id, " + ", ".join(_ASSET_COMPARED_COLUMNS) + ", "
                "indexed_at) VALUES(" + ", ".join(["?"] * (len(_ASSET_COMPARED_COLUMNS) + 2)) + ") "
                "ON CONFLICT(asset_id) DO UPDATE SET "
                + ", ".join(f"{column} = excluded.{column}" for column in _ASSET_COMPARED_COLUMNS)
                + ", indexed_at = excluded.indexed_at",
                (asset_id, *values, time.time()),
            )

    # -- read path ----------------------------------------------------------

    @staticmethod
    def _metadata_available(connection: sqlite3.Connection) -> bool:
        try:
            row = connection.execute(
                "SELECT value FROM state WHERE key = 'schema_version'"
            ).fetchone()
            return row is not None and int(row["value"]) <= _METADATA_SCHEMA_VERSION
        except (sqlite3.Error, TypeError, ValueError):
            return False

    @staticmethod
    def _metadata_revision(connection: sqlite3.Connection) -> int:
        try:
            row = connection.execute(
                "SELECT value FROM state WHERE key = 'metadata_revision'"
            ).fetchone()
            return int(row["value"]) if row is not None else 0
        except (sqlite3.Error, TypeError, ValueError):
            return 0

    def _listing_state_on(self, connection: sqlite3.Connection) -> tuple[str, int, int]:
        state = self._state(connection)
        scanned = self._count_sessions(connection, complete=True)
        total = self._int_state(state, STATE_SESSIONS_TOTAL)
        if state.get(STATE_BACKFILL_DONE, "0") == "1" or self.sessions_dir_empty():
            return ("ready", scanned, total)
        return ("building", scanned, total)

    @staticmethod
    def _fast_count(connection: sqlite3.Connection, query: ListingQuery) -> int | None:
        """Answer common unfiltered / single-facet counts in O(1) or partial-index scan.

        Returns ``None`` whenever a filter requires evaluating ``idx_assets``
        with the full ``WHERE`` clause.
        """
        if (
            (query.q or "").strip()
            or query.tag
            or query.session
            or query.session_ids
            or query.origins
            or query.highlighted is not None
            or query.favorite is not None
        ):
            return None
        scope = "final" if query.scope == "final" else "all"
        active_buckets = [
            (bucket, values)
            for bucket, values in (
                ("category", query.categories),
                ("kind", query.kinds),
                ("origin_group", query.origin_groups),
            )
            if values
        ]
        if query.organized is None:
            if not active_buckets:
                row = connection.execute(
                    "SELECT COALESCE(SUM(n), 0) AS n FROM idx_counts "
                    "WHERE scope = ? AND bucket = 'category'",
                    (scope,),
                ).fetchone()
                return int(row["n"]) if row is not None else 0
            if len(active_buckets) == 1:
                bucket, values = active_buckets[0]
                placeholders = ",".join("?" * len(values))
                row = connection.execute(
                    f"SELECT COALESCE(SUM(n), 0) AS n FROM idx_counts "
                    f"WHERE scope = ? AND bucket = ? AND value IN ({placeholders})",
                    [scope, bucket, *sorted(values)],
                ).fetchone()
                return int(row["n"]) if row is not None else 0
            return None
        if active_buckets:
            return None
        # Partial covering index scan on organized_at (tiny subset of catalog).
        if scope == "final":
            org_row = connection.execute(
                "SELECT COUNT(*) AS n FROM idx_assets "
                "WHERE is_final = 1 AND organized_at IS NOT NULL AND organized_at != 0"
            ).fetchone()
        else:
            org_row = connection.execute(
                "SELECT COUNT(*) AS n FROM idx_assets "
                "WHERE organized_at IS NOT NULL AND organized_at != 0"
            ).fetchone()
        organized_count = int(org_row["n"]) if org_row is not None else 0
        if query.organized:
            return organized_count
        total_row = connection.execute(
            "SELECT COALESCE(SUM(n), 0) AS n FROM idx_counts "
            "WHERE scope = ? AND bucket = 'category'",
            (scope,),
        ).fetchone()
        scope_total = int(total_row["n"]) if total_row is not None else 0
        return max(0, scope_total - organized_count)

    def _query_page_on(
        self,
        connection: sqlite3.Connection,
        query: ListingQuery,
        *,
        offset: int,
        limit: int,
        occurrence_cap: int | None,
    ) -> tuple[list[library_index.Asset], int]:
        where, params = _where_clause(query)
        match = fts_expression(query.q)
        if match is None and query.q.strip():
            # A NON-EMPTY query with no searchable token ("!!", "…") matches
            # NOTHING. Dropping the filter instead would answer "all rows" for
            # something the user typed, which reads as the search being broken.
            return [], 0
        if match is not None:
            where.append(
                "i.rowid IN (SELECT rowid FROM idx_assets_fts WHERE idx_assets_fts MATCH ?)"
            )
            params.append(match)
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        # ``effective_order`` is the Query's own ``order or DEFAULT_ORDER[sort]``.
        # Reading ``query.order`` alone turned "kind" into a DESC sort for every
        # caller that leaves the order out (the TUI, the mobile API).
        order = _order_clause(query.sort, getattr(query, "effective_order", None) or query.order)
        fast_total = self._fast_count(connection, query)
        if fast_total is not None:
            total = fast_total
        else:
            total = int(
                connection.execute(
                    "SELECT COUNT(*) AS n FROM idx_assets i" + clause,
                    params,
                ).fetchone()["n"]
            )
        rows = list(
            connection.execute(
                "SELECT i.* FROM idx_assets i" + clause + order + " LIMIT ? OFFSET ?",
                [*params, int(limit), int(offset)],
            )
        )
        occurrences = self._occurrences(
            connection,
            [str(row["asset_id"]) for row in rows],
            per_asset_limit=occurrence_cap,
        )
        return [
            _asset_from_row(row, occurrences.get(str(row["asset_id"]), [])) for row in rows
        ], total

    def query_page(
        self,
        query: ListingQuery,
        *,
        offset: int = 0,
        limit: int = 100,
        occurrence_cap: int | None = None,
        _connection: sqlite3.Connection | None = None,
    ) -> tuple[list[library_index.Asset], int]:
        """One page of assets plus the total the filters match.

        Ordering, filters and the count share ONE ``WHERE`` clause: a total that
        disagreed with the rows would make ``next_cursor`` lie.
        """
        if _connection is not None:
            return self._query_page_on(
                _connection, query, offset=offset, limit=limit, occurrence_cap=occurrence_cap
            )
        with self.read() as connection:
            return self._query_page_on(
                connection, query, offset=offset, limit=limit, occurrence_cap=occurrence_cap
            )

    def list_bundle(
        self,
        query: ListingQuery,
        *,
        offset: int = 0,
        limit: int = 100,
        occurrence_cap: int | None = 5,
        cursor_resolver: Callable[[int], tuple[int, bool]] | None = None,
    ) -> ListingBundle:
        """Read every piece of a listing response on ONE SQLite read snapshot.

        Consolidates what used to be ~11 separate SQLite connections (plus a
        100-query N+1 loop for ``primary_tags`` and a duplicate occurrence
        fetch) into a single connection. Delegates page selection to
        :meth:`query_page` with ``_connection`` so existing fault-injection
        hooks remain live on the real path.
        """
        with self.read() as connection:
            meta_ok = self._metadata_available(connection)
            meta_rev = self._metadata_revision(connection) if meta_ok else 0
            revision = self._revision(connection) + meta_rev
            cursor_reset = False
            if cursor_resolver is not None:
                offset, cursor_reset = cursor_resolver(revision)
            assets, total = self.query_page(
                query,
                offset=offset,
                limit=limit,
                occurrence_cap=occurrence_cap,
                _connection=connection,
            )
            page_ids = [asset.id for asset in assets]
            if meta_ok:
                metas = self._metadata_rows_on(connection, page_ids)
                tag_map = self._page_tags_on(connection, page_ids)
                primary_map = self._primary_tags_on(connection, page_ids)
                chats = self._chats_for_assets_on(connection, page_ids)
                tags = (
                    self._scoped_tags_on(connection, "final")
                    if query.scope == "final"
                    else self._all_tags_on(connection)
                )
            else:
                metas = {}
                tag_map = {}
                primary_map = {}
                chats = {}
                tags = []
            previews = self._previews_for_assets_on(connection, page_ids)
            counts = self._counts_on(connection, query.scope)
            state, scanned, sessions_total = self._listing_state_on(connection)
        return ListingBundle(
            revision=revision,
            offset=offset,
            cursor_reset=cursor_reset,
            assets=assets,
            total=total,
            metas=metas,
            tag_map=tag_map,
            primary_map=primary_map,
            chats=chats,
            previews=previews,
            counts=counts,
            tags=tags,
            state=state,
            sessions_scanned=scanned,
            sessions_total=sessions_total,
        )

    def librarian_counts(self) -> dict[str, Any]:
        """Fast O(1)/partial-index catalog counts for ``/v1/desktop/librarian``."""
        with self.read() as connection:
            total_row = connection.execute(
                "SELECT COALESCE(SUM(n), 0) AS n FROM idx_counts "
                "WHERE scope = 'all' AND bucket = 'category'"
            ).fetchone()
            total = int(total_row["n"]) if total_row is not None else 0
            org_row = connection.execute(
                "SELECT COUNT(*) AS n FROM idx_assets "
                "WHERE organized_at IS NOT NULL AND organized_at != 0"
            ).fetchone()
            organized = int(org_row["n"]) if org_row is not None else 0
            state, _scanned, _sessions_total = self._listing_state_on(connection)
        return {
            "total": total,
            "unorganized": max(0, total - organized),
            "state": state,
        }

    def asset_header(self, asset_id: str) -> library_index.Asset | None:
        """Lightweight single-row lookup without fetching ``idx_occurrences``."""
        return self.asset(asset_id, occurrence_cap=0)

    def asset(
        self,
        asset_id: str,
        *,
        occurrence_cap: int | None = None,
        _connection: sqlite3.Connection | None = None,
    ) -> library_index.Asset | None:
        def _fetch(connection: sqlite3.Connection) -> library_index.Asset | None:
            row = connection.execute(
                "SELECT * FROM idx_assets WHERE asset_id = ?", (asset_id,)
            ).fetchone()
            if row is None:
                return None
            if occurrence_cap == 0:
                return _asset_from_row(row, ())
            occurrences = self._occurrences(
                connection, [asset_id], per_asset_limit=occurrence_cap
            ).get(asset_id, [])
            return _asset_from_row(row, occurrences)

        if _connection is not None:
            return _fetch(_connection)
        with self.read() as connection:
            return _fetch(connection)

    def asset_detail_bundle(
        self, asset_id: str, *, occurrence_cap: int = 200
    ) -> AssetDetailBundle | None:
        """Read one asset's full detail payload on ONE SQLite read snapshot."""
        with self.read() as connection:
            asset = self.asset(asset_id, occurrence_cap=occurrence_cap, _connection=connection)
            if asset is None:
                return None
            meta_ok = self._metadata_available(connection)
            if meta_ok:
                meta_row = connection.execute(
                    "SELECT * FROM assets WHERE asset_id = ?", (asset_id,)
                ).fetchone()
                metadata = dict(meta_row) if meta_row is not None else None
                tags = self._page_tags_on(connection, [asset_id]).get(asset_id, [])
                primary = self._primary_tags_on(connection, [asset_id]).get(asset_id)
                chat = self._chats_for_assets_on(connection, [asset_id]).get(asset_id)
            else:
                metadata = None
                tags = []
                primary = None
                chat = None
            preview = self._previews_for_assets_on(connection, [asset_id]).get(asset_id)
        return AssetDetailBundle(
            asset=asset,
            metadata=metadata,
            tags=tags,
            primary=primary,
            chat=chat,
            preview=preview,
        )

    def occurrences(
        self, asset_ids: Sequence[str], *, per_asset_limit: int | None = None
    ) -> dict[str, list[library_index.Occurrence]]:
        """Hydrate one page's occurrences. A page, never the catalog."""
        if not asset_ids:
            return {}
        with self.read() as connection:
            return self._occurrences(connection, asset_ids, per_asset_limit=per_asset_limit)

    def _occurrences(
        self,
        connection: sqlite3.Connection,
        asset_ids: Sequence[str],
        *,
        per_asset_limit: int | None = None,
    ) -> dict[str, list[library_index.Occurrence]]:
        found: dict[str, list[library_index.Occurrence]] = {}
        if not asset_ids:
            return found
        placeholders = ",".join("?" * len(asset_ids))
        if per_asset_limit is not None and per_asset_limit > 0:
            sql = (
                "SELECT * FROM ("
                "  SELECT *, ROW_NUMBER() OVER ("
                "    PARTITION BY asset_id ORDER BY last_ts DESC, session_id, child_id"
                "  ) AS _rn "
                f"  FROM idx_occurrences WHERE asset_id IN ({placeholders})"
                ") WHERE _rn <= ? "
                "ORDER BY asset_id, last_ts DESC, session_id, child_id"
            )
            query_params: list[Any] = [*asset_ids, int(per_asset_limit)]
        else:
            sql = (
                f"SELECT * FROM idx_occurrences WHERE asset_id IN ({placeholders}) "
                "ORDER BY first_ts, session_id, child_id"
            )
            query_params = list(asset_ids)
        for row in connection.execute(sql, query_params):
            asset_id = str(row["asset_id"])
            found.setdefault(asset_id, []).append(
                library_index.Occurrence(
                    session_id=str(row["session_id"]),
                    title=str(row["title"] or ""),
                    origin=str(row["origin"] or "mentioned"),
                    child_id=str(row["child_id"]) or None,
                    label=row["label"],
                    tool=str(row["tool"] or ""),
                    intent=row["intent"],
                    first_ts=float(row["first_ts"] or 0.0),
                    last_ts=float(row["last_ts"] or 0.0),
                    first_seq=int(row["first_seq"] or 0),
                    last_seq=int(row["last_seq"] or 0),
                    touches=int(row["touches"] or 1),
                    highlighted=bool(row["highlighted"]),
                )
            )
        return found

    @staticmethod
    def _counts_on(connection: sqlite3.Connection, scope: str) -> dict[str, dict[str, int]]:
        counts: dict[str, dict[str, int]] = {bucket: {} for bucket in COUNT_BUCKETS}
        for row in connection.execute(
            "SELECT bucket, value, n FROM idx_counts WHERE scope = ?", (scope,)
        ):
            bucket = str(row["bucket"])
            if bucket in counts:
                counts[bucket][str(row["value"])] = int(row["n"])
        return counts

    def counts(self, scope: str) -> dict[str, dict[str, int]]:
        """The sidebar counts for one scope, from ``idx_counts``."""
        with self.read() as connection:
            return self._counts_on(connection, scope)

    @staticmethod
    def _scoped_tags_on(connection: sqlite3.Connection, scope: str) -> list[dict[str, Any]]:
        clause = " WHERE i.is_final = 1" if scope == "final" else ""
        rows = connection.execute(
            "SELECT t.id, t.name, t.category, COUNT(*) AS n FROM tags t "
            "JOIN asset_tags at ON at.tag_id = t.id "
            "JOIN idx_assets i ON i.asset_id = at.asset_id"
            + clause
            + " GROUP BY t.id, t.name, t.category ORDER BY t.name COLLATE NOCASE",
        )
        return [
            {
                "id": str(row["id"]),
                "name": str(row["name"]),
                "category": str(row["category"]),
                "count": int(row["n"]),
            }
            for row in rows
        ]

    @staticmethod
    def _all_tags_on(connection: sqlite3.Connection) -> list[dict[str, Any]]:
        rows = connection.execute(
            "SELECT t.*, COUNT(a.asset_id) AS count FROM tags t "
            "LEFT JOIN asset_tags a ON a.tag_id = t.id "
            "GROUP BY t.id ORDER BY LOWER(t.name)"
        )
        return [
            {
                "id": str(row["id"]),
                "name": str(row["name"]),
                "category": str(row["category"]),
                "created_by": str(row["created_by"]),
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "count": int(row["count"]),
            }
            for row in rows
        ]

    def scoped_tags(self, scope: str) -> list[dict[str, Any]]:
        """Tag vocabulary restricted to a scope, with counts inside it.

        ``metadata.list_tags`` counts the whole store; a ``scope=final`` rail
        must not advertise tags only scratch assets carry.
        """
        with self.read() as connection:
            return self._scoped_tags_on(connection, scope)

    @staticmethod
    def _page_tags_on(
        connection: sqlite3.Connection, asset_ids: Sequence[str]
    ) -> dict[str, list[dict[str, Any]]]:
        found: dict[str, list[dict[str, Any]]] = {}
        if not asset_ids:
            return found
        placeholders = ",".join("?" * len(asset_ids))
        for row in connection.execute(
            "SELECT at.asset_id AS asset_id, t.id, t.name, t.category FROM asset_tags at "
            "JOIN tags t ON t.id = at.tag_id WHERE at.asset_id IN (%s) "
            "ORDER BY t.name COLLATE NOCASE" % placeholders,
            list(asset_ids),
        ):
            found.setdefault(str(row["asset_id"]), []).append(
                {
                    "id": str(row["id"]),
                    "name": str(row["name"]),
                    "category": str(row["category"]),
                }
            )
        return found

    def page_tags(self, asset_ids: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
        """Tags for the assets on one page (a page, never the catalog)."""
        if not asset_ids:
            return {}
        with self.read() as connection:
            return self._page_tags_on(connection, asset_ids)

    @staticmethod
    def _metadata_rows_on(
        connection: sqlite3.Connection, asset_ids: Sequence[str]
    ) -> dict[str, dict[str, Any]]:
        found: dict[str, dict[str, Any]] = {}
        if not asset_ids:
            return found
        placeholders = ",".join("?" * len(asset_ids))
        for row in connection.execute(
            "SELECT * FROM assets WHERE asset_id IN (%s)" % placeholders, list(asset_ids)
        ):
            found[str(row["asset_id"])] = dict(row)
        return found

    def metadata_rows(self, asset_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        """The authoritative ``assets`` rows for a page, for the projection."""
        if not asset_ids:
            return {}
        with self.read() as connection:
            return self._metadata_rows_on(connection, asset_ids)

    @staticmethod
    def _primary_tags_on(
        connection: sqlite3.Connection, asset_ids: Sequence[str]
    ) -> dict[str, str]:
        found: dict[str, str] = {}
        if not asset_ids:
            return found
        prefix = "primary_tag:"
        keys = [f"{prefix}{asset_id}" for asset_id in asset_ids]
        placeholders = ",".join("?" * len(keys))
        for row in connection.execute(
            f"SELECT key, value FROM state WHERE key IN ({placeholders})", keys
        ):
            found[str(row["key"])[len(prefix) :]] = str(row["value"])
        return found

    def primary_tags(self, asset_ids: Sequence[str]) -> dict[str, str]:
        if not asset_ids:
            return {}
        with self.read() as connection:
            return self._primary_tags_on(connection, asset_ids)

    @staticmethod
    def _chats_for_assets_on(
        connection: sqlite3.Connection, asset_ids: Sequence[str]
    ) -> dict[str, dict[str, Any]]:
        found: dict[str, dict[str, Any]] = {}
        if not asset_ids:
            return found
        placeholders = ",".join("?" * len(asset_ids))
        for row in connection.execute(
            f"SELECT * FROM chats WHERE asset_id IN ({placeholders})", list(asset_ids)
        ):
            found[str(row["asset_id"])] = dict(row)
        return found

    @staticmethod
    def _previews_for_assets_on(
        connection: sqlite3.Connection, asset_ids: Sequence[str]
    ) -> dict[str, dict[str, Any]]:
        found: dict[str, dict[str, Any]] = {}
        if not asset_ids:
            return found
        placeholders = ",".join("?" * len(asset_ids))
        for row in connection.execute(
            "SELECT asset_id, src, snippet, meta_json, pages, has_thumb, updated_at "
            f"FROM idx_previews WHERE asset_id IN ({placeholders})",
            list(asset_ids),
        ):
            meta = None
            raw_meta = row["meta_json"]
            if isinstance(raw_meta, str) and raw_meta:
                try:
                    parsed = json.loads(raw_meta)
                    if isinstance(parsed, dict):
                        meta = parsed
                except ValueError:
                    meta = None
            found[str(row["asset_id"])] = {
                "src": str(row["src"]),
                "snippet": row["snippet"],
                "meta": meta,
                "pages": row["pages"],
                "has_thumb": bool(row["has_thumb"]),
                "updated_at": float(row["updated_at"] or 0.0),
            }
        return found

    # -- thumbnails ---------------------------------------------------------

    def thumbnail_candidates(
        self, asset_ids: Iterable[str] | None = None, *, width: int = 480
    ) -> list[tuple[str, int]]:
        """``(asset_id, width)`` pairs whose cached WebP is missing at that width.

        ORDERED ``is_final DESC, last_ts DESC``: a migration run must spend its
        first work on the images the operator actually kept, not on the oldest
        scratch screenshot in the catalog.

        Staleness of the SOURCE is not decided here: that needs one stat per
        row, and the cheap filter ("no file on disk") is what keeps the sweep
        bounded. :meth:`ensure_thumbnail` re-checks ``src`` and regenerates when
        the source moved.
        """
        params = list(asset_ids or [])
        # No clause at all when there are no ids: SQLite accepts ``IN ()`` as
        # always-false, which silently turned the startup sweep into a no-op.
        clause = (" AND i.asset_id IN (%s)" % ",".join("?" * len(params))) if params else ""
        return self._missing_thumbnails(params, clause, width)

    def _missing_thumbnails(
        self, params: list[str], clause: str, width: int
    ) -> list[tuple[str, int]]:
        with self.read() as connection:
            rows = list(
                connection.execute(
                    "SELECT i.asset_id, i.path AS asset_path, i.digest, i.derived_name, "
                    "t.path AS thumb_path FROM idx_assets i "
                    "LEFT JOIN idx_thumbnails t ON t.asset_id = i.asset_id AND t.width = ? "
                    "WHERE i.category = 'image'" + clause + " "
                    "ORDER BY i.is_final DESC, i.last_ts DESC",
                    [width, *params],
                )
            )
        attachments: Any = None
        remote_cache: Path | None = None
        result: list[tuple[str, int]] = []
        for row in rows:
            thumb_path = row["thumb_path"]
            if thumb_path and os.path.isfile(str(thumb_path)):
                continue
            suffix = Path(str(row["derived_name"] or "")).suffix.lower()
            if suffix in (".svg", ".gif"):
                continue
            digest = row["digest"]
            if digest:
                if attachments is None:
                    from local_operator.remote_files.cache import cache_root
                    from local_operator.session.attachments import AttachmentStore

                    attachments = AttachmentStore(self.config_dir / "attachments")
                    remote_cache = cache_root(self.config_dir)
                digest_s = str(digest)
                if not attachments.path_for(digest_s).is_file() and not (
                    remote_cache is not None and (remote_cache / f"{digest_s}.bin").is_file()
                ):
                    continue
            else:
                asset_path = row["asset_path"]
                if not asset_path or not os.path.isfile(str(asset_path)):
                    continue
            result.append((str(row["asset_id"]), width))
        return result

    def _source_from_row(
        self, row: sqlite3.Row | None, *, allow_ooxml: bool = False
    ) -> tuple[Path, str, str] | None:
        if row is None:
            return None
        kind = str(row["kind"] or "")
        if kind != "image" and not (allow_ooxml and kind in ("pptx", "docx")):
            return None
        name = str(row["derived_name"] or "")
        digest = row["digest"]
        if digest:
            from local_operator.remote_files.cache import cache_root
            from local_operator.session.attachments import AttachmentStore

            path = AttachmentStore(self.config_dir / "attachments").path_for(str(digest))
            if not path.is_file():
                # A peer's media lands in the remote cache (precache or an open), and
                # its thumbnail is generated from there (remote files parity §5).
                cached = cache_root(self.config_dir) / f"{digest}.bin"
                if cached.is_file():
                    path = cached
        elif row["path"]:
            path = Path(str(row["path"]))
        else:
            return None
        return (
            path,
            str(row["content_type"] or "application/octet-stream"),
            Path(name).suffix.lower(),
        )

    def thumbnail_source(self, asset_id: str) -> tuple[Path, str, str] | None:
        """``(source path, content type, suffix)`` for an image asset, or ``None``.

        A digest artifact has no path of its own: the attachment store is where
        its bytes live, and that is what gets resized.
        """
        return self._source_from_row(self._thumb_row(asset_id))

    @staticmethod
    def _source_stamp(path: Path, digest: Any) -> str:
        """A digest asset's liveness is its digest: the digest IS the content, so a
        cache eviction of the source bytes never invalidates the thumbnail (§5)."""
        return f"a:{digest}" if digest else thumb_source_stamp(path)

    def _thumb_row(self, asset_id: str) -> sqlite3.Row | None:
        with self.read() as connection:
            return connection.execute(
                "SELECT asset_id, path, digest, derived_name, kind, content_type "
                "FROM idx_assets WHERE asset_id = ?",
                (asset_id,),
            ).fetchone()

    def _thumb_joined_row(
        self, asset_id: str, width: int, *, include_full_header: bool = False
    ) -> sqlite3.Row | None:
        """Fetch asset metadata and existing thumbnail row in one SQLite read.

        Images match exact ``width``; OOXML (``pptx``/``docx``) prefer exact
        ``width`` and fall back to any cached embedded thumbnail width so
        ``w=240`` and ``w=480`` both serve the extracted ``docProps/thumbnail``.
        """
        cols = (
            "i.*"
            if include_full_header
            else ("i.asset_id, i.path, i.digest, i.derived_name, i.kind, i.content_type")
        )
        with self.read() as connection:
            return connection.execute(
                f"SELECT {cols}, "
                "t.path AS thumb_path, t.key AS thumb_key, t.src AS thumb_src "
                "FROM idx_assets i "
                "LEFT JOIN idx_thumbnails t "
                "  ON t.asset_id = i.asset_id "
                " AND t.width = CASE "
                "      WHEN i.kind IN ('pptx', 'docx') THEN COALESCE("
                "        (SELECT width FROM idx_thumbnails "
                "         WHERE asset_id = i.asset_id AND width = ?), "
                "        (SELECT width FROM idx_thumbnails WHERE asset_id = i.asset_id "
                "         ORDER BY width DESC LIMIT 1)"
                "      ) "
                "      ELSE ? "
                "    END "
                "WHERE i.asset_id = ?",
                (width, width, asset_id),
            ).fetchone()

    def _live_target_from_joined(
        self, row: sqlite3.Row, source: tuple[Path, str, str]
    ) -> Path | None:
        thumb_path = row["thumb_path"]
        thumb_src = row["thumb_src"]
        if not thumb_path or not thumb_src:
            return None
        path, _content_type, suffix = source
        if suffix in (".svg", ".gif"):
            return None
        target = Path(str(thumb_path))
        if not target.is_file():
            # Backwards-compat fallback between sharded (<key[:2]>/<key>.webp)
            # and legacy flat (<key>.webp) layouts under cache/library/thumbs.
            thumbs_dir = self.config_dir / "cache" / "library" / "thumbs"
            flat = thumbs_dir / target.name
            if flat != target and flat.is_file():
                target = flat
            else:
                return None
        # ``src`` is the source's stat identity — one stat, never a content
        # hash: re-reading a 4 MB image per grid request is the cost this cache
        # exists to remove.
        return target if str(thumb_src) == self._source_stamp(path, row["digest"]) else None

    def thumb_is_live(self, asset_id: str, width: int) -> Path | None:
        """The cached file for THIS width when it is present and still matches."""
        row = self._thumb_joined_row(asset_id, width)
        if row is None:
            return None
        source = self._source_from_row(row, allow_ooxml=True)
        if source is None:
            return None
        return self._live_target_from_joined(row, source)

    def thumb_lookup(self, asset_id: str, width: int) -> ThumbLookup | None:
        """One-connection header + live thumbnail lookup for ``service.thumbnail()``."""
        row = self._thumb_joined_row(asset_id, width, include_full_header=True)
        if row is None:
            return None
        asset = _asset_from_row(row, ())
        source = self._source_from_row(row, allow_ooxml=True)
        if source is None:
            return ThumbLookup(
                asset=asset,
                live_path=None,
                live_content_type=None,
                source_path=None,
                source_suffix=Path(asset.derived_name or "").suffix.lower(),
            )
        live = self._live_target_from_joined(row, source)
        live_mime = _thumb_mime_for_path(live) if live is not None else None
        return ThumbLookup(
            asset=asset,
            live_path=live,
            live_content_type=live_mime,
            source_path=source[0],
            source_suffix=source[2],
        )

    def _thumb_target(self, key: str, ext: str = ".webp") -> Path:
        """Sharded thumbnail path ``thumbs/<key[:2]>/<key><ext>``."""
        cache_dir = self.config_dir / "cache" / "library" / "thumbs"
        shard = key[:2] if len(key) >= 2 else "00"
        return cache_dir / shard / f"{key}{ext}"

    def ensure_thumbnail(self, asset_id: str, *, width: int, quality: int) -> str | None:
        """Generate the cached WebP for one asset at one width.

        NEVER on a request path: the caller is the indexer's thumbnail thread.
        A no-op when a live file already exists at that width, and one row per
        ``(asset, width)`` — a single slot per asset could only ever serve the
        width generated last, which is what handed ``w=240`` callers the
        full-size original.
        """
        row = self._thumb_joined_row(asset_id, width)
        if row is None:
            return None
        source = self._source_from_row(row)
        if source is None:
            return None
        live = self._live_target_from_joined(row, source)
        if live is not None:
            return str(live)
        path, _content_type, suffix = source
        if suffix in (".svg", ".gif") or not path.is_file():
            # Rasterising an animated GIF or a vector loses the thing the user
            # wants; those are served original by the route.
            return None
        Image = _image_module()
        if Image is None:
            # Pillow is an optional extra. Serving the original is honest.
            return None
        key = _thumb_key(path, width)
        if not key:
            return None
        target = self._thumb_target(key, ".webp")
        temp: Path | None = None
        # Set only once the WebP for THIS content is on disk: the peer-won
        # fallback below is valid for a failed replace, never for a failed
        # decode (the source may have changed since ``key`` was hashed, and the
        # target at that key would then be the OLD picture).
        saved = False
        try:
            with Image.open(path) as image:
                image.load()
                if image.width > width:
                    height = max(1, round(image.height * width / image.width))
                    image = image.resize((width, height), Image.Resampling.LANCZOS)
                if image.mode not in ("RGB", "RGBA"):
                    image = image.convert("RGBA")
                target.parent.mkdir(parents=True, exist_ok=True)
                # Atomic: a reader must never see a half-written WebP. The temp
                # name must be unique PER WRITE, not per process (see
                # ``library.atomic``): the indexer's thread and an on-demand
                # caller share a pid.
                temp = unique_temp(target)
                image.save(temp, "WEBP", quality=quality)
                saved = True
                os.replace(temp, target)
                temp = None
        except Exception as error:  # noqa: BLE001 - a thumbnail is cosmetic; the row still works
            if temp is not None:
                # Never strand a partial temp in the cache: nothing else reaps it.
                with suppress(OSError):
                    temp.unlink(missing_ok=True)
            with suppress(OSError):
                target.parent.rmdir()
            # The name is the source CONTENT hash plus the width, so once this
            # call has encoded that content, a target a concurrent writer already
            # published is the very file this call was making. Losing that race
            # is success, not "no thumbnail".
            if not (saved and key and target.is_file()):
                logger.debug("library: thumbnail failed for %s", asset_id, exc_info=True)
                return None
            logger.debug(
                "library: thumbnail for %s already published by a peer (%s)",
                asset_id,
                type(error).__name__,
            )
        stamp = self._source_stamp(path, row["digest"])
        with self.write() as connection:
            connection.execute(
                "INSERT INTO idx_thumbnails(asset_id, width, path, key, src, created_at) "
                "VALUES(?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(asset_id, width) DO UPDATE SET path = excluded.path, "
                "key = excluded.key, src = excluded.src, created_at = excluded.created_at",
                (asset_id, width, str(target), key, stamp, time.time()),
            )
        return str(target)

    def save_ooxml_thumbnail(
        self,
        asset_id: str,
        thumb_bytes: bytes,
        thumb_ext: str,
        src_stamp: str,
        *,
        width: int = 480,
        quality: int = 82,
    ) -> str | None:
        """Cache an embedded OOXML ``docProps/thumbnail.*`` into ``idx_thumbnails``."""
        if not thumb_bytes or not src_stamp:
            return None
        digest = hashlib.sha256(thumb_bytes).hexdigest()[:16]
        key = f"{digest}-{width}"
        Image = _image_module()
        target: Path
        temp: Path | None = None
        try:
            if Image is not None:
                with Image.open(io.BytesIO(thumb_bytes)) as image:
                    image.load()
                    if image.width > width:
                        height = max(1, round(image.height * width / image.width))
                        image = image.resize((width, height), Image.Resampling.LANCZOS)
                    if image.mode not in ("RGB", "RGBA"):
                        image = image.convert("RGBA")
                    target = self._thumb_target(key, ".webp")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temp = unique_temp(target)
                    image.save(temp, "WEBP", quality=quality)
            else:
                # Pillow-absent fallback: verify actual JPEG/PNG magic bytes
                # rather than trusting archive member extensions blindly.
                if thumb_bytes.startswith(b"\xff\xd8\xff"):
                    sniffed_ext = ".jpg"
                elif thumb_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
                    sniffed_ext = ".png"
                else:
                    return None
                target = self._thumb_target(key, sniffed_ext)
                target.parent.mkdir(parents=True, exist_ok=True)
                temp = unique_temp(target)
                temp.write_bytes(thumb_bytes)
            os.replace(temp, target)
            temp = None
        except Exception:  # noqa: BLE001 - thumbnail caching is best-effort
            if temp is not None:
                with suppress(OSError):
                    temp.unlink(missing_ok=True)
            logger.debug("library: ooxml thumbnail failed for %s", asset_id, exc_info=True)
            return None
        with self.write() as connection:
            connection.execute(
                "INSERT INTO idx_thumbnails(asset_id, width, path, key, src, created_at) "
                "VALUES(?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(asset_id, width) DO UPDATE SET path = excluded.path, "
                "key = excluded.key, src = excluded.src, created_at = excluded.created_at",
                (asset_id, width, str(target), key, src_stamp, time.time()),
            )
        return str(target)

    def thumb_size(self) -> tuple[int, int]:
        """``(files, bytes)`` of the thumbnail cache (both flat and sharded)."""
        root = self.config_dir / "cache" / "library" / "thumbs"
        if is_link(root) or not root.is_dir():
            return (0, 0)
        files = 0
        total = 0
        try:
            entries = list(os.scandir(root))
        except OSError:
            return (0, 0)
        for entry in entries:
            try:
                if is_link(entry):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    for child in os.scandir(entry.path):
                        try:
                            if is_link(child) or not child.is_file(follow_symlinks=False):
                                continue
                            size = child.stat(follow_symlinks=False).st_size
                        except OSError:
                            continue
                        if size:
                            files += 1
                            total += size
                elif entry.is_file(follow_symlinks=False):
                    size = entry.stat(follow_symlinks=False).st_size
                    if size:
                        files += 1
                        total += size
            except OSError:
                continue
        return (files, total)

    def prune_orphan_thumbnails(self, *, grace_s: float = 60.0) -> int:
        """Delete cached thumbnail files no longer referenced by ``idx_thumbnails``.

        Strict containment & concurrency rules:
        - Never follows symlinks (neither shard directories nor leaf files) and
          verifies ``resolved.is_relative_to(root.resolve())`` before unlinking.
        - Applies ``grace_s`` to ALL candidate files (including ``.webp``/``.jpg``
          /``.png``/``.tmp``) so a thumbnail just published by ``library-thumbs``
          between our DB snapshot and its ``INSERT INTO idx_thumbnails`` commit
          is never deleted mid-flight.
        """
        root = self.config_dir / "cache" / "library" / "thumbs"
        if is_link(root) or not root.is_dir():
            return 0
        try:
            root_resolved = root.resolve()
        except OSError:
            return 0
        try:
            with self.read() as connection:
                live = {
                    str(Path(str(row["path"])).resolve())
                    for row in connection.execute("SELECT path FROM idx_thumbnails")
                    if row["path"]
                }
        except IndexUnavailable:
            return 0
        cutoff = time.time() - max(0.0, grace_s)
        candidates: list[Path] = []
        shard_dirs: list[Path] = []
        try:
            with os.scandir(root) as top_iter:
                for entry in top_iter:
                    if is_link(entry):
                        continue
                    entry_path = Path(entry.path)
                    if entry.is_dir(follow_symlinks=False):
                        try:
                            if not entry_path.resolve().is_relative_to(root_resolved):
                                continue
                        except OSError:
                            continue
                        shard_dirs.append(entry_path)
                        try:
                            with os.scandir(entry.path) as child_iter:
                                for child in child_iter:
                                    if is_link(child) or not child.is_file(follow_symlinks=False):
                                        continue
                                    candidates.append(Path(child.path))
                        except OSError:
                            continue
                    elif entry.is_file(follow_symlinks=False):
                        candidates.append(entry_path)
        except OSError:
            return 0
        removed = 0
        for candidate in candidates:
            try:
                if is_link(candidate):
                    continue
                resolved_path = candidate.resolve()
                if not resolved_path.is_relative_to(root_resolved):
                    continue
                if str(resolved_path) in live:
                    continue
                if candidate.lstat().st_mtime > cutoff:
                    continue
                candidate.unlink()
                removed += 1
            except OSError:
                continue
        for shard_dir in shard_dirs:
            with suppress(OSError):
                if not is_link(shard_dir) and shard_dir.resolve().is_relative_to(root_resolved):
                    shard_dir.rmdir()
        return removed

    # -- previews -----------------------------------------------------------

    def preview_candidates(
        self, asset_ids: Iterable[str] | None = None, *, limit: int = 200
    ) -> list[str]:
        """Local previewable assets to extract or refresh, kept first.

        When ``asset_ids`` is ``None`` (the startup sweep), returns only assets
        missing an ``idx_previews`` row. When explicit ``asset_ids`` are passed
        (dirty/re-indexed assets), includes already-cached rows so modified local
        files refresh their snippet and OOXML thumbnail while ``ensure_preview``
        skips unchanged stamps cheaply.
        """
        kinds = sorted(library_previews.PREVIEWABLE_KINDS)
        kind_placeholders = ",".join("?" * len(kinds))
        params: list[Any] = list(kinds)
        ids = list(dict.fromkeys(asset_ids or ()))
        if ids:
            id_placeholders = ",".join("?" * len(ids))
            params.extend(ids)
            params.append(max(1, int(limit)))
            with self.read() as connection:
                rows = connection.execute(
                    "SELECT i.asset_id FROM idx_assets i "
                    f"WHERE i.remote = 0 AND i.kind IN ({kind_placeholders}) "
                    f"AND i.asset_id IN ({id_placeholders}) "
                    "ORDER BY i.is_final DESC, i.last_ts DESC LIMIT ?",
                    params,
                )
                return [str(row["asset_id"]) for row in rows]
        params.append(max(1, int(limit)))
        with self.read() as connection:
            rows = connection.execute(
                "SELECT i.asset_id FROM idx_assets i "
                "LEFT JOIN idx_previews p ON p.asset_id = i.asset_id "
                f"WHERE i.remote = 0 AND i.kind IN ({kind_placeholders}) "
                "AND p.asset_id IS NULL "
                "ORDER BY i.is_final DESC, i.last_ts DESC LIMIT ?",
                params,
            )
            return [str(row["asset_id"]) for row in rows]

    def ensure_preview(
        self,
        asset_id: str,
        *,
        deny: Callable[[str], bool] | None = None,
        width: int = 480,
        quality: int = 82,
    ) -> bool:
        """Extract and persist ``idx_previews`` for one local asset.

        Always stamps ``src`` (including a negative/empty row when extraction
        yields nothing or refuses a corrupt/oversize/denied file) so the
        background worker never retries a broken file until its mtime/size
        changes. Returns ``True`` if a row was written.
        """
        with self.read() as connection:
            row = connection.execute(
                "SELECT i.asset_id, i.path, i.digest, i.derived_name, i.kind, i.remote, "
                "p.src AS preview_src "
                "FROM idx_assets i "
                "LEFT JOIN idx_previews p ON p.asset_id = i.asset_id "
                "WHERE i.asset_id = ?",
                (asset_id,),
            ).fetchone()
        if row is None or row["remote"]:
            return False
        kind = str(row["kind"] or "")
        if kind not in library_previews.PREVIEWABLE_KINDS:
            return False
        digest = row["digest"]
        if digest:
            from local_operator.session.attachments import AttachmentStore

            local_path = AttachmentStore(self.config_dir / "attachments").path_for(str(digest))
        elif row["path"]:
            local_path = Path(str(row["path"]))
        else:
            return False
        stamp = self._source_stamp(local_path, digest)
        if not stamp:
            return False
        if row["preview_src"] and str(row["preview_src"]) == stamp:
            return False
        extracted = library_previews.extract_preview(
            local_path,
            kind,
            str(row["derived_name"] or ""),
            config_dir=self.config_dir,
            deny=deny,
            allow_heavy=True,
        )
        snippet: str | None = None
        meta_json: str | None = None
        pages: int | None = None
        has_thumb = 0
        if extracted is not None:
            snippet = extracted.snippet
            if extracted.meta is not None:
                meta_json = json.dumps(extracted.meta, ensure_ascii=False, separators=(",", ":"))
            pages = extracted.pages
            if extracted.thumb_bytes and kind in ("pptx", "docx"):
                saved_thumb = self.save_ooxml_thumbnail(
                    asset_id,
                    extracted.thumb_bytes,
                    extracted.thumb_ext or ".jpg",
                    stamp,
                    width=width,
                    quality=quality,
                )
                has_thumb = 1 if saved_thumb else 0
        with self.write() as connection:
            connection.execute(
                "INSERT INTO idx_previews(asset_id, src, snippet, meta_json, pages, has_thumb, "
                "updated_at) VALUES(?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(asset_id) DO UPDATE SET src = excluded.src, "
                "snippet = excluded.snippet, meta_json = excluded.meta_json, "
                "pages = excluded.pages, has_thumb = excluded.has_thumb, "
                "updated_at = excluded.updated_at",
                (asset_id, stamp, snippet, meta_json, pages, has_thumb, time.time()),
            )
        return True

    def refresh_session_title(
        self, connection: sqlite3.Connection, session_id: str, title: str
    ) -> set[str]:
        """Rewrite the denormalised title for one session; return affected assets.

        A ``/rename`` writes only the title sidecar, so no journal signature
        moves. Without this the Library would keep showing the old name until
        the conversation was used again.
        """
        affected = {
            str(row["asset_id"])
            for row in connection.execute(
                "SELECT DISTINCT asset_id FROM idx_occurrences WHERE session_id = ?",
                (session_id,),
            )
        }
        connection.execute(
            "UPDATE idx_occurrences SET title = ? WHERE session_id = ?", (title, session_id)
        )
        connection.execute(
            "UPDATE idx_sessions SET title = ?, title_key = ? WHERE session_id = ?",
            (title, title, session_id),
        )
        return affected

    def occurrence_assets(self, session_id: str) -> set[str]:
        """Asset ids that currently have an occurrence in one session."""
        with self.read() as connection:
            return {
                str(row["asset_id"])
                for row in connection.execute(
                    "SELECT DISTINCT asset_id FROM idx_occurrences WHERE session_id = ?",
                    (session_id,),
                )
            }

    def incomplete_sessions(self) -> int:
        """Sessions still owed a scan, from the state counters reconcile writes."""
        state = self.state()
        total = self._int_state(state, STATE_SESSIONS_TOTAL)
        with self.read() as connection:
            scanned = self._count_sessions(connection, complete=True)
        return max(0, total - scanned)

    def object(self, asset_id: str) -> library_index.Asset | None:
        """Alias kept explicit for callers that want the id lookup, not a page."""
        return self.asset(asset_id)

    @staticmethod
    def _truncate_wal_if_wal(connection: sqlite3.Connection) -> None:
        """Non-blocking ``PASSIVE`` then ``busy_timeout=0`` ``TRUNCATE`` checkpoint in WAL mode."""
        try:
            mode_row = connection.execute("PRAGMA journal_mode").fetchone()
            if mode_row is None or str(mode_row[0]).lower() != "wal":
                return
            row = connection.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
            if row is None or row[0] != 0 or row[1] < 0 or row[1] != row[2]:
                return
            timeout_row = connection.execute("PRAGMA busy_timeout").fetchone()
            prev_timeout = int(timeout_row[0]) if timeout_row is not None else 0
            connection.execute("PRAGMA busy_timeout=0")
            try:
                connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
            finally:
                connection.execute("PRAGMA busy_timeout=%d" % prev_timeout)
        except sqlite3.Error:
            logger.debug("library store: wal_checkpoint(TRUNCATE) skipped/failed", exc_info=True)

    def maintain_vacuum(
        self,
        *,
        incremental_pages: int = _INCREMENTAL_VACUUM_PAGES,
        full_vacuum_min_freelist_bytes: int = _FULL_VACUUM_MIN_FREELIST_BYTES,
        full_vacuum_min_freelist_ratio: float = _FULL_VACUUM_MIN_FREELIST_RATIO,
        min_free_disk_bytes: int = _FULL_VACUUM_MIN_FREE_DISK_BYTES,
    ) -> str:
        """Reclaim freed SQLite pages in ``library.sqlite3``, fail-soft.

        Runs ``PRAGMA incremental_vacuum(incremental_pages)`` when the database
        is already in ``auto_vacuum=INCREMENTAL`` (mode 2). For legacy databases
        (mode != 2) whose freelist exceeds both ``full_vacuum_min_freelist_bytes``
        (16 MiB) and ``full_vacuum_min_freelist_ratio`` (15%), checks free disk
        headroom (``max(2 * est_live_bytes, 1 GiB)``) and performs a one-time
        ``PRAGMA auto_vacuum=INCREMENTAL; VACUUM``. Follows both vacuum modes
        with a non-fatal ``PRAGMA wal_checkpoint(TRUNCATE)`` when in WAL mode.
        """
        if not self.path.exists():
            return "missing"
        try:
            with self._connect() as connection:
                av_row = connection.execute("PRAGMA auto_vacuum").fetchone()
                pc_row = connection.execute("PRAGMA page_count").fetchone()
                fl_row = connection.execute("PRAGMA freelist_count").fetchone()
                ps_row = connection.execute("PRAGMA page_size").fetchone()
                if av_row is None or pc_row is None or fl_row is None or ps_row is None:
                    return "noop"
                auto_vacuum = int(av_row[0])
                page_count = int(pc_row[0])
                freelist_count = int(fl_row[0])
                page_size = int(ps_row[0])
                if page_count <= 0 or page_size <= 0:
                    return "noop"
                freelist_bytes = freelist_count * page_size
                freelist_ratio = freelist_count / page_count
                if (
                    auto_vacuum != 2
                    and freelist_bytes > full_vacuum_min_freelist_bytes
                    and freelist_ratio > full_vacuum_min_freelist_ratio
                ):
                    est_live_bytes = max(0, (page_count - freelist_count) * page_size)
                    required_free = max(2 * est_live_bytes, min_free_disk_bytes)
                    try:
                        free_bytes = shutil.disk_usage(self.path.parent).free
                    except OSError:
                        free_bytes = 0
                    if free_bytes >= required_free:
                        connection.commit()
                        connection.execute("PRAGMA auto_vacuum=INCREMENTAL")
                        connection.execute("VACUUM")
                        self._truncate_wal_if_wal(connection)
                        return "vacuum"
                    return "skipped_low_disk"
                if auto_vacuum == 2 and freelist_count > 0:
                    # ``PRAGMA incremental_vacuum(N)`` yields one row per freed
                    # page; draining with ``fetchall()`` reclaims up to N pages.
                    connection.execute(
                        f"PRAGMA incremental_vacuum({max(1, incremental_pages)})"
                    ).fetchall()
                    connection.commit()
                    self._truncate_wal_if_wal(connection)
                    return "incremental_vacuum"
                return "noop"
        except (IndexUnavailable, sqlite3.Error, OSError):
            logger.debug("library store vacuum maintenance skipped/failed", exc_info=True)
            return "error"


def maintain_library_vacuum(config_dir: str | Path, **kwargs: Any) -> str:
    """Periodic vacuum maintenance helper for ``<config_dir>/library/library.sqlite3``."""
    db_path = Path(config_dir) / DB_DIRNAME / DB_FILENAME
    if not db_path.exists():
        return "missing"
    return LibraryStore(Path(config_dir)).maintain_vacuum(**kwargs)


# ---------------------------------------------------------------------------
# SQL fragments
# ---------------------------------------------------------------------------


def _image_module() -> Any:
    """Pillow's ``Image`` module, or ``None`` when the optional extra is absent.

    A named seam rather than an inline import: the thumbnail tests need a fake
    decoder, and swapping ``sys.modules["PIL"]`` for one leaked into later tests
    (a real generation then fell back to "no Pillow").
    """
    try:
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError:
        return None
    return Image


def thumb_source_stamp(path: Path) -> str:
    """Identity of the SOURCE bytes: a moved file invalidates its thumbnail.

    Size plus nanosecond mtime, not a content hash: this is computed on every
    thumbnail READ to decide liveness, and hashing a 4 MB image per grid row is
    exactly the cost the off-request-path design exists to remove.
    """
    try:
        info = path.stat()
    except OSError:
        return ""
    return hashlib.sha256(
        f"{path}:{int(info.st_size)}:{int(info.st_mtime_ns)}".encode("utf-8")
    ).hexdigest()[:16]


def _thumb_key(path: Path, width: int) -> str:
    """Cache key: the source CONTENT hash (first 16 hex) plus the width.

    Content, not path, because two sessions can reference the same image by
    different spellings and one resized WebP serves both. Reading the file is
    affordable here and only here — generation already opens it.
    """
    try:
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()[:16]
    except OSError:
        return ""
    return f"{digest}-{width}"


def _thumb_mime_for_path(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        return "image/jpeg"
    if suffix == ".png":
        return "image/png"
    return "image/webp"


def _where_clause(query: ListingQuery) -> tuple[list[str], list[Any]]:
    where: list[str] = []
    params: list[Any] = []
    if query.scope == "final":
        where.append("i.is_final = 1")
    for column, values in (
        ("category", query.categories),
        ("kind", query.kinds),
        ("origin_group", query.origin_groups),
    ):
        if values:
            where.append(f"i.{column} IN ({','.join('?' * len(values))})")
            params.extend(sorted(values))
    if query.origins:
        mask = origins_to_mask(query.origins)
        if mask:
            where.append("(i.origins_mask & ?) != 0")
            params.append(mask)
        else:
            where.append("1 = 0")
    if query.highlighted is not None:
        where.append("i.highlighted = ?")
        params.append(1 if query.highlighted else 0)
    if query.favorite is not None:
        where.append("i.favorite = ?")
        params.append(1 if query.favorite else 0)
    if query.organized is not None:
        where.append(
            "(i.organized_at IS NOT NULL AND i.organized_at != 0)"
            if query.organized
            else "(i.organized_at IS NULL OR i.organized_at = 0)"
        )
    if query.tag:
        # One tag id today (``Query.tag``), so ``tag_mode`` is a no-op here; the
        # EXISTS form is what a multi-tag ``tag_mode=any`` would extend.
        where.append(
            "EXISTS (SELECT 1 FROM asset_tags at WHERE at.asset_id = i.asset_id AND at.tag_id = ?)"
        )
        params.append(query.tag)
    session_ids = set(query.session_ids)
    if query.session:
        session_ids.add(query.session)
    if session_ids:
        where.append(
            "EXISTS (SELECT 1 FROM idx_occurrences o WHERE o.asset_id = i.asset_id "
            "AND o.session_id IN (%s))" % ",".join("?" * len(session_ids))
        )
        params.extend(sorted(session_ids))
    return where, params


_ORDER_SQL: Final = {
    "recent": "i.last_ts",
    "modified": "i.last_ts",
    "name": "i.effective_name COLLATE NOCASE",
    "kind": "i.kind",
    "size": "COALESCE(i.size_bytes, 0)",
    "created": "i.first_ts",
    "organized": "COALESCE(i.organized_at, 0)",
}


def _order_clause(sort: str, order: str | None) -> str:
    """``ORDER BY`` for one sort, keeping the old ``(key, asset_id)`` tie-break.

    ``order`` decides BOTH directions, exactly as the old ``reverse=`` did: the
    tie-break reversed with the sort key, so a page boundary stayed stable.

    NAME ORDER IS ASCII-ONLY. ``COLLATE NOCASE`` folds A-Z and nothing else,
    where the removed Python sort used ``str.lower()`` and ordered Unicode case
    pairs ("École" before "école" here, after it there). Sorting in SQL is what
    makes a name sort an index scan instead of a full materialisation; a
    Unicode fold would need a stored ``casefold`` column kept in sync on every
    rename. Documented here, pinned by a test.
    """
    # Mirrors ``service.DEFAULT_ORDER``: "name" and "kind" are A-Z by default
    # and everything else is newest/largest first. A caller that passes a Query
    # supplies ``effective_order`` and never reaches this fallback.
    default = "asc" if sort in ("name", "kind") else "desc"
    direction = (order or default).upper()
    if direction not in ("ASC", "DESC"):
        direction = "ASC"
    terms = [_ORDER_SQL.get(sort, _ORDER_SQL["recent"])]
    if sort == "kind":
        # The old key was ``(kind, name.lower(), id)``: a kind bucket is a name
        # list, not an arbitrary order.
        terms.append("i.effective_name COLLATE NOCASE")
    terms.append("i.asset_id")
    return " ORDER BY " + ", ".join(f"{term} {direction}" for term in terms)


# ---------------------------------------------------------------------------
# Projections
# ---------------------------------------------------------------------------


def _effective_from_row(value: Any, source: Any, derived: str) -> str:
    """user > librarian > agent > derived, in Python (see ``service._effective``)."""
    if isinstance(value, str) and value and source in ("user", "librarian", "agent"):
        return value
    return derived or ""


def is_final(asset: library_index.Asset) -> bool:
    """The operator's kept set: a highlight, or an artifact the agent produced.

    Mentioned and merely-created scratch files are excluded from the ``final``
    scope; ``all`` still indexes and serves them. Defined here rather than in
    the service because the INDEXER has to write it into ``idx_assets.is_final``
    and the service has to filter on it — two spellings would drift.
    """
    return bool(asset.highlighted or asset.origin_group == "generated")


def _aggregate(
    asset_id: str,
    key: str,
    rows: Sequence[sqlite3.Row],
) -> library_index.Asset | None:
    """One asset from its occurrence rows — the SQL-side ``index._build_assets``.

    Deliberately the same merge rules, in the same order: first non-null ``path``
    / ``size`` / ``width`` / ``height``, last non-null ``duration_s``, strongest
    origin wins the row's ``origin`` while ``origins`` keeps every raw origin.
    """
    asset = library_index.Asset(key=key or _key_from_rows(rows), id=asset_id)
    if not asset.key:
        return None
    derived = ""
    for row in rows:
        path = row["path"]
        if asset.path is None and path:
            asset.path = str(path)
        if asset.digest is None and key.startswith("a:"):
            asset.digest = key[2:]
        if row["name"]:
            derived = str(row["name"])
        classification = classify.classify(derived or asset.path or "", row["content_type"])
        asset.kind = classification.kind
        asset.category = classification.category
        asset.content_type = classification.content_type
        for target, column in (
            ("size_bytes", "size_bytes"),
            ("width", "width"),
            ("height", "height"),
        ):
            value = row[column]
            if value is not None and getattr(asset, target) is None:
                setattr(asset, target, value)
        if row["duration_s"] is not None:
            asset.duration_s = float(row["duration_s"])
        origin = str(row["origin"] or "mentioned")
        if origin not in library_index.ORIGINS:
            origin = "mentioned"
        occurrence = library_index.Occurrence(
            session_id=str(row["session_id"]),
            title=str(row["title"] or ""),
            origin=origin,
            child_id=str(row["child_id"]) or None,
            label=row["label"],
            tool=str(row["tool"] or ""),
            intent=row["intent"],
            first_ts=float(row["first_ts"] or 0.0),
            last_ts=float(row["last_ts"] or 0.0),
            first_seq=int(row["first_seq"] or 0),
            last_seq=int(row["last_seq"] or 0),
            touches=int(row["touches"] or 1),
            highlighted=bool(row["highlighted"]),
        )
        asset.occurrences.append(occurrence)
        if origin not in asset.origins:
            asset.origins.append(origin)
        asset.highlighted = asset.highlighted or occurrence.highlighted or origin == "highlight"
    if not asset.derived_name:
        asset.derived_name = derived or _basename(asset.path) or (asset.digest or "") or asset.id
    if asset.kind == "other" and asset.digest:
        classification = classify.classify(asset.derived_name, asset.content_type)
        asset.kind, asset.category = classification.kind, classification.category
    # ``_build_assets`` sorted the raw origins by their vocabulary order, which
    # is what makes ``origin`` ("strongest first") the first element.
    asset.origins.sort(key=library_index.ORIGINS.index)
    # REMOTE iff every occurrence is a peer's: a digest this device also holds in a
    # local session is a LOCAL asset (one asset, two occurrences) and opens locally.
    devices = [str(row["origin_device"] or "") for row in rows]
    if devices and all(devices):
        asset.remote = {
            "device_id": devices[0],
            "device_name": str(rows[0]["origin_device_name"] or ""),
        }
    return asset


def _key_from_rows(rows: Sequence[sqlite3.Row]) -> str:
    """Recover a key when the idx row was never written (a rebuild edge case)."""
    for row in rows:
        try:
            return identity.key_for(row["path"], None)
        except ValueError:
            continue
    return ""


def _basename(path: str | None) -> str:
    return os.path.basename(path) if path else ""


def _asset_from_row(
    row: sqlite3.Row, occurrences: Sequence[library_index.Occurrence]
) -> library_index.Asset:
    """Rebuild the :class:`Asset` an existing projection expects from an idx row."""
    keys = row.keys()
    stored_session_count = (
        int(row["session_count"])
        if "session_count" in keys and row["session_count"] is not None
        else None
    )
    asset = library_index.Asset(
        key=str(row["key"]),
        id=str(row["asset_id"]),
        path=row["path"],
        digest=row["digest"],
        derived_name=str(row["derived_name"] or ""),
        kind=str(row["kind"] or "other"),
        category=str(row["category"] or "other"),
        content_type=str(row["content_type"] or "application/octet-stream"),
        size_bytes=row["size_bytes"],
        width=row["width"],
        height=row["height"],
        duration_s=row["duration_s"],
        origins=list(json.loads(row["origins"] or "[]")),
        highlighted=bool(row["highlighted"]),
        stored_first_ts=float(row["first_ts"] or 0.0) if "first_ts" in keys else None,
        stored_last_ts=float(row["last_ts"] or 0.0) if "last_ts" in keys else None,
        stored_session_count=stored_session_count,
    )
    asset.occurrences = list(occurrences)
    if "remote" in keys and row["remote"]:
        asset.remote = {
            "device_id": str(row["remote_device"] or ""),
            "device_name": str(row["remote_device_name"] or ""),
        }
    return asset


__all__ = [
    "AssetDetailBundle",
    "DB_PATH_PARTS",
    "IndexUnavailable",
    "LibraryStore",
    "ListingBundle",
    "ORIGIN_BITS",
    "SCHEMA_VERSION",
    "STATE_BACKFILL_DONE",
    "STATE_BUILT_AT",
    "STATE_LAST_RECONCILE",
    "STATE_REVISION",
    "STATE_SESSIONS_SCANNED",
    "STATE_SESSIONS_TOTAL",
    "ThumbLookup",
    "_KEEPERS",
    "_keep_open",
    "fts_expression",
    "is_final",
    "maintain_library_vacuum",
    "origins_to_mask",
    "release_keepers",
    "search_tokens",
]
