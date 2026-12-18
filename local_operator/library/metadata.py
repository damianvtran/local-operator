"""Authoritative Library metadata in SQLite (design §3.1).

WHY SQLITE AND NOT THE DERIVED INDEX. The index is rebuilt whenever a journal
changes; anything the user typed must survive that rebuild and must survive the
file disappearing entirely (a returning file keeps its name, description and
tags). So this store is the source of truth for everything the user or the
Librarian decided, and the index only contributes derived names.

CONCURRENCY. One connection per call, never a shared connection: FastAPI runs
handlers on several threads, and sqlite3 connections are not safely shareable
across them. WAL plus ``busy_timeout=5000`` gives readers a concurrent writer
and makes a short write burst queue rather than fail. Every write is one
``BEGIN IMMEDIATE`` transaction; a multi-row tag replacement can never be
observed half-applied.

FAILURE POLICY. A corrupt, unreadable or FUTURE-version database answers an
empty catalog on every read instead of raising into a request. Writes raise
:class:`MetadataUnavailable`, which the route turns into a typed refusal: a
user edit that cannot be recorded must not silently vanish.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

logger = logging.getLogger(__name__)

SCHEMA_VERSION: Final = 1

#: The authoritative table whose presence proves the schema exists in the file a
#: connection has open. ``tags`` is the smallest of the four (``assets``,
#: ``asset_tags``, ``chats``, ``tags``) and every derived trigger attaches to one
#: of them, so its absence is the state that used to surface as a bare
#: ``no such table: tags`` out of a metadata-first read.
SCHEMA_SENTINEL: Final = "tags"
DB_DIRNAME: Final = "library"
DB_FILENAME: Final = "library.sqlite3"

MAX_TAGS_PER_ASSET: Final = 12
TAG_CATEGORIES: Final = ("topic", "project", "format", "status", "source", "custom")
TAG_CREATORS: Final = ("user", "librarian", "agent", "system")
FIELD_SOURCES: Final = ("user", "librarian", "agent", "derived")

_SCHEMA: Final = """
CREATE TABLE IF NOT EXISTS assets(
    asset_id TEXT PRIMARY KEY, key TEXT UNIQUE NOT NULL,
    name TEXT, description TEXT, name_source TEXT, description_source TEXT,
    favorite INTEGER NOT NULL DEFAULT 0, locked INTEGER NOT NULL DEFAULT 0,
    archived INTEGER NOT NULL DEFAULT 0,
    organized_at REAL, organized_by TEXT, confidence REAL,
    created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS tags(
    id TEXT PRIMARY KEY, name TEXT UNIQUE COLLATE NOCASE NOT NULL,
    category TEXT NOT NULL DEFAULT 'custom', created_by TEXT NOT NULL,
    created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS asset_tags(
    asset_id TEXT NOT NULL, tag_id TEXT NOT NULL,
    source TEXT NOT NULL, confidence REAL, created_at REAL NOT NULL,
    PRIMARY KEY(asset_id, tag_id));
CREATE TABLE IF NOT EXISTS chats(
    asset_id TEXT PRIMARY KEY, session_id TEXT NOT NULL,
    created_at REAL NOT NULL, last_used_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS chat_history(
    asset_id TEXT NOT NULL, session_id TEXT NOT NULL,
    created_at REAL NOT NULL, last_used_at REAL NOT NULL,
    PRIMARY KEY(asset_id, session_id));
CREATE TABLE IF NOT EXISTS conventions(
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, body TEXT NOT NULL,
    created_by TEXT, updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS edits(
    id INTEGER PRIMARY KEY AUTOINCREMENT, asset_id TEXT NOT NULL,
    actor TEXT NOT NULL, fields TEXT NOT NULL, before TEXT, after TEXT,
    at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS state(key TEXT PRIMARY KEY, value TEXT NOT NULL);
-- Partial and covering indexes on authoritative metadata tables so
-- ``MetadataStore.stats()``, tag joins, and per-asset edit lookups never full-scan.
CREATE INDEX IF NOT EXISTS idx_assets_organized_at
    ON assets(organized_at) WHERE organized_at IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_assets_favorite
    ON assets(favorite) WHERE favorite = 1;
CREATE INDEX IF NOT EXISTS idx_asset_tags_tag
    ON asset_tags(tag_id, asset_id);
CREATE INDEX IF NOT EXISTS idx_edits_asset_id
    ON edits(asset_id, id DESC);
"""


#: The AUTHORITATIVE tables, in an order where nothing references a table that
#: has not been created yet. The derived index's whole-database rebuild copies
#: exactly these; anything not listed here is derived and may be discarded.
AUTHORITATIVE_TABLES: Final = (
    "assets",
    "tags",
    "asset_tags",
    "chats",
    "chat_history",
    "conventions",
    "edits",
    "state",
)


def schema_sql() -> str:
    """The authoritative schema script, for the index's whole-database rebuild.

    Kept as a function rather than a bare import so the rebuild path reads as
    "create the metadata schema", not as reaching into a private constant.
    """
    return _SCHEMA


#: Primary tags live in ``state`` because §3.1 freezes the table set and
#: ``asset_tags`` has no primary column. One key per asset is the assignment;
#: deleting/merging the tag clears it. This is the same "small durable fact in
#: an existing row" pattern as the schema version, without a second table.
_PRIMARY_PREFIX: Final = "primary_tag:"


class MetadataError(Exception):
    """Base for metadata refusals a route can turn into a status code."""


class MetadataUnavailable(MetadataError):
    """The store cannot be read or written (corrupt, future schema, I/O)."""


class TagRefused(MetadataError):
    """A tag operation violates a frozen rule (limit, duplicate, unknown id)."""

    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(message or code)
        self.code = code


def reset_schema_readiness() -> None:
    """Forget which paths this process has verified.

    Only a test needs this: production never un-learns a schema inside a live
    process. A test that simulates "the next process meets a future-version
    store" is exactly that boundary, so it has to say so explicitly.
    """
    MetadataStore._ready_paths.clear()


def _now() -> float:
    return time.time()


def _bool(value: Any) -> bool:
    return bool(value)


#: Effective-field precedence, strongest last. A write may only replace a
#: field whose current source ranks no higher; ``derived`` is refreshable by
#: anyone, and a user value is never overwritten by an agent or the Librarian.
_SOURCE_RANK: Final = {"derived": 0, "agent": 1, "librarian": 2, "user": 3}

#: The fields a re-attribution may move between provenances. Named here so the
#: UPDATE that flips them can never be handed a column name from outside.
_ATTRIBUTABLE_FIELDS: Final = ("name", "description")


@dataclass(frozen=True)
class Attribution:
    """One row a re-attribution hands to the Librarian, with her own evidence.

    ``fields`` names the ``*_source`` columns that flip. ``organized_at`` is WHEN
    SHE did it, taken from the audit log rather than from the clock of the pass
    that re-reads it. ``asset_tags.source`` is deliberately NOT here: it is
    display provenance, and inferring it from the journal cannot be done without
    claiming an ordinary agent's tags (see ``librarian/backfill.py``).
    """

    asset_id: str
    fields: tuple[str, ...]
    organized_at: float


#: One idle connection per library database file, held for the process life.
#: Shared by ``MetadataStore`` and ``LibraryStore`` (both open the same
#: ``library.sqlite3`` file) so closing a short-lived read/write connection does
#: not trigger a WAL checkpoint + ``-shm`` rebuild on every call.
_KEEPERS: dict[str, tuple[int, sqlite3.Connection]] = {}
_KEEPERS_LOCK: Final = threading.Lock()
_KEEPER_LIMIT: Final = 4


def _close_quietly(connection: sqlite3.Connection) -> None:
    try:
        connection.close()
    except sqlite3.Error:
        pass


def _keep_open(path: Path) -> None:
    """Make sure one idle connection holds ``path`` open (see ``_KEEPERS``)."""
    if os.name == "nt":
        return
    key = str(path)
    try:
        inode = path.stat().st_ino
    except OSError:
        return
    with _KEEPERS_LOCK:
        held = _KEEPERS.get(key)
        if held is not None and held[0] == inode:
            return
        if held is not None:
            _close_quietly(_KEEPERS.pop(key)[1])
        while len(_KEEPERS) >= _KEEPER_LIMIT:
            _close_quietly(_KEEPERS.pop(next(iter(_KEEPERS)))[1])
        try:
            keeper = sqlite3.connect(path, timeout=5.0, check_same_thread=False)
            # One completed statement attaches it to the wal-index without
            # leaving a read transaction open that would pin WAL checkpoints.
            keeper.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchall()
            # Held only once WAL mode is active; rollback-journal opens retry later.
            mode = keeper.execute("PRAGMA journal_mode").fetchone()
            if not mode or str(mode[0]).lower() != "wal":
                _close_quietly(keeper)
                return
        except sqlite3.Error:
            return
        _KEEPERS[key] = (inode, keeper)


def release_keepers(path: Path | None = None) -> None:
    """Close the held connection for ``path`` (every one when ``None``)."""
    with _KEEPERS_LOCK:
        keys = list(_KEEPERS) if path is None else [str(path)]
        for key in keys:
            held = _KEEPERS.pop(key, None)
            if held is not None:
                _close_quietly(held[1])


def _journal_mode(connection: sqlite3.Connection) -> str:
    """The journal mode of the file ``connection`` has open, lower-cased."""
    row = connection.execute("PRAGMA journal_mode").fetchone()
    return str(row[0]).lower() if row else ""


def drop_foreign_siblings(connection: sqlite3.Connection, path: Path) -> None:
    """Unlink a ``-wal``/``-shm`` left at ``path`` by a file it used to name.

    Called by both bootstraps (``MetadataStore`` here, ``LibraryStore`` in
    ``store.py``) immediately before their ``PRAGMA journal_mode=WAL``, on the
    handle that is about to run it.

    WHY. Both stores heal a database that was removed under a live process, and
    removing ``library.sqlite3`` leaves its ``-shm`` (and ``-wal``) behind for as
    long as any handle on the OLD file is open (the idle keeper above, or a
    worker thread mid-transaction) and, as observed in review, after the last
    such handle has closed as well. SQLite finds both siblings by NAME, so the
    switch to WAL on the recreated file opened the old file's ``-shm`` as its own
    wal-index while those handles still had it mapped. The lock that keeps a
    wal-index consistent is tracked per inode inside one process, so it excluded
    neither database from the other: one commit through the old handle rewrote
    the frame map the new file reads its own WAL with. Full-suite run
    48509505357 met that as ``database disk image is malformed`` out of the
    derived bootstrap, and the authoritative tables live in the same file.

    WHY UNDER THE EXCLUSIVE LOCK, AND ONLY WHEN NOT WAL. A database uses these
    two files only once its header says WAL, and the header cannot change while
    this handle holds the file's exclusive lock. "Not WAL, asked under that
    lock" therefore proves that NO connection to this file, in this process or
    another, has either sibling open, so what sits at those names belongs to a
    file that is gone. A database already in WAL mode returns before the lock is
    even taken: its ``-wal`` may hold committed frames that exist nowhere else,
    and nothing here may ever unlink it. ``ROLLBACK``, not ``COMMIT``: the lock
    is the whole point and there is nothing to write.

    WHAT HAPPENS TO THE HANDLES ON THE OLD FILE. They keep their descriptors and
    their mapping of the now-unlinked siblings, so they stay consistent among
    themselves and can no longer touch the new database. Every store call opens
    its own connection, so a worker's NEXT call lands on the new file, and the
    keeper is re-attached there by ``_keep_open``'s inode check on the next
    connect. What an in-flight transaction commits through an old handle goes
    to a file nothing can open again: it succeeds, is not retried and is NOT
    REPORTED. For derived rows the next reconcile rebuilds them; for an
    authored write (a name, a tag) that is a silent loss, the same loss as
    every other row of the file that was deleted, and an open item rather than
    something this guard fixes.

    NOT COVERED, by construction, and each a few statements wide:

    * a handle opened on the old file that has not yet run a statement finds its
      siblings by name on first use, so it can still attach to the new file's;
    * ONE removal between this handle's open and the unlink is enough to aim the
      unlink at another file: this handle has just created the file (not WAL)
      and not bootstrapped it yet, the path is replaced, another connection
      takes the replacement to WAL, and the unlink below then removes the
      replacement's LIVE siblings. The lock does not help, because it is held on
      the file this handle opened and the unlink goes by path. Before this guard
      the same interleave was the adoption defect itself, so the window is not
      new.

    Closing either needs the file's identity, which ``sqlite3`` does not expose.
    """
    if _journal_mode(connection) == "wal":
        return
    connection.execute("BEGIN EXCLUSIVE")
    try:
        # Asked again under the lock: the first answer is this handle's view from
        # before it, and another connection may have completed its own switch in
        # between (the siblings are then live and belong to this file).
        if _journal_mode(connection) != "wal":
            for suffix in ("-wal", "-shm"):
                try:
                    # ``missing_ok``: the usual case is that there is nothing to
                    # remove, and SQLite itself deletes a stale ``-wal`` beside an
                    # empty database, possibly between any check and this call.
                    Path(f"{path}{suffix}").unlink(missing_ok=True)
                except OSError:
                    # Not worse than before this guard existed: the bootstrap
                    # proceeds, and the reason it may now misbehave is on record.
                    logger.warning(
                        "library: could not remove the stale %s beside %s",
                        suffix,
                        path,
                        exc_info=True,
                    )
    finally:
        connection.rollback()


#: ``state`` key marking one-time compaction of pure derived stubs complete.
COMPACT_STUBS_KEY: Final = "compacted_derived_stubs_v1"


class MetadataStore:
    """The authoritative metadata store. Construct per config root, cheap.

    Thread-safe by construction: each method opens its own connection, and a
    process-local lock serialises the schema bootstrap (two first requests in
    one process must not both run ``CREATE TABLE`` against an empty file).
    """

    _bootstrap_lock = threading.Lock()
    #: Paths whose schema this PROCESS has already verified. Class-level, not
    #: per instance: ``list_assets`` constructs a store per request, and a
    #: per-instance flag meant ``CREATE TABLE IF NOT EXISTS`` plus a commit ran
    #: on every list — DDL on the read path, contending with the indexer's
    #: writer. The schema cannot change under a running process, so one
    #: verification per resolved path is sound.
    _ready_paths: set[str] = set()

    def __init__(self, config_dir: str | Path) -> None:
        self.config_dir = Path(config_dir)
        self.path = self.config_dir / DB_DIRNAME / DB_FILENAME
        self._key = str(self.path.resolve())

    # -- connection / schema -------------------------------------------------

    def _schema_present(self, connection: sqlite3.Connection) -> bool:
        """Is the authoritative schema present in the file THIS handle opened?

        WHY THE CONNECTION AND NOT THE PATH. ``_ready_paths`` is keyed by PATH,
        but schema readiness belongs to the FILE, and a path outlives its file: a
        config root cleared under a live process, a stale-tmp reaper, a cache
        reset, a crash recovery that swings a rebuilt database in. The next
        ``sqlite3.connect`` CREATES an empty database there, and a verdict keyed
        by path then skips every CREATE — so ``ensure_schema()`` answered ``True``
        without running DDL and the first read raised a bare
        ``sqlite3.OperationalError: no such table: tags`` (review round 1, R1-2).
        A stat of the path cannot fix that and introduces its own window; the
        open handle is the only thing that names the file about to be read.

        The version row is part of the question: a newer local-operator's schema
        answered ``False`` from ``_ensure_schema`` (serve empty, never guess at
        columns), and the probe must not report that file as ready.
        """
        if self._key not in self._ready_paths:
            return False
        try:
            table = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (SCHEMA_SENTINEL,),
            ).fetchone()
            if table is None:
                return False
            row = connection.execute(
                "SELECT value FROM state WHERE key = 'schema_version'"
            ).fetchone()
        except sqlite3.DatabaseError as error:
            # A file that is not a database at all is the typed refusal, not a
            # bare sqlite error reaching a route.
            raise MetadataUnavailable(str(error)) from error
        try:
            return row is not None and int(row["value"]) == SCHEMA_VERSION
        except (TypeError, ValueError):
            return False

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """A connection ready for one call. ``MetadataUnavailable`` on any failure."""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(self.path, timeout=5.0)
        except (OSError, sqlite3.Error) as error:
            raise MetadataUnavailable(str(error)) from error
        try:
            connection.row_factory = sqlite3.Row
            try:
                # journal_mode is persisted in the file, so it is set once at
                # bootstrap (``_ensure_schema``), never per connection: asking
                # for it here takes a write lock and answers "database is
                # locked" while another connection is writing.
                connection.execute("PRAGMA busy_timeout=5000")
                connection.execute("PRAGMA synchronous=NORMAL")
                connection.execute("PRAGMA foreign_keys=OFF")
                # Same file as the derived index, same reason: temp structures
                # in RAM, not ``etilqs_*`` disk files (see ``LibraryStore``).
                connection.execute("PRAGMA temp_store=MEMORY")
            except sqlite3.DatabaseError as error:
                # A corrupt file may fail here (``file is not a database``).
                raise MetadataUnavailable(str(error)) from error
            # Attach the keeper ONLY once this process has verified the schema:
            # attaching while initial bootstrap DDL is still running traps page 1
            # in ``-wal`` instead of letting the bootstrap close checkpoint it,
            # which causes a later out-of-band file swap to replay the old WAL.
            if self._key in self._ready_paths:
                _keep_open(self.path)
            if not self._schema_present(connection):
                # Migrate on the handle we are about to serve from: the stored
                # verdict was about a file, and this is the file that will be
                # read. A ``False`` from ``_ensure_schema`` means "newer schema,
                # serve empty" and is left to the caller as before — it is not
                # this layer's job to turn a downgrade into an exception.
                self._ready_paths.discard(self._key)
                self._ensure_schema(connection)
            yield connection
        finally:
            try:
                connection.close()
            except sqlite3.Error:
                pass

    def ensure_schema(self) -> bool:
        """Create or verify the authoritative schema; ``False`` when unavailable.

        Public because the derived index (``library/store.py``) attaches
        triggers to ``assets``/``asset_tags``/``tags`` and must not be the
        component that first creates them: the authored tables belong here.
        """
        with self._connect() as connection:
            return self._ensure_schema(connection)

    def _ensure_schema(self, connection: sqlite3.Connection) -> bool:
        """Create/verify the schema. ``False`` means "serve an empty catalog"."""
        if self._key in self._ready_paths:
            return True
        with self._bootstrap_lock:
            if self._key in self._ready_paths:
                return True
            try:
                # Bootstrap only, outside any transaction: WAL is a database
                # property, and a dead connection belongs in the typed refusal.
                # First, though, a recreated file must not inherit the siblings
                # of the one it replaced (see ``drop_foreign_siblings``).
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
                connection.executescript(_SCHEMA)
                connection.execute(
                    "INSERT OR IGNORE INTO state(key, value) VALUES('metadata_revision', '0')"
                )
                row = connection.execute(
                    "SELECT value FROM state WHERE key = 'schema_version'"
                ).fetchone()
                if row is None:
                    connection.execute(
                        "INSERT INTO state(key, value) VALUES('schema_version', ?)",
                        (str(SCHEMA_VERSION),),
                    )
                    connection.commit()
                    self._ready_paths.add(self._key)
                    return True
                try:
                    version = int(row["value"])
                except (TypeError, ValueError):
                    raise MetadataUnavailable("corrupt schema version")
                if version > SCHEMA_VERSION:
                    # A newer local-operator wrote this store. Guessing at its
                    # columns is how a downgrade corrupts data; answer empty.
                    return False
                # The revision bootstrap above opens an implicit transaction
                # even when it inserts nothing; leaving it open makes the next
                # BEGIN IMMEDIATE fail as "transaction within a transaction".
                connection.commit()
                self._ready_paths.add(self._key)
                return True
            except MetadataUnavailable:
                return False
            except sqlite3.Error as error:
                logger.warning("library metadata is unavailable", exc_info=True)
                logger.debug("library metadata schema failure: %s", error)
                return False

    @contextmanager
    def _read(self) -> Iterator[sqlite3.Connection | None]:
        try:
            with self._connect() as connection:
                if not self._ensure_schema(connection):
                    yield None
                    return
                yield connection
        except MetadataUnavailable:
            yield None

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        try:
            with self._connect() as connection:
                if not self._ensure_schema(connection):
                    raise MetadataUnavailable("future schema version")
                connection.execute("BEGIN IMMEDIATE")
                yield connection
                connection.commit()
        except MetadataUnavailable:
            raise
        except sqlite3.Error as error:
            raise MetadataUnavailable(str(error)) from error

    # -- metadata revision ---------------------------------------------------

    @staticmethod
    def _bump_revision(connection: sqlite3.Connection) -> None:
        """Advance the revision that a list cursor binds to.

        A cursor is ordered by EFFECTIVE name/description, so a metadata write
        can move a row across a page boundary without any journal changing. The
        catalog revision alone cannot see that; this counter rides the same
        revision value the list returns, and a cursor minted before the write
        therefore restarts with ``cursor_reset`` instead of duplicating or
        skipping a row.
        """
        connection.execute(
            "UPDATE state SET value = CAST(value AS INTEGER) + 1 " "WHERE key = 'metadata_revision'"
        )

    def metadata_revision(self) -> int:
        with self._read() as connection:
            if connection is None:
                return 0
            row = connection.execute(
                "SELECT value FROM state WHERE key = 'metadata_revision'"
            ).fetchone()
            try:
                return int(row["value"]) if row is not None else 0
            except (TypeError, ValueError):
                return 0

    def state_value(self, key: str) -> str | None:
        """One small durable fact from ``state``, or ``None`` when unset.

        The read half of the pattern ``primary_tag:`` and the schema version
        already use: a fact too small for its own column rides this table
        instead of landing in a file beside the store. An unavailable store
        answers ``None``, like every other read here.
        """
        with self._read() as connection:
            if connection is None:
                return None
            row = connection.execute("SELECT value FROM state WHERE key = ?", (key,)).fetchone()
            return row["value"] if row is not None else None

    # -- assets --------------------------------------------------------------

    def ensure_asset(
        self,
        asset_id: str,
        key: str,
        *,
        derived_name: str | None = None,
        derived_description: str | None = None,
        at: float | None = None,
    ) -> dict[str, Any] | None:
        """Create the row for an asset the index knows about.

        A derived field is written ONLY while it is still derived (or absent):
        the user's or Librarian's value always wins, which is the design's
        effective-name rule applied at the source instead of at every read.
        """
        stamp = _now() if at is None else at
        for attempt in range(3):
            try:
                self._ensure_row(asset_id, key, derived_name, derived_description, stamp)
                break
            except MetadataUnavailable as error:
                # A concurrent writer can hold the lock past ``busy_timeout``
                # under load. That is transient; a corrupt or future store is
                # not, so only a busy/locked message is retried.
                message = str(error).lower()
                if attempt == 2 or ("locked" not in message and "busy" not in message):
                    return None
                time.sleep(0.05 * (attempt + 1))
        return self.asset(asset_id)

    def _ensure_row(
        self,
        asset_id: str,
        key: str,
        derived_name: str | None,
        derived_description: str | None,
        stamp: float,
    ) -> None:
        try:
            with self._write() as connection:
                row = connection.execute(
                    "SELECT * FROM assets WHERE asset_id = ?", (asset_id,)
                ).fetchone()
                if row is None:
                    connection.execute(
                        "INSERT INTO assets(asset_id, key, name, description, "
                        "name_source, description_source, created_at, updated_at) "
                        "VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            asset_id,
                            key,
                            derived_name,
                            derived_description,
                            "derived" if derived_name else None,
                            "derived" if derived_description else None,
                            stamp,
                            stamp,
                        ),
                    )
                    if derived_name is not None or derived_description is not None:
                        self._bump_revision(connection)
                else:
                    if (
                        derived_name is not None
                        and row["name_source"] in (None, "derived")
                        and row["name"] != derived_name
                    ):
                        connection.execute(
                            "UPDATE assets SET name = ?, name_source = 'derived', updated_at = ? "
                            "WHERE asset_id = ?",
                            (derived_name, stamp, asset_id),
                        )
                        self._bump_revision(connection)
                    if (
                        derived_description is not None
                        and row["description_source"] in (None, "derived")
                        and row["description"] != derived_description
                    ):
                        connection.execute(
                            "UPDATE assets SET description = ?, description_source = 'derived', "
                            "updated_at = ? WHERE asset_id = ?",
                            (derived_description, stamp, asset_id),
                        )
                        self._bump_revision(connection)
        except MetadataUnavailable:
            raise

    def ensure_assets(
        self,
        items: Iterable[tuple[str, str, str | None]],
        *,
        at: float | None = None,
    ) -> None:
        """Upsert many index-derived rows in ONE transaction.

        A list request knows every asset in the page and would otherwise open a
        connection per row; that is the difference between a page costing one
        transaction and costing 200. Derived fields refresh only while their
        source is still ``derived`` — the effective-name rule, applied once at
        write time instead of re-checked by every reader.
        """
        rows = [(asset_id, key, name) for asset_id, key, name in items]
        if not rows:
            return
        stamp = _now() if at is None else at
        try:
            with self._write() as connection:
                for asset_id, key, name in rows:
                    existing = connection.execute(
                        "SELECT name, name_source, description_source FROM assets "
                        "WHERE asset_id = ?",
                        (asset_id,),
                    ).fetchone()
                    if existing is None:
                        connection.execute(
                            "INSERT INTO assets(asset_id, key, name, name_source, "
                            "created_at, updated_at) VALUES(?, ?, ?, ?, ?, ?)",
                            (asset_id, key, name, "derived" if name else None, stamp, stamp),
                        )
                        if name is not None:
                            self._bump_revision(connection)
                    elif (
                        name is not None
                        and existing["name_source"] in (None, "derived")
                        and existing["name"] != name
                    ):
                        connection.execute(
                            "UPDATE assets SET name = ?, name_source = 'derived', updated_at = ? "
                            "WHERE asset_id = ?",
                            (name, stamp, asset_id),
                        )
                        self._bump_revision(connection)
        except MetadataUnavailable:
            # The index is the only caller; an unavailable store leaves the rows
            # derived at projection time. Never fail a list because of it.
            return

    def asset(self, asset_id: str) -> dict[str, Any] | None:
        with self._read() as connection:
            if connection is None:
                return None
            row = connection.execute(
                "SELECT * FROM assets WHERE asset_id = ?", (asset_id,)
            ).fetchone()
            return self._asset_row(row)

    def assets(self, asset_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        ids = list(dict.fromkeys(asset_ids))
        if not ids:
            return {}
        found: dict[str, dict[str, Any]] = {}
        with self._read() as connection:
            if connection is None:
                return {}
            # SQLite's default parameter cap is 999; chunking keeps a large
            # page (limit 200) and a stats call well inside it.
            for start in range(0, len(ids), 500):
                chunk = ids[start : start + 500]
                placeholders = ",".join("?" for _ in chunk)
                for row in connection.execute(
                    f"SELECT * FROM assets WHERE asset_id IN ({placeholders})", chunk
                ):
                    value = self._asset_row(row)
                    if value is not None:
                        found[row["asset_id"]] = value
        return found

    def unorganized_agent_assets(self) -> list[dict[str, Any]]:
        """Rows an agent's own name or description stands on, unorganized.

        The candidate set for the Librarian's one-shot re-attribution (see
        :mod:`local_operator.librarian.backfill`): every other row is already
        organized, user-authored, locked, or merely derived, and none of those
        can be her edit.
        """
        with self._read() as connection:
            if connection is None:
                return []
            rows = connection.execute(
                "SELECT * FROM assets WHERE organized_at IS NULL AND locked = 0 "
                "AND (name_source = 'agent' OR description_source = 'agent') "
                "ORDER BY asset_id"
            )
            return [row for row in (self._asset_row(item) for item in rows) if row is not None]

    @staticmethod
    def _asset_row(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        return {
            "asset_id": row["asset_id"],
            "key": row["key"],
            "name": row["name"],
            "description": row["description"],
            "name_source": row["name_source"],
            "description_source": row["description_source"],
            "favorite": _bool(row["favorite"]),
            "locked": _bool(row["locked"]),
            "archived": _bool(row["archived"]),
            "organized_at": row["organized_at"],
            "organized_by": row["organized_by"],
            "confidence": row["confidence"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _materialize_from_index(
        connection: sqlite3.Connection, asset_id: str, stamp: float
    ) -> bool:
        """Lazily materialize an authoritative ``assets`` row from ``idx_assets``.

        Because scanning and read paths no longer insert derived stubs into
        ``assets``, direct ``MetadataStore`` writers (``update_fields``,
        ``set_asset_tags``, ``set_chat``) may meet an indexed asset that has no
        metadata row yet. Creating the row here inside the write transaction
        preserves backwards compatibility without reintroducing scan-time bloat
        and still rejects unknown/unindexed asset IDs.
        """
        try:
            indexed = connection.execute(
                "SELECT key, derived_name FROM idx_assets WHERE asset_id = ?",
                (asset_id,),
            ).fetchone()
        except sqlite3.OperationalError:
            return False
        if indexed is None:
            return False
        connection.execute(
            "INSERT OR IGNORE INTO assets("
            "asset_id, key, name, name_source, created_at, updated_at) "
            "VALUES(?, ?, ?, 'derived', ?, ?)",
            (asset_id, indexed["key"], indexed["derived_name"] or None, stamp, stamp),
        )
        return True

    def update_fields(
        self,
        asset_id: str,
        fields: Mapping[str, Any],
        *,
        actor: str,
        source: str | None = None,
        at: float | None = None,
    ) -> dict[str, Any] | None:
        """Write user/librarian fields, recording provenance and an edit row.

        ``source`` defaults to the actor (``user`` edits set ``user``; the
        Librarian sets ``librarian``). ``locked`` is honoured HERE for every
        non-``user`` writer: the desktop route passes ``actor='user'`` for its
        own user-initiated ops, and the ``library`` tool derives the actor from
        the caller's session (``library_tool._is_librarian``), so a locked asset
        accepts only ``archived``/``locked`` changes from a writer that is not
        the user.
        """
        if actor not in TAG_CREATORS:
            raise TagRefused("unknown_actor", actor)
        provenance = source if source in FIELD_SOURCES else actor
        stamp = _now() if at is None else at
        allowed = {
            "name",
            "description",
            "favorite",
            "locked",
            "archived",
            "organized_at",
            "organized_by",
            "confidence",
        }
        unknown = set(fields) - allowed
        if unknown:
            raise TagRefused("unknown_field", ",".join(sorted(unknown)))
        try:
            with self._write() as connection:
                before = connection.execute(
                    "SELECT * FROM assets WHERE asset_id = ?", (asset_id,)
                ).fetchone()
                if before is None:
                    created_at = _now() if at is None else at
                    if not self._materialize_from_index(connection, asset_id, created_at):
                        return None
                    before = connection.execute(
                        "SELECT * FROM assets WHERE asset_id = ?", (asset_id,)
                    ).fetchone()
                    if before is None:
                        return None
                # ``locked`` protects a row from every non-user writer, not
                # only the Librarian: an ordinary agent is the other unattended
                # caller, and the design's rule is about the asset, not the role.
                if (
                    actor != "user"
                    and before["locked"]
                    and not set(fields) <= {"locked", "archived"}
                ):
                    raise TagRefused("asset_locked")
                assignments: list[str] = []
                values: list[Any] = []
                write_rank = _SOURCE_RANK.get(provenance, 0)
                for field, value in fields.items():
                    if field == "name":
                        if not isinstance(value, str) or not value.strip():
                            raise TagRefused("name_required")
                        current_rank = _SOURCE_RANK.get(before["name_source"] or "derived", 0)
                        if before["name"] is not None and write_rank < current_rank:
                            continue
                        assignments.append("name = ?")
                        values.append(value.strip()[:300])
                        assignments.append("name_source = ?")
                        values.append(provenance)
                    elif field == "description":
                        if value is not None and not isinstance(value, str):
                            raise TagRefused("description_invalid")
                        current_rank = _SOURCE_RANK.get(
                            before["description_source"] or "derived", 0
                        )
                        if before["description"] is not None and write_rank < current_rank:
                            continue
                        assignments.append("description = ?")
                        values.append((value or "").strip()[:4000] or None)
                        assignments.append("description_source = ?")
                        values.append(provenance)
                    elif field in ("favorite", "locked", "archived"):
                        assignments.append(f"{field} = ?")
                        values.append(1 if value else 0)
                    elif field == "organized_at":
                        assignments.append("organized_at = ?")
                        values.append(value)
                    elif field == "organized_by":
                        assignments.append("organized_by = ?")
                        values.append(value)
                    elif field == "confidence":
                        assignments.append("confidence = ?")
                        values.append(value)
                if not assignments:
                    return self._asset_row(before)
                self._bump_revision(connection)
                assignments.append("updated_at = ?")
                values.append(stamp)
                values.append(asset_id)
                connection.execute(
                    f"UPDATE assets SET {', '.join(assignments)} WHERE asset_id = ?", values
                )
                after = connection.execute(
                    "SELECT * FROM assets WHERE asset_id = ?", (asset_id,)
                ).fetchone()
                connection.execute(
                    "INSERT INTO edits(asset_id, actor, fields, before, after, at) "
                    "VALUES(?, ?, ?, ?, ?, ?)",
                    (
                        asset_id,
                        actor,
                        json.dumps(sorted(fields), separators=(",", ":")),
                        json.dumps(self._asset_row(before), sort_keys=True),
                        json.dumps(self._asset_row(after), sort_keys=True),
                        stamp,
                    ),
                )
                return self._asset_row(after)
        except TagRefused:
            raise
        except MetadataUnavailable:
            raise
        except sqlite3.Error as error:
            raise MetadataUnavailable(str(error)) from error

    # -- tags ---------------------------------------------------------------

    def tag_by_id(self, tag_id: str) -> dict[str, Any] | None:
        with self._read() as connection:
            if connection is None:
                return None
            row = connection.execute("SELECT * FROM tags WHERE id = ?", (tag_id,)).fetchone()
            return self._tag_row(row)

    @staticmethod
    def _tag_row(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        body = {
            "id": row["id"],
            "name": row["name"],
            "category": row["category"],
            "created_by": row["created_by"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
        if "count" in row.keys():
            body["count"] = int(row["count"])
        return body

    def list_tags(self) -> list[dict[str, Any]]:
        with self._read() as connection:
            if connection is None:
                return []
            rows = connection.execute(
                "SELECT t.*, COUNT(a.asset_id) AS count FROM tags t "
                "LEFT JOIN asset_tags a ON a.tag_id = t.id "
                "GROUP BY t.id ORDER BY LOWER(t.name)"
            )
            return [{**(self._tag_row(row) or {}), "count": int(row["count"])} for row in rows]

    def create_tag(
        self, name: str, category: str = "custom", *, actor: str = "user"
    ) -> dict[str, Any]:
        tag_name = _normalise_tag_name(name)
        if category not in TAG_CATEGORIES:
            raise TagRefused("bad_category", category)
        if actor not in TAG_CREATORS:
            raise TagRefused("unknown_actor", actor)
        stamp = _now()
        tag_id = _tag_id(tag_name)
        try:
            with self._write() as connection:
                existing = connection.execute(
                    "SELECT * FROM tags WHERE name = ? COLLATE NOCASE", (tag_name,)
                ).fetchone()
                if existing is not None:
                    return self._tag_row(existing) or {}
                self._bump_revision(connection)
                connection.execute(
                    "INSERT INTO tags(id, name, category, created_by, created_at, updated_at) "
                    "VALUES(?, ?, ?, ?, ?, ?)",
                    (tag_id, tag_name, category, actor, stamp, stamp),
                )
                row = connection.execute("SELECT * FROM tags WHERE id = ?", (tag_id,)).fetchone()
                return self._tag_row(row) or {}
        except sqlite3.IntegrityError as error:
            # Two concurrent creates: the loser reads the winner's row.
            existing = self.tag_by_id(tag_id)
            if existing is not None:
                return existing
            raise TagRefused("tag_exists", tag_name) from error

    def rename_tag(self, tag_id: str, name: str) -> dict[str, Any]:
        tag_name = _normalise_tag_name(name)
        try:
            with self._write() as connection:
                row = connection.execute("SELECT * FROM tags WHERE id = ?", (tag_id,)).fetchone()
                if row is None:
                    raise TagRefused("tag_not_found", tag_id)
                other = connection.execute(
                    "SELECT id FROM tags WHERE name = ? COLLATE NOCASE AND id != ?",
                    (tag_name, tag_id),
                ).fetchone()
                if other is not None:
                    raise TagRefused("tag_exists", tag_name)
                self._bump_revision(connection)
                connection.execute(
                    "UPDATE tags SET name = ?, updated_at = ? WHERE id = ?",
                    (tag_name, _now(), tag_id),
                )
                updated = connection.execute(
                    "SELECT * FROM tags WHERE id = ?", (tag_id,)
                ).fetchone()
                return self._tag_row(updated) or {}
        except MetadataError:
            raise
        except sqlite3.Error as error:
            raise MetadataUnavailable(str(error)) from error

    def delete_tag(self, tag_id: str) -> bool:
        try:
            with self._write() as connection:
                row = connection.execute("SELECT id FROM tags WHERE id = ?", (tag_id,)).fetchone()
                if row is None:
                    return False
                self._bump_revision(connection)
                connection.execute("DELETE FROM asset_tags WHERE tag_id = ?", (tag_id,))
                connection.execute("DELETE FROM tags WHERE id = ?", (tag_id,))
                for state_row in connection.execute(
                    "SELECT key, value FROM state WHERE key LIKE ?", (f"{_PRIMARY_PREFIX}%",)
                ):
                    if state_row["value"] == tag_id:
                        connection.execute("DELETE FROM state WHERE key = ?", (state_row["key"],))
                return True
        except sqlite3.Error as error:
            raise MetadataUnavailable(str(error)) from error

    def merge_tags(self, tag_id: str, into: str) -> dict[str, Any]:
        """Move every assignment from ``tag_id`` to ``into`` and delete the source.

        Assignments already present on the target keep their original source
        (``INSERT OR IGNORE``), and a primary pointing at the source follows.
        """
        if tag_id == into:
            raise TagRefused("tag_merge_self")
        try:
            with self._write() as connection:
                source = connection.execute("SELECT * FROM tags WHERE id = ?", (tag_id,)).fetchone()
                target = connection.execute("SELECT * FROM tags WHERE id = ?", (into,)).fetchone()
                if source is None or target is None:
                    raise TagRefused("tag_not_found")
                self._bump_revision(connection)
                connection.execute(
                    "INSERT OR IGNORE INTO asset_tags(asset_id, tag_id, source, confidence, "
                    "created_at) SELECT asset_id, ?, source, confidence, created_at "
                    "FROM asset_tags WHERE tag_id = ?",
                    (into, tag_id),
                )
                self._bump_revision(connection)
                connection.execute("DELETE FROM asset_tags WHERE tag_id = ?", (tag_id,))
                connection.execute("DELETE FROM tags WHERE id = ?", (tag_id,))
                for state_row in connection.execute(
                    "SELECT key, value FROM state WHERE key LIKE ?", (f"{_PRIMARY_PREFIX}%",)
                ):
                    if state_row["value"] == tag_id:
                        connection.execute(
                            "UPDATE state SET value = ? WHERE key = ?", (into, state_row["key"])
                        )
                updated = connection.execute("SELECT * FROM tags WHERE id = ?", (into,)).fetchone()
                return self._tag_row(updated) or {}
        except MetadataError:
            raise
        except sqlite3.Error as error:
            raise MetadataUnavailable(str(error)) from error

    def asset_tags(self, asset_id: str) -> list[dict[str, Any]]:
        with self._read() as connection:
            if connection is None:
                return []
            rows = connection.execute(
                "SELECT t.*, a.source, a.confidence FROM asset_tags a "
                "JOIN tags t ON t.id = a.tag_id WHERE a.asset_id = ? ORDER BY LOWER(t.name)",
                (asset_id,),
            )
            return [
                {
                    **(self._tag_row(row) or {}),
                    "source": row["source"],
                    "confidence": row["confidence"],
                }
                for row in rows
            ]

    def tags_for_assets(self, asset_ids: Iterable[str]) -> dict[str, list[dict[str, Any]]]:
        ids = list(dict.fromkeys(asset_ids))
        if not ids:
            return {}
        result: dict[str, list[dict[str, Any]]] = {asset_id: [] for asset_id in ids}
        with self._read() as connection:
            if connection is None:
                return result
            for start in range(0, len(ids), 500):
                chunk = ids[start : start + 500]
                placeholders = ",".join("?" for _ in chunk)
                rows = connection.execute(
                    f"SELECT a.asset_id, t.* FROM asset_tags a JOIN tags t ON t.id = a.tag_id "
                    f"WHERE a.asset_id IN ({placeholders}) ORDER BY LOWER(t.name)",
                    chunk,
                )
                for row in rows:
                    result.setdefault(row["asset_id"], []).append(self._tag_row(row) or {})
        return result

    def primary_tags(self, asset_ids: Iterable[str]) -> dict[str, str]:
        ids = list(dict.fromkeys(asset_ids))
        if not ids:
            return {}
        found: dict[str, str] = {}
        with self._read() as connection:
            if connection is None:
                return {}
            for start in range(0, len(ids), 500):
                chunk = ids[start : start + 500]
                keys = [f"{_PRIMARY_PREFIX}{asset_id}" for asset_id in chunk]
                key_placeholders = ",".join("?" for _ in keys)
                for row in connection.execute(
                    f"SELECT key, value FROM state WHERE key IN ({key_placeholders})", keys
                ):
                    found[row["key"][len(_PRIMARY_PREFIX) :]] = row["value"]
        return found

    def set_asset_tags(
        self,
        asset_id: str,
        tag_ids: Sequence[str],
        *,
        primary: str | None = None,
        actor: str = "user",
        source: str | None = None,
        confidence: float | None = None,
        mark_organized: bool = False,
    ) -> list[dict[str, Any]]:
        """Replace an asset's tag set. All-or-nothing, bounded, validated.

        ``mark_organized`` stamps ``organized_at``/``organized_by`` in the SAME
        transaction, for the caller that has decided this write organizes the
        asset (``service.set_tags`` passes it only for a non-empty Librarian tag
        set). ``confidence`` is NOT recorded on the asset: it belongs to the tag
        assignments, which carry their own.
        """
        unique = list(dict.fromkeys(str(tag_id) for tag_id in tag_ids if tag_id))
        if len(unique) > MAX_TAGS_PER_ASSET:
            raise TagRefused("too_many_tags", str(len(unique)))
        if primary is not None and primary not in unique:
            raise TagRefused("primary_not_assigned")
        stamp = _now()
        try:
            with self._write() as connection:
                asset = connection.execute(
                    "SELECT asset_id, locked FROM assets WHERE asset_id = ?", (asset_id,)
                ).fetchone()
                if asset is None:
                    if not self._materialize_from_index(connection, asset_id, stamp):
                        raise TagRefused("asset_not_found")
                    asset = connection.execute(
                        "SELECT asset_id, locked FROM assets WHERE asset_id = ?", (asset_id,)
                    ).fetchone()
                    if asset is None:
                        raise TagRefused("asset_not_found")
                if actor != "user" and asset["locked"]:
                    raise TagRefused("asset_locked")
                if unique:
                    placeholders = ",".join("?" for _ in unique)
                    known = {
                        row["id"]
                        for row in connection.execute(
                            f"SELECT id FROM tags WHERE id IN ({placeholders})", unique
                        )
                    }
                    missing = [tag_id for tag_id in unique if tag_id not in known]
                    if missing:
                        raise TagRefused("tag_not_found", ",".join(missing[:3]))
                self._bump_revision(connection)
                connection.execute("DELETE FROM asset_tags WHERE asset_id = ?", (asset_id,))
                connection.executemany(
                    "INSERT INTO asset_tags(asset_id, tag_id, source, confidence, created_at) "
                    "VALUES(?, ?, ?, ?, ?)",
                    [(asset_id, tag_id, source or actor, confidence, stamp) for tag_id in unique],
                )
                if primary is None:
                    connection.execute(
                        "DELETE FROM state WHERE key = ?", (f"{_PRIMARY_PREFIX}{asset_id}",)
                    )
                else:
                    connection.execute(
                        "INSERT INTO state(key, value) VALUES(?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                        (f"{_PRIMARY_PREFIX}{asset_id}", primary),
                    )
                connection.execute(
                    "INSERT INTO edits(asset_id, actor, fields, before, after, at) "
                    "VALUES(?, ?, ?, NULL, ?, ?)",
                    (
                        asset_id,
                        actor,
                        json.dumps(["tags"], separators=(",", ":")),
                        json.dumps(unique),
                        stamp,
                    ),
                )
                if mark_organized:
                    # Her tag set is applied metadata (a favorite is not), so it
                    # is organizing work — but it says nothing about the asset's
                    # confidence, which stays NULL for exactly that reason.
                    connection.execute(
                        "UPDATE assets SET organized_at = ?, organized_by = 'librarian' "
                        "WHERE asset_id = ?",
                        (stamp, asset_id),
                    )
        except MetadataError:
            raise
        except sqlite3.Error as error:
            raise MetadataUnavailable(str(error)) from error
        return self.asset_tags(asset_id)

    # -- re-attribution ------------------------------------------------------

    def apply_attributions(
        self,
        attributions: Sequence[Attribution],
        *,
        guard_key: str,
        guard_value: str,
    ) -> int:
        """Move rows to the Librarian's provenance, in ONE transaction.

        The write half of :mod:`local_operator.librarian.backfill`: the caller
        brings the evidence (her own transcript) and this brings the atomicity.
        ``guard_key`` is a ``state`` fact recording that the pass FINISHED —
        including when it finished with nothing to move — so a pass that dies
        half-way is retried by the next boot while a finished one is one read.

        NO ``edits`` ROW IS WRITTEN. That table is the journal of what a caller
        did, and this pass did nothing: it re-read records already in it, which
        is why ``organized_at`` arrives as her original timestamp rather than as
        now. Each statement re-checks its own predicate, so a second pass over
        the same rows cannot stamp twice. Returns the number of rows moved.
        """
        moved = 0
        try:
            with self._write() as connection:
                for item in attributions:
                    fields = [field for field in item.fields if field in _ATTRIBUTABLE_FIELDS]
                    if not fields:
                        continue
                    assignments = ", ".join(f"{field}_source = 'librarian'" for field in fields)
                    # EVERY field the evidence claims must still be an agent's,
                    # and the row must still be unlocked and unorganized: the
                    # caller read its candidates outside this transaction, and
                    # a re-check inside it is what stops a user's own value (or
                    # a locked row) being stamped as hers by a stale read.
                    standing = " AND ".join(f"{field}_source = 'agent'" for field in fields)
                    cursor = connection.execute(
                        f"UPDATE assets SET {assignments}, organized_at = ?, "
                        "organized_by = 'librarian' "
                        f"WHERE asset_id = ? AND organized_at IS NULL AND locked = 0 "
                        f"AND {standing}",
                        (item.organized_at, item.asset_id),
                    )
                    if not cursor.rowcount:
                        continue
                    moved += 1
                if moved:
                    self._bump_revision(connection)
                # Written even for an empty pass: the guard means "this pass
                # has run", not "this pass found something".
                connection.execute(
                    "INSERT INTO state(key, value) VALUES(?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (guard_key, guard_value),
                )
        except MetadataError:
            raise
        except sqlite3.Error as error:
            raise MetadataUnavailable(str(error)) from error
        return moved

    # -- conventions --------------------------------------------------------

    def conventions(self) -> list[dict[str, Any]]:
        with self._read() as connection:
            if connection is None:
                return []
            rows = connection.execute("SELECT * FROM conventions ORDER BY kind, id")
            return [dict(row) for row in rows]

    def set_convention(
        self, convention_id: str, kind: str, body: str, *, actor: str = "librarian"
    ) -> dict[str, Any]:
        if not convention_id or not kind:
            raise TagRefused("convention_required")
        stamp = _now()
        try:
            with self._write() as connection:
                connection.execute(
                    "INSERT INTO conventions(id, kind, body, created_by, updated_at) "
                    "VALUES(?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET kind = excluded.kind, "
                    "body = excluded.body, created_by = excluded.created_by, "
                    "updated_at = excluded.updated_at",
                    (convention_id, kind, body, actor, stamp),
                )
                row = connection.execute(
                    "SELECT * FROM conventions WHERE id = ?", (convention_id,)
                ).fetchone()
                return dict(row)
        except sqlite3.Error as error:
            raise MetadataUnavailable(str(error)) from error

    # -- chat link ----------------------------------------------------------

    def set_chat(
        self, asset_id: str, session_id: str, *, at: float | None = None
    ) -> dict[str, Any]:
        stamp = _now() if at is None else at
        try:
            with self._write() as connection:
                asset = connection.execute(
                    "SELECT asset_id FROM assets WHERE asset_id = ?", (asset_id,)
                ).fetchone()
                if asset is None:
                    if not self._materialize_from_index(connection, asset_id, stamp):
                        raise TagRefused("asset_not_found")
                    asset = connection.execute(
                        "SELECT asset_id FROM assets WHERE asset_id = ?", (asset_id,)
                    ).fetchone()
                    if asset is None:
                        raise TagRefused("asset_not_found")
                connection.execute(
                    "INSERT INTO chats(asset_id, session_id, created_at, last_used_at) "
                    "VALUES(?, ?, ?, ?) ON CONFLICT(asset_id) DO UPDATE SET "
                    "session_id = excluded.session_id, last_used_at = excluded.last_used_at",
                    (asset_id, session_id, stamp, stamp),
                )
                connection.execute(
                    "INSERT INTO chat_history(asset_id, session_id, created_at, last_used_at) "
                    "VALUES(?, ?, ?, ?) ON CONFLICT(asset_id, session_id) DO UPDATE SET "
                    "last_used_at = excluded.last_used_at",
                    (asset_id, session_id, stamp, stamp),
                )
        except MetadataError:
            raise
        except sqlite3.Error as error:
            raise MetadataUnavailable(str(error)) from error
        return {"session_id": session_id, "created_at": stamp, "last_used_at": stamp}

    def chats_for_assets(self, asset_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        ids = list(dict.fromkeys(asset_ids))
        if not ids:
            return {}
        found: dict[str, dict[str, Any]] = {}
        with self._read() as connection:
            if connection is None:
                return found
            for start in range(0, len(ids), 500):
                chunk = ids[start : start + 500]
                placeholders = ",".join("?" for _ in chunk)
                for row in connection.execute(
                    f"SELECT * FROM chats WHERE asset_id IN ({placeholders})", chunk
                ):
                    found[row["asset_id"]] = dict(row)
        return found

    def chat(self, asset_id: str) -> dict[str, Any] | None:
        with self._read() as connection:
            if connection is None:
                return None
            row = connection.execute(
                "SELECT * FROM chats WHERE asset_id = ?", (asset_id,)
            ).fetchone()
            return dict(row) if row is not None else None

    def clear_chat(self, asset_id: str) -> bool:
        try:
            with self._write() as connection:
                cursor = connection.execute("DELETE FROM chats WHERE asset_id = ?", (asset_id,))
                return cursor.rowcount > 0
        except sqlite3.Error as error:
            raise MetadataUnavailable(str(error)) from error

    # -- edit log / stats ---------------------------------------------------

    def edits(self, asset_id: str | None = None, *, limit: int = 50) -> list[dict[str, Any]]:
        with self._read() as connection:
            if connection is None:
                return []
            if asset_id is None:
                rows = connection.execute(
                    "SELECT * FROM edits ORDER BY id DESC LIMIT ?", (max(1, min(limit, 500)),)
                )
            else:
                rows = connection.execute(
                    "SELECT * FROM edits WHERE asset_id = ? ORDER BY id DESC LIMIT ?",
                    (asset_id, max(1, min(limit, 500))),
                )
            return [dict(row) for row in rows]

    def last_edit_at(
        self,
        asset_id: str,
        *,
        actor: str | None = None,
        fields: Sequence[str] | None = None,
    ) -> float | None:
        """The newest edit's timestamp for an asset, by actor and/or field.

        The re-attribution dates an organization to when it actually happened
        (the edit that made it), not to the later pass that noticed it — and it
        cannot use :meth:`edits` for that, whose window is bounded and could cut
        off the row it is looking for. ``fields`` narrows to the edits that
        touched one of these fields: without it the newest edit by an agent can
        be a favorite or a later tag set rather than the naming edit that
        organized the asset.
        """
        clauses = ["asset_id = ?"]
        values: list[Any] = [asset_id]
        if actor is not None:
            clauses.append("actor = ?")
            values.append(actor)
        if fields:
            placeholders = ",".join("?" for _ in fields)
            # ``json_valid`` keeps ONE corrupt row from failing the read: the
            # column is written by ``json.dumps`` and nothing else.
            clauses.append(
                "json_valid(fields) AND EXISTS (SELECT 1 FROM json_each(edits.fields) "
                f"WHERE json_each.value IN ({placeholders}))"
            )
            values.extend(fields)
        with self._read() as connection:
            if connection is None:
                return None
            row = connection.execute(
                f"SELECT MAX(at) AS at FROM edits WHERE {' AND '.join(clauses)}", tuple(values)
            ).fetchone()
            return float(row["at"]) if row is not None and row["at"] is not None else None

    def stats(self) -> dict[str, Any]:
        with self._read() as connection:
            if connection is None:
                return {"assets": 0, "tags": 0, "chats": 0, "conventions": 0, "available": False}
            assets = connection.execute("SELECT COUNT(*) FROM assets").fetchone()[0]
            ordered = connection.execute(
                "SELECT COUNT(*) FROM assets WHERE organized_at IS NOT NULL"
            ).fetchone()[0]
            tags = connection.execute("SELECT COUNT(*) FROM tags").fetchone()[0]
            chats = connection.execute("SELECT COUNT(*) FROM chats").fetchone()[0]
            conventions = connection.execute("SELECT COUNT(*) FROM conventions").fetchone()[0]
            return {
                "assets": int(assets),
                "organized": int(ordered),
                "tags": int(tags),
                "chats": int(chats),
                "conventions": int(conventions),
                "schema_version": SCHEMA_VERSION,
                "available": True,
            }

    def compact_derived_stubs(
        self,
        *,
        batch_size: int = 5000,
        sleep_s: float = 0.02,
        min_age_s: float = 60.0,
        force: bool = False,
        stop_event: threading.Event | None = None,
    ) -> int:
        """Delete orphaned pure-derived stub rows from ``assets`` in bounded chunks.

        Older builds eagerly inserted a derived stub into ``assets`` on every
        session scan and read-only detail fetch, bloating ``assets`` with tens
        of thousands of untouched rows. Only rows with zero user/Librarian/agent
        provenance, default flags, older than ``min_age_s`` (so an in-flight
        ``ensure_asset`` immediately preceding ``update_fields`` is never raced),
        and zero references in ``asset_tags``, ``chats``, ``chat_history``, or
        ``edits`` are eligible.

        Chunked ``BEGIN IMMEDIATE`` commits with short yields prevent huge WAL
        bursts and avoid starving concurrent writes. Records
        :data:`COMPACT_STUBS_KEY` only after every eligible stub is gone so an
        interrupted pass resumes cleanly on the next writer startup.
        """
        if not force and self.state_value(COMPACT_STUBS_KEY) == "1":
            return 0
        chunk = max(1, int(batch_size))
        cutoff = _now() - max(0.0, float(min_age_s))
        total_deleted = 0
        while True:
            if stop_event is not None and stop_event.is_set():
                return total_deleted
            try:
                with self._write() as connection:
                    cursor = connection.execute(
                        "DELETE FROM assets WHERE asset_id IN ("
                        "  SELECT a.asset_id FROM assets a "
                        "  WHERE (a.name_source IS NULL OR a.name_source = 'derived') "
                        "    AND (a.description_source IS NULL "
                        "         OR a.description_source = 'derived') "
                        "    AND a.favorite = 0 AND a.locked = 0 AND a.archived = 0 "
                        "    AND a.organized_at IS NULL AND a.organized_by IS NULL "
                        "    AND a.confidence IS NULL "
                        "    AND a.updated_at <= ? "
                        "    AND NOT EXISTS ("
                        "      SELECT 1 FROM asset_tags at WHERE at.asset_id = a.asset_id"
                        "    ) "
                        "    AND NOT EXISTS ("
                        "      SELECT 1 FROM chats c WHERE c.asset_id = a.asset_id"
                        "    ) "
                        "    AND NOT EXISTS ("
                        "      SELECT 1 FROM chat_history ch WHERE ch.asset_id = a.asset_id"
                        "    ) "
                        "    AND NOT EXISTS ("
                        "      SELECT 1 FROM edits e WHERE e.asset_id = a.asset_id"
                        "    ) "
                        "  LIMIT ?"
                        ")",
                        (cutoff, chunk),
                    )
                    deleted = max(0, int(cursor.rowcount or 0))
                    total_deleted += deleted
                    if deleted < chunk:
                        connection.execute(
                            "INSERT INTO state(key, value) VALUES(?, '1') "
                            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                            (COMPACT_STUBS_KEY,),
                        )
                        connection.execute("PRAGMA optimize")
                        return total_deleted
            except MetadataUnavailable:
                return total_deleted
            if sleep_s > 0:
                if stop_event is not None:
                    if stop_event.wait(sleep_s):
                        return total_deleted
                else:
                    time.sleep(sleep_s)

    def schema_version(self) -> int | None:
        with self._read() as connection:
            if connection is None:
                return None
            row = connection.execute(
                "SELECT value FROM state WHERE key = 'schema_version'"
            ).fetchone()
            return int(row["value"]) if row is not None else None


def _tag_id(name: str) -> str:
    # 10 hex chars, stable for a name: the design's "stable 10-hex id". Two
    # concurrent creates of the same name compute the same id, which is what
    # makes the IntegrityError loser path a plain read.
    import hashlib

    return hashlib.sha256(name.encode("utf-8")).hexdigest()[:10]


def _normalise_tag_name(name: str) -> str:
    value = (name or "").strip().lower()
    if not value:
        raise TagRefused("tag_name_required")
    if len(value) > 24 or not _TAG_GRAMMAR.match(value):
        raise TagRefused("bad_tag_name", value[:40])
    return value


_TAG_GRAMMAR: Final = re.compile(r"^[a-z0-9][a-z0-9_-]{0,23}$")


__all__ = [
    "FIELD_SOURCES",
    "MAX_TAGS_PER_ASSET",
    "MetadataError",
    "MetadataStore",
    "MetadataUnavailable",
    "SCHEMA_VERSION",
    "TAG_CATEGORIES",
    "TAG_CREATORS",
    "TagRefused",
]
