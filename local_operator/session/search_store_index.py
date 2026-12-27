"""SQLite FTS5 engine behind one-shot conversation store search.

``search_store`` used to answer every keystroke by walking all ~3,165 session
directories (~14,500 stats), loading and rewriting a 3.7 MB JSON digest file, and
running a ``GROUP BY docs.sid`` FTS5 query gated on exact byte stamps. This module
replaces that hot path with two read-mostly SQLite snapshots:

* **A sidecar database** (``cache/chat-search/store-index-v1.sqlite3``) owned only
  by this module: ``session_meta`` (per-directory visibility verdicts, display
  name, past names, recency, directory ``st_ctime_ns``/``st_ino`` change stamps,
  transcript generation, and lowercased head digest), a Porter FTS5
  ``title_terms`` table (weighted ``title`` + ``names``), a ``trigram`` FTS5
  ``title_trigram`` table for deterministic substring/fuzzy title recall, and a
  per-session ``session_head`` FTS5 table over the bounded opening digest.
  It is a SEPARATE file from ``deep_search``'s ``topics-v2.sqlite3`` on purpose:
  ``deep_search`` owns that writer, schema and corrupt-cache contracts (its tests
  pin that a non-database ``topics-v2.sqlite3`` is never overwritten). A sidecar
  never contends with ``deep_search``'s writer lock and never alters
  ``deep_matches`` semantics. Steady-state queries open BOTH databases
  ``mode=ro`` with short timeouts and issue zero writes on an unchanged store.
* **``deep_search``'s existing ``terms``/``docs``/``sources`` message tables**
  are REUSED read-only for full-journal recall — the live ~275k-message index is
  used immediately rather than rebuilt — and kept current through
  ``deep_search``'s single boundary-checked incremental indexer (synchronously
  for newly discovered sessions and changed candidates via
  ``index_sources_now``; background cadence for active-appended journals).

Freshness without per-keystroke walks:
* Store-level doorbells cost a handful of ``os.stat`` calls per query:
  ``sessions/`` ``(st_mtime_ns, st_ctime_ns)`` (new/disposed dirs, chmod), the
  persisted ``sync_state`` root stamp, ``run/session_list_epoch`` when present
  (cross-process title-text doorbell), and ``archived-sessions.json`` via a
  stat-signature memo (never ``read_archived``'s per-id ``isdir`` prune). When the
  ``sessions/`` root stamp moved we run a names-only ``os.scandir`` diff against
  ``session_meta`` and synchronously index NEW / delete DISPOSED directories
  BEFORE querying — new chats are findable on the very first query with zero
  sleeps, across processes. When ``session_list_epoch`` moved (a rename, which
  restores ``session_dir`` mtime) we synchronously refresh only directories whose
  ``st_ctime_ns`` moved; on tiny bare stores without ``run/`` a bounded
  ``dir_ctime_ns`` sweep provides the same guarantee.
* Candidate verification stats ONLY inspected candidates (``os.stat`` on the
  session dir and its transcript ``str`` paths — never ``Path`` per stat). A
  directory's ``st_ctime_ns`` cannot be restored by ``os.utime`` (unlike mtime,
  which ``write_session_title``/``mark_session_origin``/``temporary`` deliberately
  restore), so any create/replace/unlink inside it marks the row dirty and we
  re-read ONLY that session's markers synchronously.
* ``terms`` and ``session_head`` FTS rows are kept for hidden dirs too and SQL
  candidate retrieval does not hard-filter ``session_meta.visible``: visibility
  is decided at candidate verification against fresh ``dir_ctime_ns`` and live
  ``archived-sessions.json`` membership. That makes ``0 -> 1`` transitions
  (``origin.json`` unlinked, side promoted, temporary Keep, archived revealed)
  visible immediately even when the row was hidden in ``session_meta``, while
  hidden rows can never leak into results.
* Body recall from ``terms`` is gated on ``sources`` manifest generation equality
  (same filename, codec, and file identity, with current size >= indexed size)
  so replaced or shrunk transcripts never serve stale ``terms`` hits. Pure
  APPENDS (same file identity, non-shrinking size) keep their indexed prefix
  eligible — active chats never vanish from search for appending a byte, unlike
  ``deep_matches``'s exact byte-size stamp ``ready`` gate. ``session_head`` is
  maintained from the opening digest by the metadata sync and background worker.

Ranking tiers (wire ``rank`` and ``body_match``):
* ``RANK_NAME`` (0): exact ``needle`` substring in ``fork_haystack(name)`` or all
  query terms matched as words/inflections in visible title.
* ``RANK_ID`` (1): exact ``needle`` substring in session id (not name).
* ``RANK_BODY`` (2): literal full-coverage body match (every query term matched
  by word/inflection in journal ``terms`` or opening ``session_head``), or full
  literal past-name match.
* ``RANK_SOFT`` (3): prefix-only, title-typo, concept-alias (``_RELATED``),
  and partial-coverage matches. ``body_match`` is True iff ``name_or_id_hit``
  is False (visible name/id do not explain the match).

Within/between tiers, order is a pure function of ``(query, store facts)``:
exact-name > name substring > whole-word title > id > literal body/past-name
(rewarding BM25-position RRF, opening coverage, phrase/co-occurrence
and opening-digest evidence) > partial literal > prefix > title typo > concept alias,
with exact ties broken by ``mtime`` desc then ``sid`` asc (never typing history).
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import stat
import threading
import time
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from local_operator import resume
from local_operator.resume import SessionRow, is_user_session_origin
from local_operator.session import compression, deep_search, search_index, temporary
from local_operator.session.deep_search import _fts_text, _fts_word, _private_file
from local_operator.session.list_signal import session_list_epoch_path
from local_operator.session.retention import session_activity_path
from local_operator.session.search_relevance import (
    _RELATED,
    query_terms,
    topic_words,
    word_forms,
)
from local_operator.session.side_conversations import is_side

logger = logging.getLogger(__name__)

#: Wire tiers — re-exported values from ``session_search`` (asserted equal there).
RANK_NAME = 0
RANK_ID = 1
RANK_BODY = 2
RANK_SOFT = 3

_PRECISE_ENOUGH = 3
_SCHEMA_VERSION = 4
_SIDECAR_NAME = "store-index-v1.sqlite3"
_HEAD_READ_BYTES = 32_768  # bounded head read; digest itself caps at DIGEST_CHARS
_MAX_TERMS = 8  # bound per-term SQL fan-out on long natural-language queries
_MAX_AUX_TERMS = 4  # prefix/alias per-term fan-out cap
_BARE_SWEEP_MAX = 64
_ROOT_NAMES_OK: dict[str, tuple[str, frozenset[str]]] = {}  # root_stamp -> session dir names
_ORIG_SESSION_NAME = resume.session_name
_BODY_COMMON_PROBE = 2048  # postings cap above which bm25 scoring is skipped

_SOURCE_NAMES: tuple[tuple[str, str | None], ...] = (
    (compression.PLAIN_FILENAME, None),
    *((name, compression._codec_for(Path(name))) for name in compression.ARCHIVE_FILENAMES),
)

_SIDE_CAR_DDL = """
CREATE TABLE IF NOT EXISTS session_meta (
    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
    sid TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    haystack_fold TEXT NOT NULL,
    sid_fold TEXT NOT NULL,
    past_names_json TEXT NOT NULL,
    mtime REAL NOT NULL,
    origin TEXT NOT NULL,
    visible INTEGER NOT NULL,
    forked INTEGER NOT NULL,
    dir_ctime_ns INTEGER NOT NULL,
    dir_mtime_ns INTEGER NOT NULL,
    dir_ino INTEGER NOT NULL,
    tr_name TEXT NOT NULL,
    tr_codec TEXT,
    tr_dev INTEGER NOT NULL,
    tr_ino INTEGER NOT NULL,
    tr_size INTEGER NOT NULL,
    tr_mtime_ns INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS session_meta_hay_cov ON session_meta(haystack_fold, sid_fold);
CREATE VIRTUAL TABLE IF NOT EXISTS title_terms USING fts5(
    title, names, tokenize='porter unicode61 tokenchars ''_'''
);
CREATE VIRTUAL TABLE IF NOT EXISTS title_trigram USING fts5(
    title, names, tokenize='trigram case_sensitive 0'
);
CREATE VIRTUAL TABLE IF NOT EXISTS session_head USING fts5(
    digest, tokenize='porter unicode61 tokenchars ''_'''
);
CREATE TABLE IF NOT EXISTS sync_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class SearchIndexUnavailable(Exception):
    """The SQLite FTS path cannot serve this store; caller runs legacy fallback."""


class _Cancelled(BaseException):
    """Cooperative cancellation requested; caught at the public boundary."""


def _check_cancel(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise _Cancelled


@lru_cache(maxsize=32768)
def _tok(word: str) -> str:
    return _fts_word(word)


def _q(text: str) -> str:
    return '"' + text.replace('"', '""') + '"'


def _forms_group(term: str) -> str:
    # Index text uses the exact same ``_fts_word`` + ``porter`` pipeline, so a
    # single quoted base token already stems query and index symmetrically.
    # Avoids scanning redundant inflection branches over identical stems.
    return _q(_tok(term))


# ---------------------------------------------------------------------------
# Per-session record extraction
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _MetaRow:
    sid: str
    name: str = ""
    past_names: list[str] = field(default_factory=list)
    mtime: float = 0.0
    origin: str = ""
    visible: bool = False
    forked: bool = False
    dir_ctime_ns: int = 0
    dir_mtime_ns: int = 0
    dir_ino: int = 0
    tr_name: str = ""
    tr_codec: str | None = None
    tr_dev: int = 0
    tr_ino: int = 0
    tr_size: int = 0
    tr_mtime_ns: int = 0
    digest_fold: str = ""

    @property
    def haystack(self) -> str:
        return f"{resume.FORK_HAYSTACK} {self.name}" if self.forked else self.name

    @property
    def haystack_fold(self) -> str:
        return self.haystack.lower()

    def source(
        self, sessions_dir_str: str
    ) -> tuple[Path, str | None, tuple[int, int, int, int]] | None:
        if not self.tr_name:
            return None
        return (
            Path(f"{sessions_dir_str}/{self.sid}/{self.tr_name}"),
            self.tr_codec,
            (self.tr_dev, self.tr_ino, self.tr_size, self.tr_mtime_ns),
        )


def _transcript_stat(dir_str: str) -> tuple[str, str | None, os.stat_result | None]:
    for name, codec in _SOURCE_NAMES:
        try:
            info = os.stat(f"{dir_str}/{name}")
        except OSError:
            continue
        if stat.S_ISREG(info.st_mode):
            return name, codec, info
    return "", None, None


_ENVELOPE_RE = re.compile(
    r"<(operator-references|skill)\b[^>]*>.*?</\1>", re.DOTALL
)


def _read_head_info(session_dir: Path) -> tuple[str, str]:
    """One bounded head read -> ``(digest, fallback_title_or_opener)``.

    Avoids ``resume.session_name``'s fallback chain (which lazily imports the
    2 MB ``tools.builtin`` module through ``user_row_text``) on cold bulk syncs
    where sidecar titles are absent. Still used directly whenever sidecar title
    exists only to compute ``digest``.
    """
    try:
        raw = compression.read_head(session_dir, _HEAD_READ_BYTES)
    except Exception:  # damaged/unsupported archive: title still searchable
        return "", ""
    if not raw:
        return "", ""
    text = raw.decode("utf-8", errors="replace")
    try:
        digest = search_index._digest_text(text)
    except Exception:
        digest = ""
    opener = ""
    try:
        titles = resume._TITLE_ROW_RE.findall(text)
        if titles:
            parsed = json.loads(f'"{titles[-1]}"')
            if isinstance(parsed, str):
                opener = " ".join(parsed.split())
    except (ValueError, TypeError):
        pass
    if not opener:
        for line in text.splitlines():
            line = line.strip()
            if not line.startswith("{") or '"user"' not in line:
                continue
            entry = resume.load_json_tolerant(line)
            if not isinstance(entry, dict) or entry.get("type") != "message":
                continue
            payload = entry.get("payload")
            if not isinstance(payload, dict) or payload.get("role") != "user":
                continue
            if payload.get("custom_type"):
                continue
            texts = search_index._texts(payload.get("content"))
            raw_text = "\n".join(texts).strip()
            cleaned = _ENVELOPE_RE.sub("", raw_text).strip()
            if cleaned:
                opener = resume._condense(cleaned, resume.NAME_MAX_CHARS)
                break
    return digest, opener


def _read_digest(session_dir: Path) -> str:
    return _read_head_info(session_dir)[0]


def _build_record(
    sessions_dir_str: str,
    sid: str,
    dir_st: os.stat_result,
    *,
    covered_stamps: dict[str, tuple[str, str | None, int, str]] | None = None,
) -> _MetaRow | None:
    """Read one session directory's metadata row (``None`` if not a directory).

    Metadata/title/head FTS rows are computed even for currently hidden rows
    (``visible=False``) so a later marker removal or promotion that flips them
    visible is immediately discoverable via FTS before candidate verification
    confirms fresh visibility. Never raises past one session's bad sidecar
    except to its caller's per-row guard (``session_name`` errors).
    """
    if not stat.S_ISDIR(dir_st.st_mode):
        return None
    dir_str = f"{sessions_dir_str}/{sid}"
    session_dir = Path(dir_str)
    rec = _MetaRow(
        sid=sid,
        dir_ctime_ns=dir_st.st_ctime_ns,
        dir_mtime_ns=dir_st.st_mtime_ns,
        dir_ino=dir_st.st_ino,
    )
    origin = resume.session_origin(session_dir)
    rec.origin = origin
    origin_ok = is_user_session_origin(origin)
    is_temp = temporary.is_marked_path(dir_str)
    is_side_conv = is_side(dir_str)

    tr_name, tr_codec, tr_info = _transcript_stat(dir_str)
    if tr_info is not None:
        rec.tr_name = tr_name
        rec.tr_codec = tr_codec
        rec.tr_dev = tr_info.st_dev
        rec.tr_ino = tr_info.st_ino
        rec.tr_size = tr_info.st_size
        rec.tr_mtime_ns = tr_info.st_mtime_ns
    mtime = session_activity_path(dir_str)
    if mtime is None:
        return rec  # no activity clock yet (draft): not a resumable row
    rec.mtime = mtime

    # One sidecar read yields both the current title and past names. Only call
    # ``resume.session_name`` when a test patched it; otherwise fall back to the
    # journal title / opener from the single head read we already paid for.
    sidecar = resume.read_title_state(session_dir)
    rec.past_names = (
        [n for n in sidecar.names if isinstance(n, str)] if sidecar is not None else []
    )
    has_title = bool(sidecar is not None and sidecar.text)
    covered = False
    if covered_stamps is not None and rec.tr_name:
        # Already indexed at this exact generation in ``terms``: full-journal FTS
        # covers turn 1 too, so skip re-reading/digesting a redundant 32 KB head.
        sc = covered_stamps.get(sid)
        if (
            sc is not None
            and sc[0] == rec.tr_name
            and sc[1] == rec.tr_codec
            and sc[3] == f"{rec.tr_dev}:{rec.tr_ino}"
            and rec.tr_size >= sc[2]
        ):
            covered = True

    if resume.session_name is not _ORIG_SESSION_NAME:
        rec.name = resume.session_name(session_dir)
        if not covered:
            rec.digest_fold = _read_digest(session_dir).lower()
    elif has_title:
        assert sidecar is not None
        rec.name = sidecar.text
        if not covered:
            rec.digest_fold = _read_digest(session_dir).lower()
    else:
        digest, fallback_name = _read_head_info(session_dir)
        rec.name = fallback_name
        rec.digest_fold = "" if covered else digest.lower()
    rec.forked = bool(origin == resume.ORIGIN_FORK and resume.wears_inherited_title(session_dir))
    rec.visible = bool(origin_ok and not is_temp and not is_side_conv)
    return rec


# Column order shared by INSERT/UPDATE and SELECT hydration below.
_META_COLS = (
    "rowid,sid,name,haystack_fold,sid_fold,past_names_json,mtime,origin,visible,forked,"
    "dir_ctime_ns,dir_ino,tr_name,tr_codec,tr_dev,tr_ino,tr_size,tr_mtime_ns,digest_fold"
)


@dataclass(slots=True)
class _MetaRec:
    rowid: int
    sid: str
    name: str
    haystack_fold: str
    sid_fold: str
    past_names: list[str]
    mtime: float
    origin: str
    visible: bool
    forked: bool
    dir_ctime_ns: int
    dir_mtime_ns: int
    dir_ino: int
    tr_name: str
    tr_codec: str | None
    tr_dev: int
    tr_ino: int
    tr_size: int
    tr_mtime_ns: int
    digest_fold: str

    @property
    def haystack(self) -> str:
        return f"{resume.FORK_HAYSTACK} {self.name}" if self.forked else self.name

    def to_row(self, *, archived: bool, mtime: float | None = None) -> SessionRow:
        return SessionRow(
            self.sid,
            self.mtime if mtime is None else mtime,
            self.name,
            forked=self.forked,
            archived=archived,
            temporary=False,
        )


def _meta_from_db_tuple(t: tuple[Any, ...]) -> _MetaRec:
    try:
        past = json.loads(t[5])
        past_list = [p for p in past if isinstance(p, str)] if isinstance(past, list) else []
    except (ValueError, TypeError):
        past_list = []
    return _MetaRec(
        rowid=int(t[0]),
        sid=str(t[1]),
        name=str(t[2]),
        haystack_fold=str(t[3]),
        sid_fold=str(t[4]),
        past_names=past_list,
        mtime=float(t[6]),
        origin=str(t[7]),
        visible=bool(t[8]),
        forked=bool(t[9]),
        dir_ctime_ns=int(t[10]),
        dir_mtime_ns=int(t[11]),
        dir_ino=int(t[12]),
        tr_name=str(t[13]),
        tr_codec=t[14],
        tr_dev=int(t[15]),
        tr_ino=int(t[16]),
        tr_size=int(t[17]),
        tr_mtime_ns=int(t[18]),
        digest_fold="",
    )


def _meta_rec_from_meta_row(rec: _MetaRow, rowid: int) -> _MetaRec:
    return _MetaRec(
        rowid=rowid,
        sid=rec.sid,
        name=rec.name,
        haystack_fold=rec.haystack_fold,
        sid_fold=rec.sid.lower(),
        past_names=list(rec.past_names),
        mtime=rec.mtime,
        origin=rec.origin,
        visible=rec.visible,
        forked=rec.forked,
        dir_ctime_ns=rec.dir_ctime_ns,
        dir_mtime_ns=rec.dir_mtime_ns,
        dir_ino=rec.dir_ino,
        tr_name=rec.tr_name,
        tr_codec=rec.tr_codec,
        tr_dev=rec.tr_dev,
        tr_ino=rec.tr_ino,
        tr_size=rec.tr_size,
        tr_mtime_ns=rec.tr_mtime_ns,
        digest_fold=rec.digest_fold,
    )


def _upsert_meta_rows(db: sqlite3.Connection, rows: Sequence[_MetaRow]) -> None:
    for rec in rows:
        found = db.execute(
            "SELECT rowid,name,past_names_json,tr_ino FROM session_meta WHERE sid=?",
            (rec.sid,),
        ).fetchone()
        hay_fold = rec.haystack_fold
        past_json = json.dumps(rec.past_names, ensure_ascii=False)
        is_new = found is None
        title_changed = is_new or found[1] != rec.name or found[2] != past_json
        gen_changed = is_new or int(found[3]) != rec.tr_ino
        if is_new:
            cur = db.execute(
                "INSERT INTO session_meta("
                "sid,name,haystack_fold,sid_fold,past_names_json,mtime,origin,"
                "visible,forked,dir_ctime_ns,dir_mtime_ns,dir_ino,tr_name,tr_codec,"
                "tr_dev,tr_ino,tr_size,tr_mtime_ns) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    rec.sid,
                    rec.name,
                    hay_fold,
                    rec.sid.lower(),
                    past_json,
                    rec.mtime,
                    rec.origin,
                    int(rec.visible),
                    int(rec.forked),
                    rec.dir_ctime_ns,
                    rec.dir_mtime_ns,
                    rec.dir_ino,
                    rec.tr_name,
                    rec.tr_codec,
                    rec.tr_dev,
                    rec.tr_ino,
                    rec.tr_size,
                    rec.tr_mtime_ns,
                ),
            )
            rowid = int(cur.lastrowid or 0)
        else:
            rowid = int(found[0])
            db.execute(
                "UPDATE session_meta SET name=?,haystack_fold=?,sid_fold=?,"
                "past_names_json=?,mtime=?,origin=?,visible=?,forked=?,dir_ctime_ns=?,"
                "dir_mtime_ns=?,dir_ino=?,tr_name=?,tr_codec=?,tr_dev=?,tr_ino=?,"
                "tr_size=?,tr_mtime_ns=? WHERE rowid=?",
                (
                    rec.name,
                    hay_fold,
                    rec.sid.lower(),
                    past_json,
                    rec.mtime,
                    rec.origin,
                    int(rec.visible),
                    int(rec.forked),
                    rec.dir_ctime_ns,
                    rec.dir_mtime_ns,
                    rec.dir_ino,
                    rec.tr_name,
                    rec.tr_codec,
                    rec.tr_dev,
                    rec.tr_ino,
                    rec.tr_size,
                    rec.tr_mtime_ns,
                    rowid,
                ),
            )
        # Rewrite FTS shadow tables ONLY when their source text changed (title
        # edit or transcript generation replacement), never on size/mtime drift.
        if title_changed:
            db.execute("DELETE FROM title_terms WHERE rowid=?", (rowid,))
            db.execute("DELETE FROM title_trigram WHERE rowid=?", (rowid,))
            if rec.name or rec.past_names:
                db.execute(
                    "INSERT INTO title_terms(rowid,title,names) VALUES (?,?,?)",
                    (rowid, _fts_text(rec.name), _fts_text(" ".join(rec.past_names))),
                )
                db.execute(
                    "INSERT INTO title_trigram(rowid,title,names) VALUES (?,?,?)",
                    (rowid, rec.name, " ".join(rec.past_names)),
                )
        if gen_changed:
            db.execute("DELETE FROM session_head WHERE rowid=?", (rowid,))
            if rec.digest_fold:
                db.execute(
                    "INSERT INTO session_head(rowid,digest) VALUES (?,?)",
                    (rowid, _fts_text(rec.digest_fold)),
                )


def _delete_meta_sids(db: sqlite3.Connection, sids: Sequence[str]) -> None:
    for start in range(0, len(sids), 500):
        chunk = list(sids[start : start + 500])
        marks = ",".join("?" for _ in chunk)
        rowids = [
            r[0]
            for r in db.execute(
                f"SELECT rowid FROM session_meta WHERE sid IN ({marks})", chunk
            )
        ]
        for rowid in rowids:
            db.execute("DELETE FROM title_terms WHERE rowid=?", (rowid,))
            db.execute("DELETE FROM title_trigram WHERE rowid=?", (rowid,))
            db.execute("DELETE FROM session_head WHERE rowid=?", (rowid,))
        db.execute(f"DELETE FROM session_meta WHERE sid IN ({marks})", chunk)


# ---------------------------------------------------------------------------
# Sidecar lifecycle, private permissions, locks, archive memo
# ---------------------------------------------------------------------------

_SIDE_LOCKS_GUARD = threading.Lock()
_SYNC_LOCKS: dict[str, threading.Lock] = {}
_SIDE_WRITE_LOCKS: dict[str, threading.Lock] = {}
_ARCHIVED_MEMO: dict[str, tuple[tuple[int, int, int, int] | None, frozenset[str]]] = {}
_ARCHIVED_MEMO_LOCK = threading.Lock()


def _lock_for(table: dict[str, threading.Lock], key: str) -> threading.Lock:
    with _SIDE_LOCKS_GUARD:
        lock = table.get(key)
        if lock is None:
            lock = threading.Lock()
            table[key] = lock
        return lock


def _acquire_cancellable(lock: threading.Lock, cancel: threading.Event | None) -> None:
    while not lock.acquire(timeout=0.05):
        _check_cancel(cancel)


def _sidecar_path(config_dir: Path) -> Path:
    return config_dir / "cache" / "chat-search" / _SIDECAR_NAME


def _create_sidecar_schema(db: sqlite3.Connection) -> None:
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version != _SCHEMA_VERSION:
        # Derived cache only: a schema bump drops OUR sidecar tables and rebuilds
        # from the session store. Never touches ``topics-v2.sqlite3``.
        db.executescript(
            "DROP TABLE IF EXISTS title_terms;"
            "DROP TABLE IF EXISTS title_trigram;"
            "DROP TABLE IF EXISTS session_head;"
            "DROP TABLE IF EXISTS session_meta;"
            "DROP TABLE IF EXISTS sync_state;"
        )
        db.executescript(_SIDE_CAR_DDL)
        db.execute(f"PRAGMA user_version={_SCHEMA_VERSION}")
    else:
        # Freshly created empty file has user_version 0 handled above; for
        # version match also ensure tables exist in case of partial creation.
        row = db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='session_meta'"
        ).fetchone()
        if row is None:
            db.executescript(_SIDE_CAR_DDL)


def _open_sidecar_writer(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    except FileExistsError:
        pass
    if not _private_file(path):
        raise SearchIndexUnavailable("sidecar permissions refused")
    db = sqlite3.connect(str(path), timeout=0.25)
    try:
        _create_sidecar_schema(db)
    except BaseException:
        db.close()
        raise
    return db


def _open_sidecar(config_dir: Path) -> sqlite3.Connection:
    """Open sidecar read-write for sync, rebuilding a corrupt sidecar once.

    Never touches ``topics-v2.sqlite3``; if the sidecar cannot be opened privately
    and used, raises :class:`SearchIndexUnavailable` so the caller falls back.
    """
    path = _sidecar_path(config_dir)
    try:
        return _open_sidecar_writer(path)
    except SearchIndexUnavailable:
        raise
    except (sqlite3.Error, OSError) as first:
        try:
            for suffix in ("", "-wal", "-shm"):
                candidate = Path(str(path) + suffix)
                if os.path.lexists(candidate):
                    st = os.lstat(candidate)
                    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
                        raise SearchIndexUnavailable("corrupt sidecar not regular") from first
            for suffix in ("", "-wal", "-shm"):
                Path(str(path) + suffix).unlink(missing_ok=True)
            return _open_sidecar_writer(path)
        except SearchIndexUnavailable:
            raise
        except (OSError, sqlite3.Error) as second:
            raise SearchIndexUnavailable("sidecar unusable") from second


def _open_ro(path: Path, timeout_s: float = 0.05) -> sqlite3.Connection:
    db = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=timeout_s)
    db.execute("PRAGMA query_only = ON")
    return db


def _archived_ids(config_dir: Path) -> frozenset[str]:
    """Stat-memoized archive membership (1 ``os.stat``, never per-id ``isdir``)."""
    from local_operator.session.archived import ARCHIVED_FILE

    path_str = os.path.join(str(config_dir), ARCHIVED_FILE)
    try:
        st = os.stat(path_str)
        sig = (
            (st.st_ino, st.st_mtime_ns, st.st_size, st.st_ctime_ns)
            if stat.S_ISREG(st.st_mode)
            else None
        )
    except OSError:
        sig = None
    key = str(config_dir)
    with _ARCHIVED_MEMO_LOCK:
        hit = _ARCHIVED_MEMO.get(key)
        if hit is not None and hit[0] == sig:
            return hit[1]
    ids: frozenset[str] = frozenset()
    if sig is not None:
        try:
            raw = Path(path_str).read_text(encoding="utf-8", errors="replace")
            payload = json.loads(raw)
            if isinstance(payload, list):
                ids = frozenset(
                    item
                    for item in payload
                    if isinstance(item, str) and item and "/" not in item and "\\" not in item
                )
        except (OSError, ValueError, RecursionError):
            ids = frozenset()
    with _ARCHIVED_MEMO_LOCK:
        if len(_ARCHIVED_MEMO) > 64:
            _ARCHIVED_MEMO.clear()
        _ARCHIVED_MEMO[key] = (sig, ids)
    return ids


# ---------------------------------------------------------------------------
# Structural delta sync (root mtime + doorbell/ctime sweep) under per-root lock
# ---------------------------------------------------------------------------


def _read_sync_value(db: sqlite3.Connection, key: str) -> str | None:
    row = db.execute("SELECT value FROM sync_state WHERE key=?", (key,)).fetchone()
    return str(row[0]) if row is not None else None


def _epoch_stamp(config_dir: Path) -> str | None:
    p = session_list_epoch_path(config_dir)
    try:
        st = os.stat(os.fspath(p))
    except OSError:
        return None
    return f"{st.st_ino}:{st.st_mtime_ns}:{st.st_ctime_ns}"


def _write_names_file(
    db: sqlite3.Connection,
    config_dir: Path,
    *,
    force: bool = False,
    exclude: frozenset[str] = frozenset(),
) -> None:
    """Maintain ``cache/session_search_names.v1.json`` compatibly with resume's name cache.

    Never contains sessions skipped on this pass (``exclude``), matching legacy
    ``recent_session_rows``'s rule that a row raising during name construction
    is uncached and reported via ``skipped``.
    """
    path = config_dir / "cache" / "session_search_names.v1.json"
    try:
        cur_mtime = path.stat().st_mtime_ns
    except OSError:
        cur_mtime = 0
    state = f"{cur_mtime}:{sorted(exclude) if exclude else ''}"
    stored = _read_sync_value(db, "names_state")
    if not force and stored is not None and stored == state:
        return
    fresh = {
        str(sid): str(name)
        for sid, name in db.execute("SELECT sid,name FROM session_meta WHERE visible=1")
        if str(sid) not in exclude
    }
    from local_operator.atomic_files import atomic_write_text

    atomic_write_text(path, json.dumps(fresh, ensure_ascii=False), mode=0o600)
    try:
        new_mtime = path.stat().st_mtime_ns
    except OSError:
        return
    db.execute(
        "INSERT OR REPLACE INTO sync_state(key,value) VALUES ('names_state',?)",
        (f"{new_mtime}:{sorted(exclude) if exclude else ''}",),
    )
    db.commit()


def _store_appears_unreadable(error: OSError, strict: bool) -> bool:
    if strict:
        from local_operator.session.errors import SessionStoreUnavailable

        raise SessionStoreUnavailable(resume._store_error_detail(error)) from error
    return False


_SYNC_FAST_OK: dict[str, tuple[str, str | None, int]] = {}
_EPOCH_LAST_FG_SWEEP: dict[str, float] = {}


def _scan_dir_names(sessions_dir_str: str, strict: bool) -> set[str] | None:
    """Names of non-hidden session directories in one ``os.scandir`` pass."""
    from local_operator.session.errors import SessionStoreUnavailable

    try:
        with os.scandir(sessions_dir_str) as entries:
            return {
                entry.name
                for entry in entries
                if not entry.name.startswith(".") and entry.is_dir(follow_symlinks=False)
            }
    except FileNotFoundError:
        return None
    except OSError as error:
        if strict:
            raise SessionStoreUnavailable(resume._store_error_detail(error)) from error
        return None


def _sync_structural(
    config_dir: Path,
    *,
    strict: bool,
    cancel: threading.Event | None,
    skipped: list[str] | None,
) -> bool:
    """Reconcile membership and dirty markers without per-keystroke store walks.

    Steady state costs one ``os.stat`` on ``sessions/`` and one on the list-epoch
    doorbell plus an in-process tuple check: zero SQLite statements, zero
    ``scandir``, zero writes. New/deleted directories (``sessions/`` mtime moved)
    reconcile via a names-only diff before querying; marker/title edits on
    candidates are caught by per-candidate ``dir_mtime_ns`` checks.
    """
    from local_operator.session.errors import SessionStoreUnavailable

    config_dir_str = str(config_dir)
    sessions_dir_str = os.path.join(config_dir_str, "sessions")
    try:
        root_st = os.stat(sessions_dir_str)
    except FileNotFoundError:
        return False
    except OSError as error:
        if strict:
            raise SessionStoreUnavailable(resume._store_error_detail(error)) from error
        return False

    if strict:
        # ``os.stat`` succeeds on a chmod-000 directory; only opening proves read access.
        try:
            with os.scandir(sessions_dir_str):
                pass
        except FileNotFoundError:
            return False
        except OSError as error:
            raise SessionStoreUnavailable(resume._store_error_detail(error)) from error

    root_stamp = f"{root_st.st_mtime_ns}:{root_st.st_ino}"
    epoch_stamp = _epoch_stamp(config_dir)

    sync_lock = _lock_for(_SYNC_LOCKS, config_dir_str)
    _acquire_cancellable(sync_lock, cancel)
    try:
        side_path = _sidecar_path(config_dir).absolute()
        # Bare stores without ``<root>/run`` have no epoch doorbell, so small ones
        # still run their bounded ctime sweep below rather than short-circuiting.
        fast = _SYNC_FAST_OK.get(config_dir_str)
        if fast is not None and fast[0] == root_stamp and fast[1] == epoch_stamp:
            if epoch_stamp is not None or fast[2] > 256:
                return True

        stored_root: str | None = None
        stored_epoch: str | None = None
        meta_count = 0
        try:
            with closing(_open_ro(side_path)) as ro:
                stored_root = _read_sync_value(ro, "root_stamp")
                stored_epoch = _read_sync_value(ro, "list_epoch")
                meta_count = int(
                    ro.execute("SELECT COUNT(*) FROM session_meta").fetchone()[0]
                )
        except FileNotFoundError:
            pass
        except sqlite3.OperationalError as error:
            if "unable to open database file" not in str(error).lower():
                raise SearchIndexUnavailable("sidecar unreadable") from error
        except sqlite3.Error as error:
            raise SearchIndexUnavailable("sidecar stamp read failed") from error

        cold = stored_root is None or meta_count == 0
        need_delta = cold or stored_root != root_stamp
        # Sweep dirty markers synchronously for all rows on small stores, and on
        # large stores for a bounded recent window (throttled) when the epoch
        # doorbell moved; background maintenance covers older inactive rows.
        do_sweep = False
        sweep_cap = 0
        if cold:
            do_sweep, sweep_cap = True, 100000
        elif meta_count <= 256:
            do_sweep, sweep_cap = True, 256
            need_delta = True
        elif epoch_stamp != stored_epoch:
            now_m = time.monotonic()
            if now_m - _EPOCH_LAST_FG_SWEEP.get(config_dir_str, 0.0) >= 2.0:
                _EPOCH_LAST_FG_SWEEP[config_dir_str] = now_m
                do_sweep, sweep_cap = True, 96
                need_delta = True

        if need_delta or do_sweep:
            names = _scan_dir_names(sessions_dir_str, strict)
            if names is None:
                return False
            # Re-stat root after scandir so a concurrent create during our scan
            # bumps root mtime past what we persist and triggers the next sync.
            try:
                root_st2 = os.stat(sessions_dir_str)
            except FileNotFoundError:
                return False
            root_stamp = f"{root_st2.st_mtime_ns}:{root_st2.st_ino}"

            write_lock = _lock_for(_SIDE_WRITE_LOCKS, config_dir_str)
            _acquire_cancellable(write_lock, cancel)
            try:
                try:
                    db = _open_sidecar(config_dir)
                except SearchIndexUnavailable:
                    raise
                except (sqlite3.Error, OSError) as error:
                    raise SearchIndexUnavailable("sidecar open failed") from error
                with closing(db):
                    _sync_delta_on_conn(
                        db,
                        config_dir,
                        config_dir_str,
                        sessions_dir_str,
                        root_stamp,
                        epoch_stamp,
                        names=names,
                        do_sweep=do_sweep,
                        sweep_cap=sweep_cap,
                        cold=cold,
                        strict=strict,
                        cancel=cancel,
                        skipped=skipped,
                    )
            finally:
                write_lock.release()

        # meta_count was read above (0 when cold; refresh from conn when needed).
        try:
            with closing(_open_ro(side_path)) as _mc_ro:
                mc_now = int(_mc_ro.execute("SELECT COUNT(*) FROM session_meta").fetchone()[0])
        except sqlite3.Error:
            mc_now = 0
        _SYNC_FAST_OK[config_dir_str] = (root_stamp, epoch_stamp, mc_now)
        return True
    finally:
        sync_lock.release()


def _open_light_writer(config_dir: Path) -> sqlite3.Connection:
    """Open an existing sidecar for writes without running DDL/PRAGMA setup."""

    path = _sidecar_path(config_dir).absolute()
    db = sqlite3.connect(str(path), timeout=0.08)
    db.execute("PRAGMA synchronous=NORMAL")
    return db


def _sync_delta_on_conn(
    db: sqlite3.Connection,
    config_dir: Path,
    config_dir_str: str,
    sessions_dir_str: str,
    root_stamp: str,
    epoch_stamp: str | None,
    *,
    names: set[str],
    do_sweep: bool,
    sweep_cap: int,
    cold: bool,
    strict: bool,
    cancel: threading.Event | None,
    skipped: list[str] | None,
) -> bool:
    known = {
        str(sid): (int(mt), int(ino))
        for sid, mt, ino in db.execute(
            "SELECT sid,dir_ctime_ns,dir_ino FROM session_meta"
        )
    }
    added = sorted(names - set(known))
    deleted = sorted(set(known) - names)
    added_set = set(added)

    sweep_targets: list[str] = []
    if do_sweep:
        existing = sorted(names - added_set)
        if sweep_cap >= len(existing):
            sweep_targets = existing
        else:
            recent = [
                str(r[0])
                for r in db.execute(
                    "SELECT sid FROM session_meta ORDER BY mtime DESC LIMIT ?",
                    (sweep_cap,),
                )
            ]
            rset = set(recent)
            sweep_targets = [s for s in existing if s in rset]

    dirty_existing: list[tuple[str, os.stat_result]] = []
    for idx, sid in enumerate(sweep_targets):
        if idx % 32 == 0:
            _check_cancel(cancel)
        try:
            st = os.stat(f"{sessions_dir_str}/{sid}")
        except OSError:
            continue
        if known.get(sid) != (st.st_ctime_ns, st.st_ino):
            dirty_existing.append((sid, st))

    covered_map: dict[str, tuple[str, str | None, int, str]] = {}
    if cold and len(added) > 256:
        probe = _BodySource(config_dir)
        try:
            for s_id, p_str, codec, size, mtime, ident in probe.query(
                "SELECT sid, path, codec, size, mtime, identity FROM sources"
            ):
                try:
                    nm, cd, sz, _mt, idt = deep_search._read_stamp(
                        str(p_str), codec, int(size), mtime, str(ident)
                    )
                except (sqlite3.Error, ValueError, TypeError):
                    continue
                covered_map[str(s_id)] = (nm, cd, sz, idt)
        finally:
            probe.close()

    def build_one(sid: str, dir_st: os.stat_result) -> _MetaRow | None:
        try:
            rec = _build_record(
                sessions_dir_str, sid, dir_st, covered_stamps=covered_map
            )
        except Exception as error:  # noqa: BLE001 — one bad row costs only itself
            from local_operator.session.errors import SessionStoreUnavailable as _SSU

            if isinstance(error, _SSU):
                raise
            logger.debug("search index: skipping unreadable session %s", sid, exc_info=True)
            if skipped is not None and sid not in skipped:
                skipped.append(sid)
            return None
        return rec

    built: list[_MetaRow] = []
    for sid in added:
        _check_cancel(cancel)
        try:
            dir_st = os.stat(f"{sessions_dir_str}/{sid}")
        except OSError:
            continue
        rec = build_one(sid, dir_st)
        if rec is not None:
            built.append(rec)

    for idx, (sid, dir_st) in enumerate(dirty_existing):
        if idx % 16 == 0:
            _check_cancel(cancel)
        rec = build_one(sid, dir_st)
        if rec is not None:
            built.append(rec)

    already_full_body = _read_sync_value(db, "body_full_scheduled") == "1"
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            _delete_meta_sids(db, deleted)
            _upsert_meta_rows(db, built)
            db.execute(
                "INSERT OR REPLACE INTO sync_state(key,value) VALUES ('root_stamp',?)",
                (root_stamp,),
            )
            if epoch_stamp is not None:
                db.execute(
                    "INSERT OR REPLACE INTO sync_state(key,value) VALUES ('list_epoch',?)",
                    (epoch_stamp,),
                )
            else:
                db.execute("DELETE FROM sync_state WHERE key='list_epoch'")
            if not already_full_body:
                db.execute(
                    "INSERT OR REPLACE INTO sync_state(key,value) "
                    "VALUES ('body_full_scheduled','1')"
                )
    except sqlite3.Error as error:
        raise SearchIndexUnavailable("sidecar delta write failed") from error

    _ROOT_NAMES_OK[config_dir_str] = (root_stamp, frozenset(names))
    _write_names_file(db, config_dir, force=False)

    # Freshly discovered sessions: index their journals into `terms` NOW so the
    # first search (no sleep, no drain) finds later turns as well as openers.
    # Small batches (normal new-chat activity, tests, small stores) index in
    # full synchronously; a one-time bulk import indexes the 64 most recent
    # synchronously and streams the rest through deep_search's one worker.
    added_sources: dict[str, Any] = {}
    recent_sources: dict[str, Any] = {}
    ordered_built = sorted(built, key=lambda r: (-r.mtime, r.sid))
    for idx, rec in enumerate(ordered_built):
        src = rec.source(sessions_dir_str)
        if rec.visible and src is not None:
            if len(added) <= 200 or rec.sid in added_set and len(added_sources) < 64:
                if rec.sid in added_set:
                    added_sources[rec.sid] = src
                elif idx < 64:
                    recent_sources[rec.sid] = src
            elif rec.sid in added_set:
                recent_sources[rec.sid] = src
    sync_now = dict(added_sources)
    for sid_s, s in recent_sources.items():
        if sid_s not in sync_now and len(sync_now) < 64:
            sync_now[sid_s] = s
    deep_search.index_sources_now(config_dir, sync_now)

    if not already_full_body:
        # Queue every remaining visible session's source once so `deep_search`
        # converges full coverage in the background (already-indexed ones skip
        # by manifest equality). Then run the reclamation pass for `deleted`.
        to_schedule: dict[str, Any] = {}
        for r in db.execute(
            "SELECT sid,tr_name,tr_codec,tr_dev,tr_ino,tr_size,tr_mtime_ns "
            "FROM session_meta WHERE visible=1 AND tr_name != ''"
        ):
            to_schedule[str(r[0])] = (
                Path(f"{sessions_dir_str}/{r[0]}/{r[1]}"),
                r[2],
                (int(r[3]), int(r[4]), int(r[5]), int(r[6])),
            )
        deep_search.schedule_index(config_dir, to_schedule)
    elif deleted:
        deep_search.schedule_index(config_dir, {})
    return True


# Spawn-on-demand single daemon maintenance worker: coalesces per-root work,
# updates recency/transcript stamps with narrow column UPDATEs (never rewriting
# FTS for appends), and is drainable via drain().
_MAINT_LOCK = threading.Lock()
_MAINT_PENDING: dict[str, None] = {}
_MAINT_WORKER: threading.Thread | None = None
_LAST_MAINT_SCHEDULE: dict[str, float] = {}
_LAST_BODY_SCHED: dict[str, float] = {}


def maybe_schedule_maintenance(config_dir: Path, *, min_interval_s: float = 5.0) -> None:
    key = str(config_dir)
    now = time.monotonic()
    with _MAINT_LOCK:
        last = _LAST_MAINT_SCHEDULE.get(key, 0.0)
        if now - last < min_interval_s:
            return
        _LAST_MAINT_SCHEDULE[key] = now
    schedule_maintenance(config_dir)


def schedule_maintenance(config_dir: Path) -> None:
    global _MAINT_WORKER
    root_str = str(config_dir)
    with _MAINT_LOCK:
        _MAINT_PENDING[root_str] = None
        if _MAINT_WORKER is None:
            t = threading.Thread(
                target=_maintain_run, name="chat-search-store-maint", daemon=True
            )
            try:
                t.start()
            except RuntimeError:
                return
            _MAINT_WORKER = t


def _maintain_run() -> None:
    global _MAINT_WORKER
    while True:
        with _MAINT_LOCK:
            if not _MAINT_PENDING:
                _MAINT_WORKER = None
                return
            root_str = next(iter(_MAINT_PENDING))
            _MAINT_PENDING.pop(root_str, None)
        try:
            _maintain_root(root_str)
        except Exception:  # noqa: BLE001 — worker must never strand on one bad pass
            logger.debug("search maintenance worker pass failed", exc_info=True)


def _maintain_root(root_str: str) -> None:
    root = Path(root_str)
    sessions_root = os.path.join(root_str, "sessions")
    try:
        _sync_structural(root, strict=False, cancel=None, skipped=None)
    except Exception:  # noqa: BLE001
        pass

    # Off-thread bounded marker/recency sweep over a rotating window of dirs so
    # even non-candidate marker edits on large stores converge without foreground cost.
    side_path = _sidecar_path(root).absolute()
    try:
        with closing(_open_ro(side_path)) as ro:
            rows = ro.execute(
                "SELECT sid,tr_name,tr_codec,tr_dev,tr_ino,tr_size,tr_mtime_ns,"
                "dir_mtime_ns FROM session_meta ORDER BY mtime DESC LIMIT 256"
            ).fetchall()
    except (OSError, sqlite3.Error):
        return

    rebuilt: list[_MetaRow] = []
    narrow_updates: list[tuple[float, int, int, str, int, str]] = []
    sources: dict[str, Any] = {}
    for sid, tr_name, tr_codec, tr_dev, tr_ino, tr_size, tr_mtime_ns, dir_mt in rows:
        dir_str = f"{sessions_root}/{sid}"
        try:
            dir_st = os.stat(dir_str)
        except OSError:
            continue
        if dir_st.st_mtime_ns != dir_mt or dir_st.st_ino:
            if dir_st.st_mtime_ns != dir_mt:
                try:
                    rec = _build_record(sessions_root, sid, dir_st)
                except Exception:  # noqa: BLE001
                    continue
                if rec is not None:
                    rebuilt.append(rec)
                    if rec.visible and rec.tr_name:
                        # only schedule body for genuinely new/unindexed sources below
                        pass
                continue
        cur_name, cur_codec, info = _transcript_stat(dir_str)
        if info is None:
            continue
        if (
            cur_name != tr_name
            or info.st_dev != tr_dev
            or info.st_ino != tr_ino
            or info.st_size < tr_size
        ):
            # Transcript file replaced/compacted: head digest may differ; rebuild once.
            try:
                rec = _build_record(sessions_root, sid, dir_st)
            except Exception:  # noqa: BLE001
                continue
            if rec is not None:
                rebuilt.append(rec)
            continue
        if info.st_size != tr_size:
            narrow_updates.append(
                (
                    max(float(tr_mtime_ns) / 1e9, info.st_mtime),
                    info.st_size,
                    info.st_mtime_ns,
                    sid,
                    int(tr_size),
                    str(tr_name),
                )
            )

    # Body indexing only for transcripts missing from deep_search's ``sources``
    # (new sessions not yet indexed), on a >=30s cadence for active appends.
    now_m = time.monotonic()
    sched_sources: dict[str, Any] = {}
    try:
        body_path = deep_search._index_path(root)
        if body_path.exists():
            bdb = _open_ro(body_path.absolute(), timeout_s=0.05)
            try:
                indexed = {
                    str(r[0]): (int(r[1]), int(r[2]))
                    for r in bdb.execute("SELECT sid, size, mtime FROM sources")
                }
            except sqlite3.Error:
                indexed = {}
            finally:
                bdb.close()
        else:
            indexed = {}
    except Exception:  # noqa: BLE001
        indexed = {}
    for sid, tr_name, tr_codec, tr_dev, tr_ino, tr_size, tr_mtime_ns, _dm in rows:
        if not tr_name:
            continue
        prev = indexed.get(sid)
        if prev is None or prev[0] < tr_size:
            sources[sid] = (
                Path(f"{sessions_root}/{sid}/{tr_name}"),
                tr_codec,
                (int(tr_dev), int(tr_ino), int(tr_size), int(tr_mtime_ns)),
            )
    if sources and (now_m - _LAST_BODY_SCHED.get(root_str, 0.0) >= 30.0 or not indexed):
        _LAST_BODY_SCHED[root_str] = now_m
        sched_sources = sources

    if rebuilt or narrow_updates:
        write_lock = _lock_for(_SIDE_WRITE_LOCKS, root_str)
        if write_lock.acquire(timeout=0.2):
            try:
                with closing(_open_light_writer(root)) as db:
                    with db:
                        db.execute("BEGIN IMMEDIATE")
                        if rebuilt:
                            _upsert_meta_rows(db, rebuilt)
                        for mt, size, mtns, sid, _old_size, _tn in narrow_updates:
                            db.execute(
                                "UPDATE session_meta SET mtime=?, tr_size=?, tr_mtime_ns=? "
                                "WHERE sid=? AND tr_size <= ?",
                                (mt, size, mtns, sid, size),
                            )
            except (sqlite3.Error, OSError):
                pass
            finally:
                write_lock.release()
    if sched_sources:
        deep_search.schedule_index(root, sched_sources)


def drain() -> None:
    """Drain sidecar maintenance AND ``deep_search`` body indexing (tests/CLI)."""
    while True:
        with _MAINT_LOCK:
            worker = _MAINT_WORKER
        if worker is None:
            break
        worker.join()
    deep_search.drain()


# ---------------------------------------------------------------------------
# FTS retrieval, deterministic scoring, candidate verification
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _Evidence:
    # Term coverage uses integer bitmasks (bit i = query term index i). Integer
    # bit ops replace ~12 set allocations per candidate during preliminary
    # ranking of hundreds of candidates.
    title_m: int = 0
    names_m: int = 0
    head_m: int = 0
    body_m: int = 0
    term_msgs: dict[int, int] = field(default_factory=dict)
    best_pos: dict[int, int] = field(default_factory=dict)
    cooccur_m: bool = False
    cooccur_msgs: int = 0
    phrase: bool = False
    phrase_msgs: int = 0
    head_phrase: bool = False
    pt_m: int = 0  # title prefix terms
    pb_m: int = 0  # body prefix terms
    rt_m: int = 0  # title related/alias terms
    rb_m: int = 0  # body related/alias terms
    typo_m: int = 0


def _lev_dist(a: str, b: str, max_d: int = 2) -> int:
    """Bounded Levenshtein with row-min early exit; returns max_d+1 when farther."""
    if abs(len(a) - len(b)) > max_d:
        return max_d + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        lo = max(1, i - max_d)
        hi = min(len(b), i + max_d)
        if lo > 1:
            cur.extend([max_d + 1] * (lo - 1))
        for j in range(lo, hi + 1):
            cost = 0 if ca == b[j - 1] else 1
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + cost))
        if hi < len(b):
            cur.extend([max_d + 1] * (len(b) - hi))
        if min(cur) > max_d:
            return max_d + 1
        prev = cur
    return prev[len(b)]


def _is_typo_of(term: str, word: str) -> bool:
    from local_operator.session.search_relevance import _edit

    if term == word:
        return False
    if _edit(term, word) > 0:
        return True
    return len(term) >= 6 and len(word) >= 6 and _lev_dist(term, word, 2) <= 2


_RO_POOL_LOCK = threading.Lock()
_RO_POOL: list[tuple[str, sqlite3.Connection]] = []  # bounded global idle pool (max 8)
_RO_POOL_MAX = 4


def _pool_release(key: str, db: sqlite3.Connection | None, healthy: bool = True) -> None:
    if db is None:
        return
    with _RO_POOL_LOCK:
        if healthy and len(_RO_POOL) < _RO_POOL_MAX:
            _RO_POOL.append((key, db))
            return
    try:
        db.close()
    except sqlite3.Error:
        pass


def _pool_checkout(key: str, path: Path, timeout_s: float = 0.05) -> sqlite3.Connection:
    """Borrow an idle ``mode=ro`` connection (or open one) from a bounded pool.

    Avoids paying 3 SQLite open + WAL-shm lock round-trips per keystroke without
    keeping per-thread connections alive forever on short-lived executor
    threads (which would accumulate open FDs across tests/sessions). Bounded at
    8 idle connections process-wide, returned via ``_pool_release``.
    """
    with _RO_POOL_LOCK:
        for idx, (k, db) in enumerate(_RO_POOL):
            if k == key:
                _RO_POOL.pop(idx)
                try:
                    db.execute("PRAGMA schema_version").fetchone()
                    return db
                except sqlite3.Error:
                    try:
                        db.close()
                    except sqlite3.Error:
                        pass
                break
    return _open_ro(path, timeout_s=timeout_s)


def _cached_ro(key: str, path: Path, timeout_s: float = 0.05) -> sqlite3.Connection:
    return _pool_checkout(key, path, timeout_s=timeout_s)


def _drop_cached_ro(key: str, db: sqlite3.Connection | None = None) -> None:
    # Drop without recycling (unhealthy or caller-owned close).
    if db is not None:
        _pool_release(key, db, healthy=False)


class _BodySource:
    """Read-only handle to ``topics-v2.sqlite3`` that degrades cleanly on error."""

    def __init__(self, config_dir: Path) -> None:
        self._key = f"body:{config_dir}"
        self.db: sqlite3.Connection | None = None
        path = deep_search._index_path(config_dir).absolute()
        try:
            if _private_file(path):
                self.db = _cached_ro(self._key, path, timeout_s=0.025)
        except (OSError, sqlite3.Error):
            self.db = None

    def query(
        self, sql: str, params: tuple[Any, ...] = ()
    ) -> list[tuple[Any, ...]]:
        if self.db is None:
            return []
        try:
            return self.db.execute(sql, params).fetchall()
        except sqlite3.Error:
            bad, self.db = self.db, None
            _pool_release(self._key, bad, healthy=False)
            return []

    def close(self) -> None:
        _pool_release(self._key, self.db, healthy=self.db is not None)
        self.db = None


def _ev(ev_map: dict[str, _Evidence], sid: str) -> _Evidence:
    got = ev_map.get(sid)
    if got is None:
        got = _Evidence()
        ev_map[sid] = got
    return got


def _body_sids(body: _BodySource, match_expr: str, rowid_cap: int) -> dict[str, int]:
    """Bounded rowid-only FTS5 subquery -> per-sid matched message counts.

    NO SQL ``GROUP BY`` (forces a temp B-tree over thousands of rowids). Used for
    boolean co-occurrence and phrase signals on multi-term queries.
    """
    if body.db is None:
        return {}
    rows = body.query(
        "SELECT docs.sid FROM docs WHERE docs.rowid IN ("
        "SELECT rowid FROM terms WHERE terms MATCH ? LIMIT ?)",
        (match_expr, rowid_cap),
    )
    counts: dict[str, int] = {}
    for (sid,) in rows:
        s = str(sid)
        counts[s] = counts.get(s, 0) + 1
    return counts


def _body_positions(
    body: _BodySource, match_expr: str, rowid_cap: int, *, ranked: bool
) -> dict[str, tuple[int, int]]:
    """BM25 top-K ``rowid`` subquery -> ``sid -> (best_pos, matched_rows)``.

    Returns ONLY ``rowid`` from the FTS5 query (the fast shape; adding ``bm25``
    to SELECT or ``GROUP BY docs.sid`` flips SQLite into 50-200 ms plans).
    ``docs`` is a rowid-PK table so ``docs.rowid IN (...)`` resolves ``sid`` via
    one Bloom/PK pass. ``best_pos`` is the index of the session's highest-ranked
    message in the ``bm25(terms, 5.0, 1.0)`` order — normalized BM25 quality with
    prompt (5) > response (1) and length normalization baked in, so a short
    focused prompt match outranks scattered mentions in a long noisy log.

    For 2-char tokens (``ui``), ``ORDER BY bm25`` scores tens of thousands of
    postings (~22 ms CPU), so those use an unranked bounded probe and a neutral
    position constant — their ranking is carried by title/id/head evidence.
    """
    if body.db is None:
        return {}
    sql = (
        "SELECT rowid FROM terms WHERE terms MATCH ? "
        "ORDER BY bm25(terms, 5.0, 1.0) LIMIT ?"
        if ranked
        else "SELECT rowid FROM terms WHERE terms MATCH ? LIMIT ?"
    )
    rids = [int(r[0]) for r in body.query(sql, (match_expr, rowid_cap))]
    if not rids:
        return {}
    # SQLITE_MAX_VARIABLE_NUMBER is 32766 on this SQLite; keep chunks <= 900.
    rowid_to_sid: dict[int, str] = {}
    for start in range(0, len(rids), 900):
        chunk = rids[start : start + 900]
        marks = ",".join("?" for _ in chunk)
        for rid, sid in body.query(
            f"SELECT rowid, sid FROM docs WHERE rowid IN ({marks})", tuple(chunk)
        ):
            rowid_to_sid[int(rid)] = str(sid)
    out: dict[str, tuple[int, int]] = {}
    for pos, rid in enumerate(rids):
        sid = rowid_to_sid.get(rid)
        if sid is None:
            continue
        cur = out.get(sid)
        if cur is None:
            out[sid] = (pos if ranked else 40, 1)
        else:
            out[sid] = (cur[0], cur[1] + 1)
    return out


def _retrieve(
    ro: sqlite3.Connection,
    body: _BodySource,
    config_dir: Path,
    query: str,
    terms_q: list[str],
    needle_l: str,
    limit: int | None,
    cancel: threading.Event | None,
    ev_map: dict[str, _Evidence],
) -> None:
    n_terms = len(terms_q)
    full_mask = (1 << n_terms) - 1 if n_terms else 0

    all_rids: set[int] = set()
    side_sets: list[tuple[tuple[Any, ...], list[int]]] = []

    def side_pass(sql: str, params: tuple[Any, ...], tag: tuple[Any, ...]) -> None:
        rids = [int(r[0]) for r in ro.execute(sql, params).fetchall()]
        if rids:
            all_rids.update(rids)
            side_sets.append((tag, rids))

    # --- Phase A: exact / inflection / name-id / opening digest / title prefix ---
    if needle_l:
        side_pass(
            "SELECT rowid FROM session_meta "
            "WHERE instr(haystack_fold, ?) > 0 OR instr(sid_fold, ?) > 0 LIMIT 1500",
            (needle_l, needle_l),
            ("nameid",),
        )

    groups: list[str] = []
    if terms_q:
        groups = [_forms_group(t) for t in terms_q]
        for i, group in enumerate(groups[:6]):
            side_pass(
                "SELECT rowid FROM title_terms WHERE title_terms MATCH ? LIMIT 300",
                (f"title : {group}",),
                ("title", i),
            )
            side_pass(
                "SELECT rowid FROM title_terms WHERE title_terms MATCH ? LIMIT 200",
                (f"names : {group}",),
                ("names", i),
            )
        for i, group in enumerate(groups):
            side_pass(
                "SELECT rowid FROM session_head WHERE session_head MATCH ? LIMIT 500",
                (group,),
                ("head", i),
            )
        if 1 < n_terms <= 6:
            side_pass(
                "SELECT rowid FROM session_head WHERE session_head MATCH ? LIMIT 200",
                ('"' + " ".join(_tok(t) for t in terms_q) + '"',),
                ("head_phrase",),
            )
        # Title prefix (len>=3): cheap on small sidecar FTS, gives 'hyp'/'hyperpl'.
        for i, t in enumerate(terms_q[:_MAX_AUX_TERMS]):
            if len(t) >= 3:
                side_pass(
                    "SELECT rowid FROM title_terms WHERE title_terms MATCH ? LIMIT 150",
                    (f"title : ({_q(_tok(t))}*)",),
                    ("ptitle", i),
                )
        # Title concept aliases: tiny FTS5 pass, always available at soft tier.
        for i, t in enumerate(terms_q[:_MAX_AUX_TERMS]):
            expr = _alias_expr(t)
            if expr is not None:
                side_pass(
                    "SELECT rowid FROM title_terms WHERE title_terms MATCH ? LIMIT 100",
                    (expr,),
                    ("rtitle", i),
                )

    _apply_side_tags(ro, side_sets, all_rids, ev_map, n_terms)

    # Full-journal literal retrieval from reused topics-v2 terms (NO bm25() in SQL
    # and NO GROUP BY — measured 0.3-2.5 ms CPU per term vs 25 ms with bm25).
    if body.db is not None and terms_q:
        for i, (t, group) in enumerate(zip(terms_q, groups)):
            ranked = len(t) >= 3
            for sid, (pos, cnt) in _body_positions(
                body, group, 1200, ranked=ranked
            ).items():
                e = _ev(ev_map, sid)
                e.body_m |= 1 << i
                e.best_pos[i] = pos
                e.term_msgs[i] = e.term_msgs.get(i, 0) + cnt

        if n_terms > 1:
            all_and = " AND ".join(groups)
            for sid, cnt in _body_sids(body, all_and, 1200).items():
                e = _ev(ev_map, sid)
                e.cooccur_m = True
                e.cooccur_msgs += cnt
                e.body_m |= full_mask
                for k in range(n_terms):
                    e.best_pos.setdefault(k, 50)
            if n_terms <= 6:
                phrase_q = '"' + " ".join(_tok(t) for t in terms_q) + '"'
                for sid, cnt in _body_sids(body, phrase_q, 600).items():
                    e = _ev(ev_map, sid)
                    e.phrase = True
                    e.phrase_msgs += cnt
                    e.body_m |= full_mask
                    for k in range(n_terms):
                        e.best_pos.setdefault(k, 45)

    # --- Phase B: bounded soft broadening ONLY when literal recall is scarce ---
    strong = 0
    for e in ev_map.values():
        lit = e.title_m | e.names_m | e.body_m | e.head_m
        if n_terms == 1 and (lit & 1):
            strong += 1
        elif n_terms > 1 and (lit & full_mask) == full_mask:
            strong += 1
    min_full_need = min(30, max(8, (limit // 4) if limit else 16))

    if terms_q and strong < min_full_need:
        _check_cancel(cancel)
        all_rids2: set[int] = set()
        side_sets2: list[tuple[tuple[Any, ...], list[int]]] = []
        short_q = len(needle_l) <= 3
        if body.db is not None:
            for i, t in enumerate(terms_q[:_MAX_AUX_TERMS]):
                if len(t) >= 3 and not short_q:
                    pexpr = f"{_q(_tok(t))}*"
                    for sid in _body_sids(body, pexpr, 300):
                        _ev(ev_map, sid).pb_m |= 1 << i
                if not short_q:
                    expr = _alias_expr(t)
                    if expr is not None:
                        for sid in _body_sids(body, expr, 250):
                            _ev(ev_map, sid).rb_m |= 1 << i

        # Deterministic title typo fallback via trigram FTS5 (only for >=4-char
        # terms whose title literal recall was sparse).
        for i, t in enumerate(terms_q[:3]):
            if len(t) < 4 or len(needle_l) <= 3:
                continue
            clean = "".join(ch for ch in t.lower() if ch.isalnum())
            if len(clean) < 4:
                continue
            # Trigram case-insensitive OR probes ranked by bm25(title_trigram):
            # phrases break on the very typo, unranked LIMIT truncates by rowid,
            # whereas bm25 on 3k short titles costs <1 ms and puts titles matching
            # the most trigrams (our typo target) first regardless of rowid.
            n_c = len(clean)
            max_step = max(1, (n_c - 3) // 8)
            starts = list(range(0, max(1, n_c - 2), max_step))
            if n_c >= 3 and (n_c - 3) not in starts:
                starts.append(n_c - 3)
            probes = list(dict.fromkeys(clean[k : k + 3] for k in starts))[:10]
            probes = [p for p in probes if len(p) == 3]
            if not probes:
                continue
            try:
                t_rows = ro.execute(
                    "SELECT rowid FROM title_trigram WHERE title_trigram MATCH ? "
                    "ORDER BY bm25(title_trigram) LIMIT 160",
                    (" OR ".join(_q(p) for p in probes),),
                ).fetchall()
            except sqlite3.Error:
                continue
            rids = [int(r[0]) for r in t_rows]
            all_rids2.update(rids)
            side_sets2.append((("typo", i, clean), rids))
        if all_rids2:
            r2s: dict[int, tuple[str, str]] = {}
            rid_list = sorted(all_rids2)
            for st in range(0, len(rid_list), 500):
                ch = rid_list[st : st + 500]
                marks = ",".join("?" for _ in ch)
                for rid, sid, name in ro.execute(
                    f"SELECT rowid,sid,name FROM session_meta WHERE rowid IN ({marks})", ch
                ).fetchall():
                    r2s[int(rid)] = (str(sid), str(name))
            for tag, rids in side_sets2:
                idx, clean = int(tag[1]), str(tag[2])
                for rid in rids:
                    got = r2s.get(rid)
                    if got is None:
                        continue
                    sid, name = got
                    if needle_l and needle_l in name.lower():
                        continue
                    if any(_is_typo_of(clean, w) for w in topic_words(name)):
                        _ev(ev_map, sid).typo_m |= 1 << idx


def _apply_side_tags(
    ro: sqlite3.Connection,
    side_sets: list[tuple[tuple[Any, ...], list[int]]],
    all_rids: set[int],
    ev_map: dict[str, _Evidence],
    n_terms: int,
) -> None:
    rid_list = sorted(all_rids)
    r2s: dict[int, str] = {}
    for start in range(0, len(rid_list), 500):
        chunk = rid_list[start : start + 500]
        marks = ",".join("?" for _ in chunk)
        for rid, sid in ro.execute(
            f"SELECT rowid,sid FROM session_meta WHERE rowid IN ({marks})", chunk
        ).fetchall():
            r2s[int(rid)] = str(sid)
    full_mask = (1 << n_terms) - 1 if n_terms else 0
    for tag, rids in side_sets:
        kind = tag[0]
        if kind == "nameid":
            for rid in rids:
                sid = r2s.get(rid)
                if sid is not None:
                    _ev(ev_map, sid)
            continue
        if kind == "head_phrase":
            for rid in rids:
                sid = r2s.get(rid)
                if sid is not None:
                    e = _ev(ev_map, sid)
                    e.head_phrase = True
                    e.head_m |= full_mask
            continue
        idx = int(tag[1])
        bit = 1 << idx
        for rid in rids:
            sid = r2s.get(rid)
            if sid is None:
                continue
            e = _ev(ev_map, sid)
            if kind == "title":
                e.title_m |= bit
            elif kind == "names":
                e.names_m |= bit
            elif kind == "head":
                e.head_m |= bit
            elif kind == "ptitle":
                e.pt_m |= bit
            elif kind == "rtitle":
                e.rt_m |= bit


@lru_cache(maxsize=4096)
def _alias_expr(term: str) -> str | None:
    """Secondary concept-alias FTS5 group from ``_RELATED`` (distinct from base).

    Strictly secondary recall: callers route these matches into ``rt_m``/``rb_m``
    soft-tier masks so an exact literal ``MFA`` match always outranks ``totp``.
    """
    base_toks = {_tok(term)}
    alias_toks: set[str] = set()
    for key in {term, *word_forms(term)}:
        for alias in _RELATED.get(key, ()):
            tok = _tok(alias)
            if tok not in base_toks:
                alias_toks.add(tok)
    if not alias_toks:
        return None
    chosen = sorted(alias_toks)[:6]
    return "(" + " OR ".join(_q(tok) for tok in chosen) + ")"


def _rrf_score(best_pos: dict[int, int], mask: int) -> float:
    """Sum of ``1/(20 + best_pos)`` over set bits of ``mask`` (bounded, pure)."""
    total = 0.0
    m = mask
    i = 0
    while m:
        if m & 1:
            total += 1.0 / (20.0 + best_pos.get(i, 70))
        m >>= 1
        i += 1
    return total


def _score_candidate(
    ev: _Evidence,
    hay_fold: str,
    sid_fold: str,
    sid: str,
    *,
    terms_q: list[str],
    needle_l: str,
    body_terms_valid: bool,
    head_valid: bool,
    row_mtime: float,
) -> tuple[tuple[Any, ...], int, bool] | None:
    """Pure ``(sort_key, wire_rank, body_match)`` over integer term bitmasks.

    Rank bands (wire ``rank`` in parentheses):
      0. exact name substring / whole-word title (RANK_NAME=0)
      1. exact id substring (RANK_ID=1)
      2. past-name or full literal body match (RANK_BODY=2), ordered by past-name
         priority then BM25-position RRF plus opening-digest/phrase/co-occurrence
         tie-break evidence (never raw message counts)
      3. partial body term coverage (>= half of terms) (RANK_BODY=2 or RANK_SOFT=3)
      4. prefix-only coverage (RANK_SOFT=3)
      5. concept-alias / typo coverage or residual partial (RANK_SOFT=3)
    Exact ties always break by recency (``mtime`` desc) then ``sid`` so order is
    deterministic and independent of typing order.
    """
    n_terms = len(terms_q)
    full_mask = (1 << n_terms) - 1 if n_terms else 0
    name_hit = bool(needle_l) and needle_l in hay_fold
    id_hit = bool(needle_l) and needle_l in sid_fold

    body_cov = ev.body_m if body_terms_valid else 0
    head_cov = ev.head_m if head_valid else 0
    body_all = body_cov | head_cov

    title_full = bool(n_terms) and (ev.title_m & full_mask) == full_mask
    names_full = bool(n_terms) and (ev.names_m & full_mask) == full_mask
    full_body = bool(n_terms) and (body_all & full_mask) == full_mask

    lit_all = ev.title_m | ev.names_m | body_all
    # Body-derived prefix/alias postings obey the same generation-validity gate
    # as body_m so a replaced/truncated journal's stale rows never sneak back in
    # through RANK_SOFT.
    pb_valid = ev.pb_m if body_terms_valid else 0
    rb_valid = ev.rb_m if body_terms_valid else 0
    prefix_cov = (ev.pt_m | pb_valid) & ~lit_all & full_mask
    related_cov = (ev.rt_m | rb_valid) & ~(lit_all | prefix_cov) & full_mask
    typo_cov = ev.typo_m & ~(lit_all | prefix_cov | related_cov) & full_mask

    prefix_all_cov = lit_all | prefix_cov
    soft_all_cov = prefix_all_cov | related_cov | typo_cov
    prefix_all = bool(n_terms) and (prefix_all_cov & full_mask) == full_mask
    covered_all = bool(n_terms) and (soft_all_cov & full_mask) == full_mask
    body_cov_count = body_all.bit_count()
    partial_min = max(1, (n_terms + 1) // 2)

    admitted = (
        name_hit
        or id_hit
        or title_full
        or names_full
        or full_body
        or prefix_all
        or covered_all
        or (bool(terms_q) and body_cov_count >= partial_min)
    )
    if not admitted:
        return None

    if name_hit or title_full:
        wire_rank = RANK_NAME
    elif id_hit:
        wire_rank = RANK_ID
    elif names_full or full_body:
        wire_rank = RANK_BODY
    elif body_cov_count >= partial_min:
        wire_rank = RANK_BODY if n_terms <= 2 else RANK_SOFT
    else:
        wire_rank = RANK_SOFT

    tail = (-row_mtime, sid)
    if name_hit:
        exact_whole = 0 if hay_fold == needle_l else 1
        prefix_start = 0 if hay_fold.startswith(needle_l) else 1
        band = (0, exact_whole, prefix_start, len(hay_fold), -int(title_full))
    elif title_full:
        in_order = int(needle_l in hay_fold) if needle_l else 0
        band = (1, -in_order)
    elif id_hit:
        band = (2,)
    elif names_full or full_body:
        # BM25-position RRF per covered term (topical quality, never verbosity)
        # plus modest head/opening, phrase and co-occurrence tie-break bonuses.
        strength = _rrf_score(ev.best_pos, body_all)
        head_bits = (ev.head_m & full_mask).bit_count()
        strength += (
            0.015 * head_bits
            + 0.02 * int(ev.phrase)
            + 0.01 * int(ev.cooccur_m)
            + 0.01 * int(ev.head_phrase)
        )
        band = (
            3,
            -int(names_full),
            -round(strength, 7),
            -int((ev.head_m & full_mask) == full_mask),
            -body_cov_count,
        )
    elif body_cov_count >= partial_min and not prefix_all:
        partial_rrf = _rrf_score(ev.best_pos, body_all)
        band = (4, -body_cov_count, -round(partial_rrf, 7), -int(ev.head_phrase))
    elif prefix_all:
        band = (5, -int(bool(ev.pt_m & prefix_cov)), -prefix_cov.bit_count(), -int(bool(ev.pb_m)))
    elif typo_cov and covered_all:
        band = (6, -typo_cov.bit_count())
    else:
        band = (
            7,
            -int(bool(ev.rt_m)),
            -(related_cov | typo_cov).bit_count(),
            -body_cov_count,
        )

    body_match = not (name_hit or id_hit)
    return (*band, *tail), wire_rank, body_match


_META_SELECT = (
    "SELECT rowid,sid,name,haystack_fold,sid_fold,past_names_json,mtime,origin,visible,forked,"
    "dir_ctime_ns,dir_mtime_ns,dir_ino,tr_name,tr_codec,tr_dev,tr_ino,tr_size,tr_mtime_ns "
    "FROM session_meta WHERE sid IN ("
)

_PRELIM_SELECT = (
    "SELECT sid,mtime,visible,haystack_fold,sid_fold FROM session_meta WHERE sid IN ("
)


def _fetch_prelim_rows(
    ro: sqlite3.Connection, sids: Sequence[str]
) -> dict[str, tuple[float, bool, str, str]]:
    """Narrow prelim columns only (5 cols, no JSON/digest blobs, no dataclasses)."""
    out: dict[str, tuple[float, bool, str, str]] = {}
    for start in range(0, len(sids), 500):
        chunk = list(sids[start : start + 500])
        marks = ",".join("?" for _ in chunk)
        for sid, mt, vis, hf, sf in ro.execute(_PRELIM_SELECT + marks + ")", chunk).fetchall():
            out[str(sid)] = (float(mt), bool(vis), str(hf), str(sf))
    return out


def _fetch_source_stamps(
    body: _BodySource, sids: Sequence[str]
) -> dict[str, tuple[str, str | None, int, str]]:
    """One batched ``sources`` read for a walk chunk -> ``(name, codec, size, identity)``."""
    out: dict[str, tuple[str, str | None, int, str]] = {}
    for start in range(0, len(sids), 500):
        chunk = list(sids[start : start + 500])
        marks = ",".join("?" for _ in chunk)
        for sid, p, codec, size, identity in body.query(
            f"SELECT sid,path,codec,size,identity FROM sources WHERE sid IN ({marks})", tuple(chunk)
        ):
            out[str(sid)] = (os.path.basename(str(p)), codec, int(size), str(identity))
    return out


def _fetch_meta_map(ro: sqlite3.Connection, sids: Sequence[str]) -> dict[str, _MetaRec]:
    out: dict[str, _MetaRec] = {}
    for start in range(0, len(sids), 500):
        chunk = list(sids[start : start + 500])
        marks = ",".join("?" for _ in chunk)
        for tup in ro.execute(_META_SELECT + marks + ")", chunk).fetchall():
            rec = _meta_from_db_tuple(tup)
            out[rec.sid] = rec
    return out


def _build_updates(sid: str, meta: _MetaRec, digest_fold: str | None = None) -> _MetaRow:
    return _MetaRow(
        sid=sid,
        name=meta.name,
        past_names=list(meta.past_names),
        mtime=meta.mtime,
        origin=meta.origin,
        visible=meta.visible,
        forked=meta.forked,
        dir_ctime_ns=meta.dir_ctime_ns,
        dir_mtime_ns=meta.dir_mtime_ns,
        dir_ino=meta.dir_ino,
        tr_name=meta.tr_name,
        tr_codec=meta.tr_codec,
        tr_dev=meta.tr_dev,
        tr_ino=meta.tr_ino,
        tr_size=meta.tr_size,
        tr_mtime_ns=meta.tr_mtime_ns,
        digest_fold=meta.digest_fold if digest_fold is None else digest_fold,
    )


def _verify_candidate(
    sid: str,
    ev: _Evidence,
    meta0: _MetaRec,
    *,
    sessions_dir_str: str,
    archived_ids: frozenset[str],
    include_archived: bool,
    terms_q: list[str],
    needle_l: str,
    src_stamp: tuple[str, str | None, int, str] | None = None,
    pending_upserts: dict[str, _MetaRow],
    schedule_sources: dict[str, Any],
) -> tuple[tuple[Any, ...], Any] | None:
    from local_operator.session.session_search import SessionMatch

    archived = sid in archived_ids
    if archived and not include_archived:
        return None
    dir_str = f"{sessions_dir_str}/{sid}"
    session_dir = Path(dir_str)
    try:
        dir_st = os.stat(dir_str)
    except OSError:
        return None
    if not stat.S_ISDIR(dir_st.st_mode):
        return None

    meta = meta0
    dir_dirty = dir_st.st_ctime_ns != meta0.dir_ctime_ns or dir_st.st_ino != meta0.dir_ino
    if dir_dirty:
        rec = _build_record(sessions_dir_str, sid, dir_st)
        if rec is None:
            return None
        pending_upserts[sid] = rec
        meta = _meta_rec_from_meta_row(rec, meta0.rowid)

    if not meta.visible:
        return None
    forked_now = meta.forked
    if meta.origin == resume.ORIGIN_FORK:
        # Mirrors ``resume._session_row``: a fork's inherited-title check can
        # raise on an unreadable sidecar even after a warm cache entry; letting
        # it propagate to the per-candidate guard puts it in ``skipped`` and
        # keeps it out of results and the names cache.
        forked_now = resume.wears_inherited_title(session_dir)
    meta.forked = forked_now
    meta.haystack_fold = meta.haystack.lower()

    body_terms_valid = False
    head_valid = True
    row_mtime = meta.mtime
    # Directory ``st_ctime_ns`` + ``st_ino`` unchanged proves no transcript entry
    # inside this session dir was atomically created/replaced/deleted since
    # ``session_meta`` was recorded, so ``meta.tr_*`` still names the live file.
    # That saves 1–3 ``os.stat`` calls per candidate on the warm verification walk.
    cur_name, cur_codec = meta.tr_name, meta.tr_codec
    cur_ident = f"{meta.tr_dev}:{meta.tr_ino}" if meta.tr_name else ""
    if meta.tr_name:
        if src_stamp is not None:
            body_terms_valid = (
                cur_name == src_stamp[0]
                and cur_codec == src_stamp[1]
                and src_stamp[3] == cur_ident
                and meta.tr_size >= src_stamp[2]
            )
        # Queue genuinely unindexed/appended/replaced generations for bounded
        # sync refresh after the walk so ``terms`` catches up.
        if (
            (src_stamp is None or not body_terms_valid or meta.tr_size > src_stamp[2])
            and len(schedule_sources) < 32
        ):
            schedule_sources[sid] = (
                Path(f"{dir_str}/{cur_name}"),
                cur_codec,
                (meta.tr_dev, meta.tr_ino, meta.tr_size, meta.tr_mtime_ns),
            )

    scored = _score_candidate(
        ev,
        meta.haystack_fold,
        meta.sid_fold,
        meta.sid,
        terms_q=terms_q,
        needle_l=needle_l,
        body_terms_valid=body_terms_valid,
        head_valid=head_valid,
        row_mtime=row_mtime,
    )
    if scored is None:
        return None
    key, wire_rank, body_match = scored
    row = SessionRow(
        meta.sid,
        row_mtime,
        meta.name,
        forked=meta.forked,
        archived=archived,
        temporary=False,
    )
    return key, SessionMatch(row, wire_rank, body_match)


def _persist_upserts(config_dir: Path, rows: Sequence[_MetaRow]) -> None:
    if not rows:
        return
    root_key = str(config_dir)
    lock = _lock_for(_SIDE_WRITE_LOCKS, root_key)
    if not lock.acquire(timeout=0.05):
        return
    try:
        try:
            with closing(_open_light_writer(config_dir)) as db:
                db.execute("BEGIN IMMEDIATE")
                try:
                    _upsert_meta_rows(db, rows)
                    db.commit()
                except BaseException:
                    db.rollback()
                    raise
        except (SearchIndexUnavailable, sqlite3.Error, OSError):
            logger.debug("search sidecar candidate upsert skipped", exc_info=True)
    finally:
        lock.release()


def search(
    config_dir: Path,
    query: str,
    *,
    limit: int | None = None,
    strict: bool = False,
    include_archived: bool = False,
    skipped: list[str] | None = None,
    cancel: threading.Event | None = None,
) -> list[Any]:
    """FTS5-first store search. Raises ``SearchIndexUnavailable`` for fallback.

    ``_Cancelled`` propagates internally and is converted into returning the
    hits verified so far (an aborted HTTP request never surfaces a 500).
    """

    if not query.strip() or (limit is not None and limit <= 0):
        return []
    needle_l = query.strip().lower()
    terms_q = list(query_terms(query))[:_MAX_TERMS]
    sessions_dir_str = os.path.join(str(config_dir), "sessions")
    verified: list[tuple[tuple[Any, ...], Any]] = []
    pending_upserts: dict[str, _MetaRow] = {}
    schedule_sources: dict[str, Any] = {}

    try:
        _check_cancel(cancel)
        ok = _sync_structural(
            config_dir, strict=strict, cancel=cancel, skipped=skipped
        )
        if not ok:
            return []
        archived_ids = _archived_ids(config_dir)
        side_path = _sidecar_path(config_dir).absolute()
        try:
            ro = _open_ro(side_path, timeout_s=0.05)
        except (OSError, sqlite3.Error) as error:
            raise SearchIndexUnavailable("sidecar ro open failed") from error
        body = _BodySource(config_dir)
        try:
            ev_map: dict[str, _Evidence] = {}
            try:
                _retrieve(
                    ro, body, config_dir, query, terms_q, needle_l, limit, cancel, ev_map
                )
                _check_cancel(cancel)

                # Archived rows cannot satisfy include_archived=False: filter
                # via memoized set (0 syscalls) BEFORE prelim sorting/walking.
                cand_sids = [
                    s for s in ev_map if include_archived or s not in archived_ids
                ]
                prelim_rows = _fetch_prelim_rows(ro, cand_sids)
                prelim: list[tuple[tuple[Any, ...], str]] = []
                for sid, (mt, vis, hf, sf) in prelim_rows.items():
                    # Hidden rows stay in prelim so a just-unhidden chat (marker
                    # removed since last sync) can win at its true prelim rank;
                    # _verify_candidate refreshes and confirms visibility.
                    sc = _score_candidate(
                        ev_map[sid],
                        hf,
                        sf,
                        sid,
                        terms_q=terms_q,
                        needle_l=needle_l,
                        body_terms_valid=True,
                        head_valid=True,
                        row_mtime=mt,
                    )
                    if sc is not None:
                        prelim.append((sc[0], sid))
                prelim.sort(key=lambda item: item[0])
            except _Cancelled:
                prelim = []
            except sqlite3.Error as error:
                raise SearchIndexUnavailable("sidecar query failed") from error

            meta_cache: dict[str, _MetaRec] = {}
            pool_cap = None if limit is None else max(limit * 4, 400)
            checked = 0
            pool_idx = 0
            n_prelim = len(prelim)
            while pool_idx < n_prelim:
                if limit is not None and len(verified) >= limit:
                    break
                if (
                    limit is not None
                    and pool_cap is not None
                    and checked >= pool_cap
                    and len(verified) >= limit // 2
                ):
                    break
                if checked >= max(pool_cap or 100000, limit * 16 if limit else 100000):
                    break

                chunk_end = min(n_prelim, pool_idx + 64)
                missing = [
                    prelim[k][1]
                    for k in range(pool_idx, chunk_end)
                    if prelim[k][1] not in meta_cache
                ]
                if missing:
                    try:
                        meta_cache.update(_fetch_meta_map(ro, missing))
                    except sqlite3.Error as error:
                        raise SearchIndexUnavailable("session_meta fetch failed") from error
                chunk_sids = [prelim[k][1] for k in range(pool_idx, chunk_end)]
                src_chunk = _fetch_source_stamps(body, chunk_sids)

                for k in range(pool_idx, chunk_end):
                    if checked % 16 == 0:
                        _check_cancel(cancel)
                    if limit is not None and len(verified) >= limit:
                        break
                    checked += 1
                    sid = prelim[k][1]
                    meta0 = meta_cache.get(sid)
                    if meta0 is None:
                        continue
                    try:
                        item = _verify_candidate(
                            sid,
                            ev_map[sid],
                            meta0,
                            sessions_dir_str=sessions_dir_str,
                            archived_ids=archived_ids,
                            include_archived=include_archived,
                            terms_q=terms_q,
                            needle_l=needle_l,
                            src_stamp=src_chunk.get(sid),
                            pending_upserts=pending_upserts,
                            schedule_sources=schedule_sources,
                        )
                    except Exception as error:  # noqa: BLE001 — one bad row costs only itself
                        from local_operator.session.errors import SessionStoreUnavailable as _SSU

                        if isinstance(error, _SSU):
                            raise
                        logger.debug("search candidate %s failed verification", sid, exc_info=True)
                        if skipped is not None and sid not in skipped:
                            skipped.append(sid)
                        continue
                    if item is not None:
                        verified.append(item)
                pool_idx = chunk_end

            verified.sort(key=lambda item: item[0])
        finally:
            body.close()
            _pool_release(f"side:{config_dir}", ro)
    except _Cancelled:
        pass

    verified.sort(key=lambda item: item[0])
    results = [m for _, m in verified]
    if limit is not None:
        results = results[:limit]

    # Persist marker/title refreshes and queue bounded body catch-up for the
    # sessions actually returned (never storms background indexing).
    if schedule_sources:
        deep_search.index_sources_now(config_dir, schedule_sources)
    _persist_upserts(config_dir, list(pending_upserts.values()))
    if skipped is not None or pending_upserts:
        try:
            wdb = _open_light_writer(config_dir)
            try:
                _write_names_file(wdb, config_dir, force=False, exclude=frozenset(skipped or ()))
            finally:
                wdb.close()
        except (sqlite3.Error, OSError, SearchIndexUnavailable):
            pass
    if not (cancel is not None and cancel.is_set()):
        maybe_schedule_maintenance(config_dir, min_interval_s=5.0)
    return results
