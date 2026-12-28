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
from local_operator.session import (
    _search_dirty,
    compression,
    deep_search,
    search_index,
    temporary,
)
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
_SCHEMA_VERSION = 5
_SIDECAR_NAME = "store-index-v1.sqlite3"
_HEAD_READ_BYTES = 32_768  # bounded head read; digest itself caps at DIGEST_CHARS
_MAX_TERMS = 8  # bound per-term SQL fan-out on long natural-language queries
_MAX_AUX_TERMS = 4  # prefix/alias per-term fan-out cap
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
    tr_mtime_ns INTEGER NOT NULL,
    title_mtime_ns INTEGER NOT NULL DEFAULT 0,
    title_ino INTEGER NOT NULL DEFAULT 0,
    head_dev INTEGER NOT NULL DEFAULT 0,
    head_ino INTEGER NOT NULL DEFAULT 0,
    head_size INTEGER NOT NULL DEFAULT 0,
    digest_fold TEXT NOT NULL DEFAULT ''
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
    title_mtime_ns: int = 0
    title_ino: int = 0
    head_fresh: bool = False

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


_ENVELOPE_RE = re.compile(r"<(operator-references|skill)\b[^>]*>.*?</\1>", re.DOTALL)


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
    force_digest: bool = False,
) -> _MetaRow | None:
    """Read one session directory's metadata row (``None`` if not a directory).

    ``head_fresh`` is True only when ``digest_fold`` was just computed from this
    session's current transcript head, so ``_upsert_meta_rows`` updates
    ``session_head`` and its ``head_*`` stamp columns together — never leaving a
    stale ``session_head`` row paired with a newer generation stamp.
    """
    if not stat.S_ISDIR(dir_st.st_mode):
        return None
    dir_str = f"{sessions_dir_str}/{sid}"
    session_dir = Path(dir_str)
    try:
        t_st = os.stat(f"{dir_str}/{resume.TITLE_SIDECAR_NAME}")
        t_mt, t_ino = t_st.st_mtime_ns, t_st.st_ino
    except OSError:
        t_mt, t_ino = 0, 0
    rec = _MetaRow(
        sid=sid,
        dir_ctime_ns=dir_st.st_ctime_ns,
        dir_mtime_ns=dir_st.st_mtime_ns,
        dir_ino=dir_st.st_ino,
        title_mtime_ns=t_mt,
        title_ino=t_ino,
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

    sidecar = resume.read_title_state(session_dir)
    rec.past_names = [n for n in sidecar.names if isinstance(n, str)] if sidecar is not None else []
    has_title = bool(sidecar is not None and sidecar.text)
    covered = False
    if not force_digest and covered_stamps is not None and rec.tr_name:
        sc = covered_stamps.get(sid)
        if (
            sc is not None
            and sc[0] == rec.tr_name
            and sc[1] == rec.tr_codec
            and sc[3] == f"{rec.tr_dev}:{rec.tr_ino}"
            and rec.tr_size >= sc[2]
        ):
            covered = True

    need_head = force_digest or not covered or not has_title
    digest, opener = ("", "")
    if need_head:
        digest, opener = _read_head_info(session_dir)
    if resume.session_name is not _ORIG_SESSION_NAME:
        rec.name = resume.session_name(session_dir)
    elif has_title:
        assert sidecar is not None
        rec.name = sidecar.text
    else:
        rec.name = opener
    rec.digest_fold = digest.lower() if need_head else ""
    rec.head_fresh = need_head
    rec.forked = bool(origin == resume.ORIGIN_FORK and resume.wears_inherited_title(session_dir))
    rec.visible = bool(origin_ok and not is_temp and not is_side_conv)
    return rec


# Single canonical column tuple shared by INSERT, UPDATE and SELECT hydration.
_SESSION_META_WRITE_COLS: tuple[str, ...] = (
    "sid",
    "name",
    "haystack_fold",
    "sid_fold",
    "past_names_json",
    "mtime",
    "origin",
    "visible",
    "forked",
    "dir_ctime_ns",
    "dir_mtime_ns",
    "dir_ino",
    "tr_name",
    "tr_codec",
    "tr_dev",
    "tr_ino",
    "tr_size",
    "tr_mtime_ns",
    "title_mtime_ns",
    "title_ino",
    "head_dev",
    "head_ino",
    "head_size",
    "digest_fold",
)
_META_COL_NAMES: tuple[str, ...] = ("rowid", *_SESSION_META_WRITE_COLS)
_META_COLS = ",".join(_META_COL_NAMES)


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
    title_mtime_ns: int = 0
    title_ino: int = 0
    head_dev: int = 0
    head_ino: int = 0
    head_size: int = 0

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
    """Hydrate a row from ``_META_SELECT`` (exact ``_META_COLS`` order)."""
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
        digest_fold=str(t[24] or ""),
        title_mtime_ns=int(t[19] or 0),
        title_ino=int(t[20] or 0),
        head_dev=int(t[21] or 0),
        head_ino=int(t[22] or 0),
        head_size=int(t[23] or 0),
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
        title_mtime_ns=rec.title_mtime_ns,
        title_ino=rec.title_ino,
        head_dev=rec.tr_dev if rec.digest_fold else 0,
        head_ino=rec.tr_ino if rec.digest_fold else 0,
        head_size=rec.tr_size if rec.digest_fold else 0,
    )


def _meta_col_values(
    rec: _MetaRow, *, digest: str, head_dev: int, head_ino: int, head_size: int
) -> dict[str, Any]:
    return {
        "sid": rec.sid,
        "name": rec.name,
        "haystack_fold": rec.haystack_fold,
        "sid_fold": rec.sid.lower(),
        "past_names_json": json.dumps(rec.past_names, ensure_ascii=False),
        "mtime": rec.mtime,
        "origin": rec.origin,
        "visible": int(rec.visible),
        "forked": int(rec.forked),
        "dir_ctime_ns": rec.dir_ctime_ns,
        "dir_mtime_ns": rec.dir_mtime_ns,
        "dir_ino": rec.dir_ino,
        "tr_name": rec.tr_name,
        "tr_codec": rec.tr_codec,
        "tr_dev": rec.tr_dev,
        "tr_ino": rec.tr_ino,
        "tr_size": rec.tr_size,
        "tr_mtime_ns": rec.tr_mtime_ns,
        "title_mtime_ns": rec.title_mtime_ns,
        "title_ino": rec.title_ino,
        "head_dev": head_dev,
        "head_ino": head_ino,
        "head_size": head_size,
        "digest_fold": digest,
    }


def _upsert_meta_rows(db: sqlite3.Connection, rows: Sequence[_MetaRow]) -> None:
    cols = _SESSION_META_WRITE_COLS
    placeholders = ",".join("?" for _ in cols)
    upd_cols = [c for c in cols if c != "sid"]
    upd_sql = f"UPDATE session_meta SET {','.join(c + '=?' for c in upd_cols)} WHERE rowid=?"
    ins_sql = f"INSERT INTO session_meta({','.join(cols)}) VALUES ({placeholders})"
    for rec in rows:
        found = db.execute(
            "SELECT rowid,name,past_names_json,tr_ino,head_ino,head_dev,head_size,digest_fold "
            "FROM session_meta WHERE sid=?",
            (rec.sid,),
        ).fetchone()
        past_json = json.dumps(rec.past_names, ensure_ascii=False)
        is_new = found is None
        title_changed = is_new or found[1] != rec.name or found[2] != past_json
        # A freshly read digest refreshes session_head ONLY together with its
        # exact head_* transcript stamp; an unchanged generation never rewrites
        # the FTS head rows or advances head_size on pure appends.
        refresh_head = (
            is_new
            or (found is not None and int(found[3]) != rec.tr_ino)
            or rec.head_fresh
            or (found is not None and not int(found[4] or 0))
        )
        if refresh_head:
            digest = rec.digest_fold
            head_dev = rec.tr_dev if digest else 0
            head_ino = rec.tr_ino if digest else 0
            head_size = rec.tr_size if digest else 0
        elif found is not None:
            digest = str(found[7] or "")
            head_ino = int(found[4])
            head_dev = int(found[5] or 0)
            head_size = int(found[6] or 0)
        else:  # unreachable (found is None iff is_new): defensive for type checker
            digest, head_ino, head_dev, head_size = "", 0, 0, 0

        vals = _meta_col_values(
            rec, digest=digest, head_dev=head_dev, head_ino=head_ino, head_size=head_size
        )
        if is_new:
            cur = db.execute(ins_sql, tuple(vals[c] for c in cols))
            rowid = int(cur.lastrowid or 0)
        else:
            rowid = int(found[0])
            db.execute(upd_sql, tuple(vals[c] for c in upd_cols) + (rowid,))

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
        if refresh_head:
            db.execute("DELETE FROM session_head WHERE rowid=?", (rowid,))
            if digest:
                db.execute(
                    "INSERT INTO session_head(rowid,digest) VALUES (?,?)",
                    (rowid, _fts_text(digest)),
                )


def _delete_meta_sids(db: sqlite3.Connection, sids: Sequence[str]) -> None:
    for start in range(0, len(sids), 500):
        chunk = list(sids[start : start + 500])
        marks = ",".join("?" for _ in chunk)
        rowids = [
            r[0]
            for r in db.execute(f"SELECT rowid FROM session_meta WHERE sid IN ({marks})", chunk)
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
        row = db.execute("SELECT 1 FROM sqlite_master WHERE name='session_meta'").fetchone()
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


def _unlink_sidecar_files(config_dir: Path) -> None:
    """Unlink ONLY this store's derived sidecar DB + -wal/-shm regular files.

    Guarded for the session-deletion audit: every path lives directly inside
    ``<config_dir>/cache/chat-search`` with a fixed suffix, must ``lstat`` as a
    single-link regular file (symlinks and directories refuse), and never points
    into ``sessions/`` or to any foreign database.
    """
    base = _sidecar_path(config_dir).absolute()
    expected_parent = (config_dir / "cache" / "chat-search").absolute()
    if base.parent != expected_parent:
        raise SearchIndexUnavailable("sidecar parent refused")
    targets: list[Path] = []
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(str(base) + suffix)
        try:
            st = os.lstat(candidate)
        except FileNotFoundError:
            continue
        except OSError as error:
            raise SearchIndexUnavailable("sidecar lstat failed") from error
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or candidate.parent != expected_parent:
            raise SearchIndexUnavailable("corrupt sidecar not a regular private cache file")
        targets.append(candidate)
    for candidate in targets:
        candidate.unlink()  # audit-allowed: derived cache DB only (see _ALLOWED)


def _open_sidecar(config_dir: Path) -> sqlite3.Connection:
    """Open sidecar read-write for sync, rebuilding a corrupt sidecar once.

    Never touches ``topics-v2.sqlite3``; symlink or non-regular sidecar paths
    raise ``SearchIndexUnavailable`` WITHOUT being unlinked so callers fall back
    safely and foreign files are never touched.
    """
    path = _sidecar_path(config_dir)
    try:
        return _open_sidecar_writer(path)
    except SearchIndexUnavailable:
        raise
    except (sqlite3.Error, OSError):
        try:
            _unlink_sidecar_files(config_dir)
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


_SYNC_FAST_OK: dict[str, tuple[str, str | None]] = {}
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


def _remember_root(root_str: str) -> None:
    _MAINT_ROOTS_SEEN[root_str] = True
    # Atomic list slice assignment (no container ``.remove`` call, GIL-atomic).
    _MAINT_RECENT[:] = [x for x in _MAINT_RECENT if x != root_str][-5:] + [root_str]


def _heal_corrupt_sidecar(
    config_dir: Path,
    root_key: str | threading.Event | None = None,
    cancel: threading.Event | None = None,
) -> bool:
    """Rebuild a corrupt derived sidecar once; returns False if unsafe to unlink.

    Accepts either ``(config_dir, cancel)`` or ``(config_dir, root_key, cancel)``
    so internal callers stay simple. Never touches symlink or foreign files.
    """
    if isinstance(root_key, threading.Event) or root_key is None:
        cancel = root_key if isinstance(root_key, threading.Event) else cancel
    root_str = str(config_dir)
    _SYNC_FAST_OK.pop(root_str, None)
    lock = _lock_for(_SIDE_WRITE_LOCKS, root_str)
    _acquire_cancellable(lock, cancel)
    try:
        db = _open_sidecar(config_dir)
        db.close()
        return True
    except SearchIndexUnavailable:
        return False
    except (sqlite3.Error, OSError):
        return False
    finally:
        lock.release()


def _sync_structural(
    config_dir: Path,
    *,
    strict: bool,
    cancel: threading.Event | None,
    skipped: list[str] | None,
    bg: bool = False,
) -> bool:
    """Reconcile membership and dirty markers identically for ALL store sizes.

    Never walks ``sessions/`` except when the root directory's ``st_mtime_ns``
    (entry create/delete/rename) changed or on a cold sidecar. In-process writer
    mutations arrive via ``_search_dirty`` (zero full-store scans); per-candidate
    ``dir``/``title.json`` stat checks cover direct filesystem edits on verified
    candidates. ``list_epoch`` and ``root_stamp`` are written into SQLite in the
    SAME transaction as ``session_meta`` and ``_SYNC_FAST_OK`` is only advanced
    AFTER commit succeeds.
    """
    from local_operator.session.errors import SessionStoreUnavailable

    config_dir_str = str(config_dir)
    _remember_root(config_dir_str)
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
        # ``os.stat`` succeeds on chmod-000; only opening proves read access.
        try:
            with os.scandir(sessions_dir_str):
                pass
        except FileNotFoundError:
            return False
        except OSError as error:
            raise SessionStoreUnavailable(resume._store_error_detail(error)) from error

    root_stamp = f"{root_st.st_mtime_ns}:{root_st.st_ino}"
    epoch_stamp = _epoch_stamp(config_dir)
    dirty_sids, dirty_overflow = (
        _search_dirty.drain_bg_dirty(config_dir) if bg else _search_dirty.drain_dirty(config_dir)
    )

    sync_lock = _lock_for(_SYNC_LOCKS, config_dir_str)
    _acquire_cancellable(sync_lock, cancel)
    try:
        side_path = _sidecar_path(config_dir).absolute()
        fast = _SYNC_FAST_OK.get(config_dir_str)
        if (
            fast is not None
            and not dirty_sids
            and not dirty_overflow
            and fast[0] == root_stamp
            and fast[1] == epoch_stamp
        ):
            return True

        stored_root: str | None = None
        stored_epoch: str | None = None
        healed = False
        try:
            with closing(_open_ro(side_path)) as ro:
                stored_root = _read_sync_value(ro, "root_stamp")
                stored_epoch = _read_sync_value(ro, "list_epoch")
        except FileNotFoundError:
            pass
        except sqlite3.OperationalError as error:
            if "unable to open database file" not in str(error).lower() or os.path.lexists(
                side_path
            ):
                # File exists but cannot be opened (or real I/O): try self-heal once.
                healed = _heal_corrupt_sidecar(config_dir, config_dir_str)
                if not healed:
                    raise SearchIndexUnavailable("sidecar unreadable") from error
        except sqlite3.DatabaseError as error:
            healed = _heal_corrupt_sidecar(config_dir, config_dir_str)
            if not healed:
                raise SearchIndexUnavailable("sidecar corrupt") from error

        cold = stored_root is None or healed
        root_changed = stored_root != root_stamp
        need_delta = (
            cold
            or root_changed
            or bool(dirty_sids)
            or dirty_overflow
            or epoch_stamp != stored_epoch
        )

        committed = True
        if need_delta:
            names: set[str] | None = None
            # Only read directory membership when root mtime moved or sidecar cold.
            # Rename/past-name/title edits change ONLY ``list_epoch`` / dirty sids and
            # never ``sessions/`` entry membership -> zero ``scandir`` on renames.
            if cold or root_changed or dirty_overflow:
                names = _scan_dir_names(sessions_dir_str, strict)
                if names is None:
                    # Missing store (or non-strict unreadable): reconcile nothing.
                    return False
                try:
                    root_st2 = os.stat(sessions_dir_str)
                except FileNotFoundError:
                    return False
                root_stamp = f"{root_st2.st_mtime_ns}:{root_st2.st_ino}"
                # Also stat for dirty sids below against this fresh root stamp.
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
                    committed = _sync_delta_on_conn(
                        db,
                        config_dir,
                        config_dir_str,
                        sessions_dir_str,
                        root_stamp,
                        epoch_stamp,
                        names=names,
                        dirty_sids=dirty_sids,
                        cold=cold,
                        strict=strict,
                        cancel=cancel,
                        skipped=skipped,
                    )
            finally:
                write_lock.release()

        if committed:
            # Set only after the SQLite transaction committed (never on a skipped
            # or throttled pass): this is what previously poisoned renames.
            _SYNC_FAST_OK[config_dir_str] = (root_stamp, epoch_stamp)
        if dirty_overflow or epoch_stamp != stored_epoch:
            # Non-blocking background maintenance catch-up (never joined here).
            schedule_maintenance(config_dir, force=False)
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
    names: set[str] | None,
    dirty_sids: list[str],
    cold: bool,
    strict: bool,
    cancel: threading.Event | None,
    skipped: list[str] | None,
) -> bool:
    """Delta-only sidecar metadata/title/head write in ONE SQLite transaction.

    Never calls ``index_sources_now`` or acquires ``deep_search._index_run_lock``:
    journals are handed to ``deep_search.schedule_index`` AFTER commit so only
    background workers populate ``terms``. Per-row read exceptions propagate when
    ``skipped is None`` and append ``sid`` to ``skipped`` when a list is supplied.
    """
    from local_operator.session.errors import SessionStoreUnavailable as _SSU

    known: dict[str, tuple[int, int]] = {}
    prev_visible: dict[str, bool] = {}
    if names is not None:
        for sid, ct, ino, vis in db.execute(
            "SELECT sid,dir_ctime_ns,dir_ino,visible FROM session_meta"
        ):
            known[str(sid)] = (int(ct), int(ino))
            prev_visible[str(sid)] = bool(vis)

    added: list[str] = []
    deleted: list[str] = []
    if names is not None:
        added = sorted(names - set(known))
        deleted = sorted(set(known) - names)

    dirty_existing: list[str] = []
    if names is not None:
        added_set = set(added)
        for sid in dirty_sids:
            if sid not in added_set and sid not in deleted and sid in known:
                dirty_existing.append(sid)
    else:
        # Membership unchanged: rebuild only explicitly dirtied known sids.
        if dirty_sids:
            marks = ",".join("?" for _ in dirty_sids[:4096])
            for (sid,) in db.execute(
                f"SELECT sid FROM session_meta WHERE sid IN ({marks})", tuple(dirty_sids[:4096])
            ):
                dirty_existing.append(str(sid))

    # On cold sync populate metadata for every dir name (fast bulk; covered sources
    # skip head digest but head coverage is only ever claimed when head_ino != 0).
    covered_map: dict[str, tuple[str, str | None, int, str]] = {}
    if cold and names is not None and len(added) > 256:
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
            return _build_record(
                sessions_dir_str,
                sid,
                dir_st,
                covered_stamps=covered_map,
                force_digest=not cold,
            )
        except Exception as error:  # noqa: BLE001 — contract depends on `skipped`
            if isinstance(error, _SSU):
                raise
            if skipped is None:
                raise
            logger.debug("search index: skipping unreadable session %s", sid, exc_info=True)
            skipped.append(sid)
            return None

    built: list[_MetaRow] = []
    to_stat = [(s, True) for s in added] + [(s, False) for s in dirty_existing]
    for idx, (sid, _is_new) in enumerate(to_stat):
        if idx % 16 == 0:
            _check_cancel(cancel)
        try:
            dir_st = os.stat(f"{sessions_dir_str}/{sid}")
        except OSError:
            continue
        rec = build_one(sid, dir_st)
        if rec is not None:
            built.append(rec)

    already_full_body = _read_sync_value(db, "body_full_scheduled") == "1"
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            if deleted:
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

    _write_names_file(db, config_dir, force=False, exclude=frozenset(skipped or ()))

    # Non-blocking background handoff AFTER commit: never blocks on writer locks.
    bg_sources: dict[str, Any] = {}
    newly_visible = False
    ordered = sorted(built, key=lambda r: (-r.mtime, r.sid))
    for rec in ordered:
        if not rec.visible or not rec.tr_name:
            continue
        src = rec.source(sessions_dir_str)
        if src is None:
            continue
        if names is not None and rec.sid not in prev_visible:
            bg_sources[rec.sid] = src
        elif rec.sid not in prev_visible or not prev_visible.get(rec.sid, False):
            bg_sources[rec.sid] = src
            newly_visible = True
        if len(bg_sources) >= 256:
            break

    if cold or not already_full_body:
        # Queue every visible session's current source once so ``deep_search``
        # converges full ``terms`` coverage in the background (already-indexed
        # generations skip by stamp). Remaining uncaptured pages are handled by
        # the background maintenance pass.
        to_schedule: dict[str, Any] = dict(bg_sources)
        for r in db.execute(
            "SELECT sid,tr_name,tr_codec,tr_dev,tr_ino,tr_size,tr_mtime_ns "
            "FROM session_meta WHERE visible=1 AND tr_name != ''"
        ):
            sid_s = str(r[0])
            if sid_s not in to_schedule:
                to_schedule[sid_s] = (
                    Path(f"{sessions_dir_str}/{sid_s}/{r[1]}"),
                    r[2],
                    (int(r[3]), int(r[4]), int(r[5]), int(r[6])),
                )
        deep_search.schedule_index(config_dir, to_schedule)
    elif bg_sources or deleted:
        if bg_sources:
            deep_search.schedule_index(config_dir, bg_sources)
        if deleted or newly_visible:
            schedule_maintenance(config_dir, force=True)
    return True


# Spawn-on-demand single daemon maintenance worker: coalesces per-root work,
# updates recency/transcript stamps with narrow column UPDATEs (never rewriting
# FTS for appends), and is drainable via drain().
_MAINT_LOCK = threading.Lock()
_MAINT_DIRTY_ROOTS: set[str] = set()
_MAINT_ROOTS_SEEN: dict[str, bool] = {}
_MAINT_RECENT: list[str] = []
_MAINT_PENDING: dict[str, None] = {}
_MAINT_WORKER: threading.Thread | None = None
_LAST_MAINT_SCHEDULE: dict[str, float] = {}
_LAST_BODY_SCHED: dict[str, float] = {}


def maybe_schedule_maintenance(config_dir: Path, *, min_interval_s: float = 1.5) -> None:
    """Non-blocking cadence-gated enqueue of background maintenance from foreground."""
    key = str(config_dir)
    now = time.monotonic()
    if not _MAINT_LOCK.acquire(timeout=0.01):
        return  # worker/scheduler busy: never stall a search request on enqueue
    try:
        last = _LAST_MAINT_SCHEDULE.get(key, 0.0)
        if now - last < min_interval_s and key not in _MAINT_DIRTY_ROOTS:
            return
        _LAST_MAINT_SCHEDULE[key] = now
    finally:
        _MAINT_LOCK.release()
    schedule_maintenance(config_dir)


def schedule_maintenance(config_dir: Path, *, force: bool = False) -> None:
    """Enqueue a coalesced background maintenance pass (non-blocking enqueue)."""
    global _MAINT_WORKER
    root_str = str(config_dir)
    _remember_root(root_str)
    if not _MAINT_LOCK.acquire(timeout=0.02):
        return
    try:
        _MAINT_PENDING[root_str] = None
        _MAINT_DIRTY_ROOTS.add(root_str)
        if _MAINT_WORKER is not None and _MAINT_WORKER.is_alive():
            return
        t = threading.Thread(target=_maintain_run, name="chat-search-store-maint", daemon=True)
        try:
            t.start()
        except RuntimeError:
            return
        _MAINT_WORKER = t
    finally:
        _MAINT_LOCK.release()


def _start_maintenance_worker_if_needed() -> None:
    global _MAINT_WORKER
    with _MAINT_LOCK:
        if _MAINT_WORKER is not None and _MAINT_WORKER.is_alive():
            return
        t = threading.Thread(target=_maintain_run, name="chat-search-store-maint", daemon=True)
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
            _MAINT_DIRTY_ROOTS.discard(root_str)
        try:
            _maintain_root(root_str)
        except Exception:  # noqa: BLE001 — worker must never strand on one bad pass
            logger.debug("search maintenance worker pass failed", exc_info=True)


def _candidate_source_stat(
    dir_str: str, hint_name: str
) -> tuple[str, str | None, os.stat_result | None]:
    """Stat the expected journal name first (1 syscall warm) then other forms."""
    codecs = dict(_SOURCE_NAMES)
    order = ([(hint_name, codecs.get(hint_name))] if hint_name else []) + [
        (n, c) for n, c in _SOURCE_NAMES if n != hint_name
    ]
    for name, codec in order:
        try:
            info = os.stat(f"{dir_str}/{name}")
        except OSError:
            continue
        if stat.S_ISREG(info.st_mode):
            return name, codec, info
    return "", None, None


def _title_stamp(dir_str: str) -> tuple[int, int]:
    try:
        st = os.stat(f"{dir_str}/{resume.TITLE_SIDECAR_NAME}")
    except OSError:
        return 0, 0
    if not stat.S_ISREG(st.st_mode):
        return 0, 0
    return int(st.st_mtime_ns), int(st.st_ino)


def _dir_meta_dirty(dir_st: os.stat_result, title_sig: tuple[int, int], meta: _MetaRec) -> bool:
    # Windows st_ctime_ns is creation time (constant); dir mtime + title.json
    # (mtime_ns, ino) catch atomic title/marker replacement on NTFS and POSIX.
    if (
        dir_st.st_ino != meta.dir_ino
        or dir_st.st_mtime_ns != meta.dir_mtime_ns
        or title_sig != (meta.title_mtime_ns, meta.title_ino)
    ):
        return True
    if os.name != "nt" and dir_st.st_ctime_ns != meta.dir_ctime_ns:
        return True
    return False


def _maintain_root(root_str: str) -> None:
    """Background keyset maintenance over ALL ``session_meta`` rows (not top-256).

    Yields to foreground ``deep_search.foreground()`` contexts via
    ``_yield_to_search()`` between pages and never acquires ``_index_run_lock``.
    Finds newly-unhidden sessions (``visible`` False -> True in live markers) and
    enqueues them and any ``sources``-uncovered visible sessions into
    ``deep_search.schedule_index`` immediately after discovery.
    """
    deep_search._yield_to_search()
    root = Path(root_str)
    sessions_root = os.path.join(root_str, "sessions")
    try:
        _sync_structural(root, strict=False, cancel=None, skipped=[], bg=True)
    except Exception:  # noqa: BLE001 — background best-effort
        pass

    side_path = _sidecar_path(root).absolute()
    rebuilt_batch: list[_MetaRow] = []
    narrow_batch: list[tuple[float, int, int, str]] = []
    live_stats: dict[str, tuple[str, str | None, int, int, int, int, bool]] = {}
    newly_visible_sources: dict[str, Any] = {}

    def flush_writes() -> None:
        nonlocal rebuilt_batch, narrow_batch
        if not rebuilt_batch and not narrow_batch:
            return
        write_lock = _lock_for(_SIDE_WRITE_LOCKS, root_str)
        if not write_lock.acquire(timeout=0.2):
            rebuilt_batch, narrow_batch = [], []
            return
        try:
            with closing(_open_light_writer(root)) as db:
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    if rebuilt_batch:
                        _upsert_meta_rows(db, rebuilt_batch)
                    for mt, size, mtns, sid in narrow_batch:
                        db.execute(
                            "UPDATE session_meta SET mtime=MAX(mtime,?), tr_size=?, "
                            "tr_mtime_ns=? WHERE sid=? AND tr_size <= ?",
                            (mt, size, mtns, sid, size),
                        )
        except (sqlite3.Error, OSError):
            pass
        finally:
            write_lock.release()
            rebuilt_batch, narrow_batch = [], []

    # Keyset pagination by sid: identical cost curve on 300 and 30,000 sessions,
    # no window can permanently starve lower-mtime or non-recent sessions.
    last_sid = ""
    checked_total = 0
    while True:
        deep_search._yield_to_search()
        try:
            with closing(_open_ro(side_path, timeout_s=0.1)) as ro:
                rows = ro.execute(
                    "SELECT " + _META_COLS + " FROM session_meta "
                    "WHERE sid > ? ORDER BY sid LIMIT 128",
                    (last_sid,),
                ).fetchall()
        except (OSError, sqlite3.Error):
            return
        if not rows:
            break
        last_sid = str(rows[-1][1])
        for t in rows:
            meta = _meta_from_db_tuple(t)
            sid = meta.sid
            checked_total += 1
            if checked_total % 32 == 0:
                deep_search._yield_to_search()
            dir_str = f"{sessions_root}/{sid}"
            try:
                dir_st = os.stat(dir_str)
            except OSError:
                continue
            if not stat.S_ISDIR(dir_st.st_mode):
                continue
            t_sig = _title_stamp(dir_str)
            cur_name, cur_codec, cur_info = _candidate_source_stat(dir_str, meta.tr_name)
            rec: _MetaRow | None = None
            if _dir_meta_dirty(dir_st, t_sig, meta):
                try:
                    rec = _build_record(sessions_root, sid, dir_st, force_digest=True)
                except Exception:  # noqa: BLE001
                    rec = None
                if rec is not None:
                    rebuilt_batch.append(rec)
                    if rec.visible and rec.tr_name:
                        if not meta.visible and sid not in newly_visible_sources:
                            newly_visible_sources[sid] = rec.source(sessions_root)
                            if len(newly_visible_sources) >= 64:
                                deep_search.schedule_index(root, newly_visible_sources)
                                newly_visible_sources.clear()
                    vis_now = rec.visible
                    tr_dev = rec.tr_dev
                    tr_ino = rec.tr_ino
                    tr_size = rec.tr_size
                    tr_mns = rec.tr_mtime_ns
                    c_codec = rec.tr_codec
                    c_name = rec.tr_name
                else:
                    vis_now = meta.visible
                    tr_dev, tr_ino, tr_size, tr_mns, c_codec, c_name = (
                        meta.tr_dev,
                        meta.tr_ino,
                        meta.tr_size,
                        meta.tr_mtime_ns,
                        meta.tr_codec,
                        meta.tr_name,
                    )
            else:
                vis_now = meta.visible
                if cur_info is not None:
                    tr_dev, tr_ino, tr_size, tr_mns = (
                        cur_info.st_dev,
                        cur_info.st_ino,
                        cur_info.st_size,
                        cur_info.st_mtime_ns,
                    )
                    c_name, c_codec = cur_name, cur_codec
                    if cur_info.st_size != meta.tr_size:
                        narrow_batch.append(
                            (meta.mtime, cur_info.st_size, cur_info.st_mtime_ns, sid)
                        )
                else:
                    tr_dev, tr_ino, tr_size, tr_mns = meta.tr_dev, meta.tr_ino, 0, meta.tr_mtime_ns
                    c_name, c_codec = "", None
            live_stats[sid] = (c_name, c_codec, tr_dev, tr_ino, tr_size, tr_mns, vis_now)
        flush_writes()

    if newly_visible_sources:
        deep_search.schedule_index(root, newly_visible_sources)
    deep_search._yield_to_search()

    # Coverage reconciliation against deep_search's committed ``sources``:
    # schedule visible sessions whose journal is missing OR appended past what is
    # committed so deep body words converge without foreground indexing.
    indexed: dict[str, tuple[int, str]] = {}
    try:
        body_path = deep_search._index_path(root)
        if body_path.exists():
            bdb = _open_ro(body_path.absolute(), timeout_s=0.1)
            try:
                for s_id, sz, ident in bdb.execute("SELECT sid, size, identity FROM sources"):
                    indexed[str(s_id)] = (int(sz), str(ident))
            finally:
                bdb.close()
    except (OSError, sqlite3.Error):
        indexed = {}

    pending_sources: dict[str, Any] = {}
    for sid, (c_name, c_codec, tr_dev, tr_ino, tr_size, tr_mns, vis_now) in live_stats.items():
        deep_search._yield_to_search()
        if not vis_now or not c_name:
            continue
        cur_ident = f"{tr_dev}:{tr_ino}"
        prev = indexed.get(sid)
        if prev is None or prev[1] != cur_ident or prev[0] < tr_size:
            pending_sources[sid] = (
                Path(f"{sessions_root}/{sid}/{c_name}"),
                c_codec,
                (tr_dev, tr_ino, tr_size, tr_mns),
            )
            if len(pending_sources) >= 128:
                deep_search.schedule_index(root, pending_sources)
                pending_sources = {}
    if pending_sources:
        deep_search.schedule_index(root, pending_sources)

    # Reclaim ``terms`` rows of deleted sessions on background cadence only.
    now_m = time.monotonic()
    if now_m - _LAST_BODY_SCHED.get(root_str, 0.0) >= 15.0:
        _LAST_BODY_SCHED[root_str] = now_m
        deep_search.schedule_index(root, {})


def drain() -> None:
    """Deterministically drain sidecar maintenance AND ``deep_search`` queues.

    Test/offline synchronization helper (never called on request threads). Runs
    one maintenance pass for each recently searched root (plus any pending ones)
    so visibility flips and newly visible sources are scheduled before waiting
    for ``deep_search`` — no sleeps.
    """
    for _ in range(5):
        roots: list[str] = []
        with _MAINT_LOCK:
            for r in _MAINT_PENDING:
                if r not in roots:
                    roots.append(r)
            _MAINT_PENDING.clear()
            for r in _MAINT_RECENT:
                if r not in roots:
                    roots.append(r)
            worker = _MAINT_WORKER
        for r_str in roots:
            try:
                _maintain_root(r_str)
            except Exception:  # noqa: BLE001
                logger.debug("drain maintenance pass failed for root", exc_info=True)
        if worker is not None and worker.is_alive():
            worker.join(timeout=30.0)
        deep_search.drain()
        with _MAINT_LOCK:
            idle_maint = _MAINT_WORKER is None and not _MAINT_PENDING
        with deep_search._lock:
            idle_body = deep_search._worker is None and not deep_search._pending
        if idle_maint and idle_body:
            return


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
    head_pos: dict[int, int] = field(default_factory=dict)
    ph_m: int = 0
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


class _BodySource:
    """Read-only handle to ``topics-v2.sqlite3``, closed deterministically per query.

    One handle per ``search_store`` call (never pooled across queries): every
    ``terms``/``docs``/``sources`` read in that query shares one ``BEGIN`` read
    transaction on this handle, and ``close()`` always releases DB/WAL/SHM FDs on
    success, cancellation and exception paths alike.
    """

    def __init__(self, config_dir: Path) -> None:
        path = deep_search._index_path(config_dir).absolute()
        self.db: sqlite3.Connection | None = None
        try:
            if _private_file(path):
                self.db = _open_ro(path, timeout_s=0.025)
                self.db.execute("BEGIN")
        except (OSError, sqlite3.Error):
            if self.db is not None:
                try:
                    self.db.close()
                except sqlite3.Error:
                    pass
                self.db = None

    def query(self, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        if self.db is None:
            return []
        try:
            return self.db.execute(sql, params).fetchall()
        except sqlite3.Error:
            bad, self.db = self.db, None
            try:
                bad.close()
            except sqlite3.Error:
                pass
            return []

    def close(self) -> None:
        db, self.db = self.db, None
        if db is not None:
            try:
                if db.in_transaction:
                    db.rollback()
            except sqlite3.Error:
                pass
            try:
                db.close()
            except sqlite3.Error:
                pass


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
        "SELECT rowid FROM terms WHERE terms MATCH ? " "ORDER BY bm25(terms, 5.0, 1.0) LIMIT ?"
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
                "SELECT rowid FROM session_head WHERE session_head MATCH ? "
                "ORDER BY bm25(session_head) LIMIT 500",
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
                side_pass(
                    "SELECT rowid FROM session_head WHERE session_head MATCH ? LIMIT 200",
                    (f"{_q(_tok(t))}*",),
                    ("phead", i),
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
            for sid, (pos, cnt) in _body_positions(body, group, 1200, ranked=ranked).items():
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
                if len(t) >= 3:
                    pexpr = f"{_q(_tok(t))}*"
                    for sid in _body_sids(body, pexpr, 500):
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
        seen_head: set[str] = set()
        head_p = 0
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
                if sid not in seen_head:
                    seen_head.add(sid)
                    if idx not in e.head_pos:
                        e.head_pos[idx] = head_p
                    head_p += 1
            elif kind == "ptitle":
                e.pt_m |= bit
            elif kind == "rtitle":
                e.rt_m |= bit
            elif kind == "phead":
                e.ph_m |= bit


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


def _rrf_score(
    best_pos: dict[int, int], mask: int, head_pos: dict[int, int] | None = None
) -> float:
    """Sum of ``1/(20 + pos)`` over set bits (BM25 position, never verbosity)."""
    total = 0.0
    m = mask
    i = 0
    while m:
        if m & 1:
            if i in best_pos:
                pos = best_pos[i]
            elif head_pos is not None and i in head_pos:
                pos = head_pos[i]
            else:
                pos = 70
            total += 1.0 / (20.0 + pos)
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
    terms_truncated: bool = False,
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
    When ``terms_truncated`` is True (query had > ``_MAX_TERMS`` content terms),
    ``title_full``/``full_body`` literal full-coverage labels are withheld so an
    unchecked 9th term can never produce a false ``RANK_BODY`` full match.
    Exact ties always break by recency (``mtime`` desc) then ``sid``.
    """
    n_terms = len(terms_q)
    full_mask = (1 << n_terms) - 1 if n_terms else 0
    name_hit = bool(needle_l) and needle_l in hay_fold
    id_hit = bool(needle_l) and needle_l in sid_fold

    body_cov = ev.body_m if body_terms_valid else 0
    head_cov = ev.head_m if head_valid else 0
    body_all = body_cov | head_cov

    title_full = bool(n_terms) and not terms_truncated and (ev.title_m & full_mask) == full_mask
    names_full = bool(n_terms) and (ev.names_m & full_mask) == full_mask
    full_body = bool(n_terms) and not terms_truncated and (body_all & full_mask) == full_mask

    lit_all = ev.title_m | ev.names_m | body_all
    pb_valid = (ev.pb_m if body_terms_valid else 0) | (ev.ph_m if head_valid else 0)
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
    elif body_cov_count >= partial_min and not prefix_all:
        wire_rank = RANK_BODY if n_terms <= 2 and not terms_truncated else RANK_SOFT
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
        strength = _rrf_score(ev.best_pos, body_all, ev.head_pos if head_valid else None)
        head_bits = (head_cov & full_mask).bit_count()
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
            -int((head_cov & full_mask) == full_mask),
            -body_cov_count,
        )
    elif body_cov_count >= partial_min and not prefix_all:
        partial_rrf = _rrf_score(ev.best_pos, body_all, ev.head_pos if head_valid else None)
        band = (4, -body_cov_count, -round(partial_rrf, 7), -int(ev.head_phrase))
    elif prefix_all:
        band = (
            5,
            -int(bool(ev.pt_m & prefix_cov)),
            -prefix_cov.bit_count(),
            -int(bool(ev.pb_m & prefix_cov)),
        )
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


_META_SELECT = f"SELECT {_META_COLS} FROM session_meta WHERE sid IN ("

_PRELIM_SELECT = "SELECT sid,mtime,visible,haystack_fold,sid_fold FROM session_meta WHERE sid IN ("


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


def _refresh_candidate_row(
    config_dir: Path,
    rec: _MetaRow,
    terms_q: list[str],
    cancel: threading.Event | None,
) -> tuple[int, int, int, int]:
    """Persist one rebuilt candidate row and re-read its fresh FTS term masks."""
    root_str = str(config_dir)
    lock = _lock_for(_SIDE_WRITE_LOCKS, root_str)
    _acquire_cancellable(lock, cancel)
    try:
        db = _open_light_writer(config_dir)
        try:
            db.execute("BEGIN IMMEDIATE")
            try:
                _upsert_meta_rows(db, [rec])
                db.commit()
            except BaseException:
                db.rollback()
                raise
            row = db.execute("SELECT rowid FROM session_meta WHERE sid=?", (rec.sid,)).fetchone()
            if row is None:
                return 0, 0, 0, 0
            rowid = int(row[0])
            hm = phm = tm = nm = 0
            for i, t in enumerate(terms_q[:_MAX_TERMS]):
                _check_cancel(cancel)
                grp = _forms_group(t)
                bit = 1 << i
                if db.execute(
                    "SELECT 1 FROM session_head WHERE rowid=? AND session_head MATCH ? LIMIT 1",
                    (rowid, grp),
                ).fetchone():
                    hm |= bit
                if (
                    len(t) >= 3
                    and db.execute(
                        "SELECT 1 FROM session_head WHERE rowid=? AND session_head MATCH ? LIMIT 1",
                        (rowid, f"{_q(_tok(t))}*"),
                    ).fetchone()
                ):
                    phm |= bit
                if db.execute(
                    "SELECT 1 FROM title_terms WHERE rowid=? AND title_terms MATCH ? LIMIT 1",
                    (rowid, f"title : {grp}"),
                ).fetchone():
                    tm |= bit
                if db.execute(
                    "SELECT 1 FROM title_terms WHERE rowid=? AND title_terms MATCH ? LIMIT 1",
                    (rowid, f"names : {grp}"),
                ).fetchone():
                    nm |= bit
            return hm, phm, tm, nm
        finally:
            db.close()
    finally:
        lock.release()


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
    pending_upserts: dict[str, _MetaRow] | None = None,
    schedule_sources: dict[str, Any] | None = None,
    terms_truncated: bool = False,
    cancel: threading.Event | None = None,
    config_dir: Path | None = None,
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
    try:
        title_st = os.stat(f"{dir_str}/{resume.TITLE_SIDECAR_NAME}")
        title_sig = (title_st.st_mtime_ns, title_st.st_ino)
    except OSError:
        title_sig = (0, 0)

    meta = meta0
    was_visible = meta0.visible
    dir_dirty = (
        dir_st.st_ino != meta0.dir_ino
        or dir_st.st_mtime_ns != meta0.dir_mtime_ns
        or title_sig != (meta0.title_mtime_ns, meta0.title_ino)
        or (os.name != "nt" and dir_st.st_ctime_ns != meta0.dir_ctime_ns)
    )
    rec: _MetaRow | None = None
    if dir_dirty:
        rec = _build_record(sessions_dir_str, sid, dir_st, force_digest=True)
        if rec is None:
            return None
        meta = _meta_rec_from_meta_row(rec, meta0.rowid)
        if pending_upserts is not None:
            pending_upserts[sid] = rec

    if not meta.visible:
        return None
    forked_now = meta.forked
    if meta.origin == resume.ORIGIN_FORK:
        forked_now = resume.wears_inherited_title(session_dir)
    meta.forked = forked_now
    meta.haystack_fold = meta.haystack.lower()

    cur_name, cur_codec, cur_info = _candidate_source_stat(dir_str, meta.tr_name)
    row_mtime = meta.mtime
    body_terms_valid = False
    if cur_info is not None:
        row_mtime = max(row_mtime, cur_info.st_mtime)
        cur_ident = f"{cur_info.st_dev}:{cur_info.st_ino}"
        if src_stamp is not None:
            # ``terms`` rows in ``topics-v2`` commit atomically with this sid's
            # ``sources`` row. Never compare sidecar ``meta.tr_size``: appends
            # advance ``sources.size`` first while indexed prefixes stay valid.
            body_terms_valid = (
                cur_name == src_stamp[0]
                and cur_codec == src_stamp[1]
                and src_stamp[3] == cur_ident
                and cur_info.st_size >= src_stamp[2]
            )
        if schedule_sources is not None and len(schedule_sources) < 64:
            if src_stamp is None or src_stamp[3] != cur_ident or src_stamp[2] < cur_info.st_size:
                schedule_sources[sid] = (
                    Path(f"{dir_str}/{cur_name}"),
                    cur_codec,
                    (cur_info.st_dev, cur_info.st_ino, cur_info.st_size, cur_info.st_mtime_ns),
                )
    elif (
        src_stamp is None
        and schedule_sources is not None
        and meta.tr_name
        and len(schedule_sources) < 64
    ):
        schedule_sources[sid] = (
            Path(f"{dir_str}/{meta.tr_name}"),
            meta.tr_codec,
            (meta.tr_dev, meta.tr_ino, meta.tr_size, meta.tr_mtime_ns),
        )

    if (
        meta.visible
        and not was_visible
        and schedule_sources is not None
        and cur_info is not None
        and len(schedule_sources) < 64
    ):
        schedule_sources[sid] = (
            Path(f"{dir_str}/{cur_name}"),
            cur_codec,
            (cur_info.st_dev, cur_info.st_ino, cur_info.st_size, cur_info.st_mtime_ns),
        )

    head_valid = (
        meta.head_ino != 0
        and cur_info is not None
        and cur_info.st_ino == meta.head_ino
        and cur_info.st_dev == meta.head_dev
        and cur_info.st_size >= meta.head_size
    )
    head_m = ev.head_m
    ph_m = ev.ph_m
    title_m = ev.title_m
    names_m = ev.names_m
    head_phrase = ev.head_phrase
    refreshed = False
    need_refresh = (
        (not head_valid or meta.head_ino == 0)
        and (bool(ev.head_m) or bool(ev.ph_m) or not was_visible)
    ) or dir_dirty
    if need_refresh and cur_info is not None and config_dir is not None:
        if rec is None or not rec.digest_fold:
            rec = _build_record(sessions_dir_str, sid, dir_st, force_digest=True)
        if rec is not None:
            if rec.digest_fold:
                hm, phm, tm, nm = _refresh_candidate_row(config_dir, rec, terms_q, cancel)
                meta = _meta_rec_from_meta_row(rec, meta.rowid)
                meta.head_dev = rec.tr_dev if hm or rec.digest_fold else 0
                meta.head_ino = rec.tr_ino if rec.digest_fold else 0
                meta.head_size = rec.tr_size if rec.digest_fold else 0
                head_m = hm
                ph_m = phm
                title_m = tm
                names_m = nm
                head_valid = meta.head_ino != 0
            else:
                # Still persist rebuilt metadata/title (e.g. title unlink with empty digest).
                _persist_upserts(config_dir, [rec])
                hm, phm, tm, nm = 0, 0, 0, 0
                title_m, names_m, head_m, ph_m = 0, 0, 0, 0
                head_valid = False
            refreshed = True
            head_phrase = False
            if pending_upserts is not None:
                pending_upserts.pop(sid, None)
    if not head_valid and not refreshed:
        head_m = 0
        ph_m = 0

    ev_eff = _Evidence(
        title_m=title_m,
        names_m=names_m,
        body_m=ev.body_m,
        head_m=head_m,
        best_pos=ev.best_pos,
        head_pos=ev.head_pos,
        term_msgs=ev.term_msgs,
        cooccur_m=ev.cooccur_m,
        cooccur_msgs=ev.cooccur_msgs,
        phrase=ev.phrase if body_terms_valid else False,
        phrase_msgs=ev.phrase_msgs,
        head_phrase=head_phrase and head_valid and bool(head_m),
        ph_m=ph_m,
        pt_m=ev.pt_m,
        pb_m=ev.pb_m,
        rt_m=ev.rt_m,
        rb_m=ev.rb_m,
        typo_m=ev.typo_m,
    )

    scored = _score_candidate(
        ev_eff,
        meta.haystack_fold,
        meta.sid_fold,
        meta.sid,
        terms_q=terms_q,
        needle_l=needle_l,
        body_terms_valid=body_terms_valid,
        head_valid=head_valid,
        row_mtime=row_mtime,
        terms_truncated=terms_truncated,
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


def _persist_upserts(
    config_dir: Path,
    rows: Sequence[_MetaRow],
    cancel: threading.Event | None = None,
) -> None:
    if not rows:
        return
    root_key = str(config_dir)
    lock = _lock_for(_SIDE_WRITE_LOCKS, root_key)
    _acquire_cancellable(lock, cancel)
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

    Never indexes transcripts synchronously and never acquires
    ``deep_search._index_run_lock`` or background writer locks. Foreground reads
    committed ``mode=ro`` snapshots and enqueues catch-up non-blockingly.
    ``_Cancelled`` returns verified partial hits. Per-row failures raise when
    ``skipped is None`` and are appended to ``skipped`` when a list is given.
    """
    from local_operator.session.errors import SessionStoreUnavailable

    if not query.strip() or (limit is not None and limit <= 0):
        return []
    needle_l = query.strip().lower()
    all_terms = list(query_terms(query))
    terms_q = all_terms[:_MAX_TERMS]
    terms_truncated = len(all_terms) > _MAX_TERMS
    sessions_dir_str = os.path.join(str(config_dir), "sessions")
    verified: list[tuple[tuple[Any, ...], Any]] = []
    skipped_set: set[str] = set()
    pending_upserts: dict[str, _MetaRow] = {}
    schedule_sources: dict[str, Any] = {}
    root_key = str(config_dir)

    def _attempt_query() -> None:
        nonlocal verified
        verified = []
        ro: sqlite3.Connection | None = None
        try:
            _check_cancel(cancel)
            ok = _sync_structural(config_dir, strict=strict, cancel=cancel, skipped=skipped)
            if not ok:
                return
            archived_ids = _archived_ids(config_dir)
            side_path = _sidecar_path(config_dir).absolute()
            ro = None
            body = _BodySource(config_dir)
            try:
                try:
                    ro = _open_ro(side_path, timeout_s=0.05)
                    ro.execute("BEGIN")
                except (OSError, sqlite3.Error) as error:
                    if ro is not None:
                        ro.close()
                        ro = None
                    raise SearchIndexUnavailable("sidecar ro open failed") from error

                try:
                    ev_map: dict[str, _Evidence] = {}
                    try:
                        _retrieve(
                            ro, body, config_dir, query, terms_q, needle_l, limit, cancel, ev_map
                        )
                        _check_cancel(cancel)
                        cand_sids = [s for s in ev_map if include_archived or s not in archived_ids]
                        prelim_rows = _fetch_prelim_rows(ro, cand_sids)
                        prelim: list[tuple[tuple[Any, ...], str]] = []
                        for sid, (mt, _vis, hf, sf) in prelim_rows.items():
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
                                terms_truncated=terms_truncated,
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
                            skipped_set.update(skipped or ())
                            if sid in skipped_set:
                                continue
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
                                    terms_truncated=terms_truncated,
                                    config_dir=config_dir,
                                    cancel=cancel,
                                )
                            except _Cancelled:
                                raise
                            except Exception as error:  # noqa: BLE001
                                if isinstance(error, SessionStoreUnavailable):
                                    raise
                                if isinstance(error, sqlite3.DatabaseError):
                                    raise SearchIndexUnavailable(
                                        "sidecar candidate read failed"
                                    ) from error
                                if skipped is None:
                                    raise
                                logger.debug(
                                    "search candidate %s failed verification", sid, exc_info=True
                                )
                                if sid not in skipped:
                                    skipped.append(sid)
                                continue
                            if item is not None:
                                verified.append(item)
                        pool_idx = chunk_end

                    verified.sort(key=lambda item: item[0])
                except _Cancelled:
                    pass
                finally:
                    if ro is not None:
                        ro.close()
                    body.close()
            finally:
                body.close()
        except _Cancelled:
            pass

    try:
        _attempt_query()
    except SearchIndexUnavailable as _exc:
        cause: BaseException | None = _exc
        is_db_err = False
        while cause is not None:
            if isinstance(cause, sqlite3.DatabaseError):
                is_db_err = True
                break
            cause = cause.__cause__
        if not is_db_err:
            raise
        # Corrupt derived sidecar (or a pooled reader hitting a replaced/corrupt
        # page): quarantine ONLY our sidecar files, rebuild from sessions once,
        # and serve from FTS. Symlink/non-regular refusals raise SearchIndexUnavailable.
        if not _heal_corrupt_sidecar(config_dir, cancel):
            raise
        _sync_structural(config_dir, strict=strict, cancel=cancel, skipped=skipped)
        _attempt_query()
    verified.sort(key=lambda item: item[0])
    results = [m for _, m in verified]
    if limit is not None:
        results = results[:limit]

    if cancel is None or not cancel.is_set():
        if schedule_sources:
            deep_search.schedule_index(config_dir, schedule_sources)
        try:
            _persist_upserts(config_dir, list(pending_upserts.values()))
        except _Cancelled:
            pass
        if skipped or pending_upserts:
            wlock = _lock_for(_SIDE_WRITE_LOCKS, root_key)
            try:
                _acquire_cancellable(wlock, cancel)
            except _Cancelled:
                return results
            try:
                wdb = _open_light_writer(config_dir)
                try:
                    _write_names_file(
                        wdb,
                        config_dir,
                        force=False,
                        exclude=frozenset(skipped or ()),
                    )
                finally:
                    wdb.close()
            except (_Cancelled, sqlite3.Error, OSError):
                pass
            finally:
                wlock.release()
        maybe_schedule_maintenance(config_dir, min_interval_s=1.5)
    return results
