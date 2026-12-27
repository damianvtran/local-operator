"""Optional full-journal topic matches for Chats, never a source of session rows.

The caller owns visibility and the physical generations it could read. A search
only consults a committed SQLite snapshot and queues missing generations. One
worker streams them independently, so even on a cold store the regular digest
and title search do not wait for the archives. Nothing here restores a journal,
hydrates an attachment or sends prose to an embedding service.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sqlite3
import stat
import threading
from collections.abc import Iterator
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path
from typing import BinaryIO

from local_operator import procstate
from local_operator.session import compression
from local_operator.session.search_relevance import (
    literal_s,
    query_terms,
    topic_words,
    word_forms,
)
from local_operator.sqlite_file_identity import decode_stat, encode_stat

_Source = tuple[Path, str | None, compression.JournalFileStamp]
SearchSources = dict[str, _Source]
#: ``mtime`` is ``None`` only for a damaged stored row, never for a source.
_Stamp = tuple[str, str | None, int, int | None, str]


def _index_path(config_dir: Path) -> Path:
    # v1 indexed raw Unicode with different word boundaries. A current file
    # stamp in that cache says nothing about the normalized postings below.
    return config_dir / "cache" / "chat-search" / "topics-v2.sqlite3"


def _fts_word(word: str) -> str:
    # Porter alone stems iOS to IO and news to new, even in quotes. Reserve
    # '_' (never emitted by topic_words) as an in-token suffix for literal S
    # on both sides, without sacrificing stemming or phrase offsets elsewhere.
    return word + "_" if literal_s(word) else word


def _fts_text(text: str) -> str:
    # A message populates only the prompt or the response, never both.
    return " ".join(map(_fts_word, topic_words(text))) if text else ""


def _stamp(source: _Source) -> _Stamp:
    path, codec, (dev, ino, size, mtime) = source
    # The database already belongs to one store and the key includes the sid.
    # Never pay to resolve every journal or invalidate it for a /var ->
    # /private/var alias when clients spell the same config root differently.
    return path.name, codec, size, mtime, f"{dev}:{ino}"


def _read_stamp(path: str, codec: str | None, size: int, mtime: object, identity: str) -> _Stamp:
    # Keep the manifest and the writer's transactional recheck in native
    # nanoseconds, including FILETIMEs that predate SQLite's int64 range.
    try:
        native = decode_stat(mtime)
    except sqlite3.DataError:
        # Equal to no source's stamp (any integer could be a real mtime), so
        # only this source is reindexed and its row replaced. Raising here
        # would end every refresh before it could repair the row.
        native = None
    return os.path.basename(path), codec, size, native, identity


def _manifest(db: sqlite3.Connection) -> dict[str, _Stamp]:
    return {
        sid: _read_stamp(path, codec, size, mtime, identity)
        for sid, path, codec, size, mtime, identity in db.execute(
            "SELECT sid, path, codec, size, mtime, identity FROM sources"
        )
    }


def _message(line: bytes) -> tuple[str, str] | None:
    # Cheap negative for the dominant tool dumps and housekeeping records. A
    # nested role is not evidence: only the parsed envelope can admit prose.
    if b'"user"' not in line and b'"assistant"' not in line:
        return None
    try:
        entry = json.loads(line)
    except (ValueError, RecursionError):
        return None  # an invalid record needn't hide later, complete messages
    if not isinstance(entry, dict) or entry.get("type") != "message":
        return None
    payload = entry.get("payload")
    if not isinstance(payload, dict) or payload.get("kind", "message") != "message":
        return None
    role = payload.get("role")
    if role not in ("user", "assistant") or payload.get("custom_type"):
        return None
    if any(
        isinstance(obj, dict) and (obj.get("hidden") or obj.get("injected"))
        for obj in (entry, payload, payload.get("provider_payload"))
    ):
        return None
    content = payload.get("content")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        # encode_message_payload omits the default type on text blocks. Never
        # take captions, reasoning, tool arguments, or any attachment bytes.
        text = "".join(
            part["text"]
            for part in content
            if isinstance(part, dict)
            and part.get("type", "text") == "text"
            and not part.get("hidden")
            and isinstance(part.get("text"), str)
        )
    else:
        return None
    if not text:
        return None

    from local_operator.harness import rows

    # Notice detection expects the ID on the row and the list-of-blocks
    # rendering, even on older journals that stored content as a bare string.
    row = {**payload, "id": entry.get("id"), "content": [{"text": text}]}
    if (
        not rows.is_visible_transcript_row({**entry, "payload": row})
        or rows.is_harness_notice_row(row)
        or rows.is_harness_chrome(text)
    ):
        return None
    text = rows.user_row_text(text) if role == "user" else rows.assistant_row_text(text)
    if not text:
        return None
    return (text, "") if role == "user" else ("", text)


def _messages(reader: BinaryIO, size: int | None) -> Iterator[tuple[str, str]]:
    # Reuse the transcript scanner's row budget. Discard a huge media/tool
    # record through its newline, never a whole suffix of the conversation.
    from local_operator.session.transcript_index import _MAX_KEPT_LINE_BYTES

    while size is None or size > 0:
        _yield_to_search()
        limit = _MAX_KEPT_LINE_BYTES if size is None else min(_MAX_KEPT_LINE_BYTES, size)
        line = reader.readline(limit)
        if not line:
            if size:
                raise EOFError("journal shortened during search indexing")
            break
        if size is not None:
            size -= len(line)
        if not line.endswith(b"\n") and len(line) == _MAX_KEPT_LINE_BYTES:
            while line and not line.endswith(b"\n") and size != 0:
                _yield_to_search()
                limit = _MAX_KEPT_LINE_BYTES if size is None else min(_MAX_KEPT_LINE_BYTES, size)
                line = reader.readline(limit)
                if size is not None:
                    size -= len(line)
            continue
        message = _message(line)
        if message:
            yield message


def _private_file(path: Path) -> bool:
    # SQLite's WAL and shared-memory files inherit the database permissions.
    # Don't open a link or adopt an unrelated, permissive database as our own.
    directory = path.parent.lstat()
    info = path.lstat()
    if not (stat.S_ISDIR(directory.st_mode) and stat.S_ISREG(info.st_mode) and info.st_nlink == 1):
        return False
    if not procstate.is_windows():
        return not (directory.st_mode | info.st_mode) & 0o077
    # Windows reports group and other bits on EVERY file, so testing them there
    # refused the index lop had just made itself and search always came back empty.
    # Who may read it is in the access list. A junction is a link that lstat calls
    # a directory, so it is refused by name.
    from local_operator.operator.trust import private_path_refusal

    return not os.path.isjunction(path.parent) and not (
        private_path_refusal("search index directory", path.parent)
        or private_path_refusal("search index", path)
    )


def _create(db: sqlite3.Connection) -> None:
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    # Modern SQLite needs only postings, not a second copy of the prose, to
    # support DELETE. Older FTS5 (notably distro Python) needs its content table.
    options = ",content='',contentless_delete=1" if sqlite3.sqlite_version_info >= (3, 43) else ""
    db.executescript(f"""
        CREATE VIRTUAL TABLE IF NOT EXISTS terms USING fts5(
            prompt, response, tokenize='porter unicode61 tokenchars ''_'''{options});
        CREATE TABLE IF NOT EXISTS docs(rowid INTEGER PRIMARY KEY, sid TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS docs_by_session ON docs(sid);
        CREATE TABLE IF NOT EXISTS sources(
            sid TEXT PRIMARY KEY, path TEXT, codec TEXT, size INTEGER, mtime INTEGER,
            identity TEXT, boundary BLOB);
        """)


def _remove(db: sqlite3.Connection, sid: str) -> None:
    db.execute("DELETE FROM terms WHERE rowid IN (SELECT rowid FROM docs WHERE sid=?)", (sid,))
    db.execute("DELETE FROM docs WHERE sid=?", (sid,))
    db.execute("DELETE FROM sources WHERE sid=?", (sid,))


def _boundary(raw: BinaryIO, size: int) -> bytes | None:
    # Journals append on the same descriptor; compactions replace by rename.
    # Verify one I/O block at the cut too (truncate + regrow, recycled inode).
    # No newline means the last record may be torn: never resume past it.
    start = max(0, size - io.DEFAULT_BUFFER_SIZE)
    raw.seek(start)
    tail = raw.read(size - start)
    return hashlib.sha256(tail).digest() if tail.endswith(b"\n") else None


def _index(db: sqlite3.Connection, sid: str, source: _Source) -> None:
    from local_operator.resume import is_user_session
    from local_operator.session.side_conversations import is_side
    from local_operator.session.temporary import is_marked_path

    path, codec, approved = source
    with path.open("rb") as raw, db:
        # A second writer may have published a newer stamp while we waited.
        db.execute("BEGIN IMMEDIATE")
        # Only this generation passed the caller's visibility checks. The path
        # may now contain a later, temporary conversation or a private suffix.
        # Wait for a fresh eligible scan rather than adopting the new bytes.
        info = os.fstat(raw.fileno())
        if compression.journal_file_stamp(info) != approved:
            return
        # Marks can also race the listing's file probe. Recheck only the
        # journal about to be ingested, never the whole store on the UI path.
        if is_marked_path(path.parent) or is_side(path.parent) or not is_user_session(path.parent):
            return
        size = info.st_size
        stamp = _stamp(source)
        previous = db.execute(
            "SELECT path,codec,size,mtime,identity,boundary FROM sources WHERE sid=?", (sid,)
        ).fetchone()
        if previous:
            previous = (*_read_stamp(*previous[:5]), previous[5])
        if previous and previous[:5] == stamp:
            return
        offset = 0
        if (
            previous
            and codec is None
            and previous[:2] == stamp[:2]
            and previous[4] == stamp[4]
            and previous[2] < size
            and previous[5] is not None
            and previous[5] == _boundary(raw, previous[2])
        ):
            offset = previous[2]
        else:
            _remove(db, sid)
        boundary = _boundary(raw, size) if codec is None else None
        raw.seek(offset)
        stream = (
            compression._open_archive_reader(path, codec, source=raw)
            if codec is not None
            else nullcontext(raw)
        )
        with stream as reader:
            for message in _messages(reader, size - offset if codec is None else None):
                db.execute("INSERT INTO docs(sid) VALUES (?)", (sid,))
                db.execute(
                    "INSERT INTO terms(rowid,prompt,response) VALUES (last_insert_rowid(),?,?)",
                    (_fts_text(message[0]), _fts_text(message[1])),
                )
        # Keep a completed *prefix* at the original stamp even when a hot
        # writer has moved past us. The next query can extend it cheaply but
        # cannot return it as current. Never carry it over a rotation/delete.
        observed = compression.observe_transcript_source(path.parent)
        if not observed or observed[0] != path.name or not os.path.samestat(observed[1], info):
            db.rollback()
            return
        if compression.journal_file_stamp(observed[1]) != approved:
            if not (observed[1].st_size > size and boundary and boundary == _boundary(raw, size)):
                db.rollback()
                return
        name, codec, size, _, identity = stamp
        db.execute(
            "INSERT OR REPLACE INTO sources VALUES (?,?,?,?,?,?,?)",
            (sid, name, codec, size, encode_stat(approved[3]), identity, boundary),
        )


def _deleted(path: Path, missing: set[str]) -> set[str]:
    try:
        return missing.difference(os.listdir(path.parents[2] / "sessions"))
    except FileNotFoundError:
        return missing
    except OSError:
        return set()  # a failed listing is not evidence of deletion


def _refresh(path: Path, sources: SearchSources) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    except FileExistsError:
        pass
    if not _private_file(path):
        return
    with closing(sqlite3.connect(path)) as db:
        _create(db)
        known = _manifest(db)
        # A narrow view (e.g. the archive toggle) isn't evidence of deletion.
        # Recheck names before reclaiming anything; never open paths from SQL.
        missing = known.keys() - sources.keys()
        if missing:
            with db:
                for sid in _deleted(path, missing):
                    _remove(db, sid)
        for sid, source in sources.items():
            if known.get(sid) == _stamp(source):
                continue
            _yield_to_search()
            try:
                _index(db, sid, source)
            except Exception:  # codec-specific errors must not strand the rest of the queue
                continue


_lock = threading.Lock()
_index_run_lock = threading.Lock()
_index_run_lock = threading.Lock()
_pending: dict[Path, SearchSources] = {}
_worker: threading.Thread | None = None
_searches = 0
_gate: threading.Event | None = None


@contextmanager
def foreground() -> Iterator[None]:
    """Let the foreground scan run without competing for the GIL on every stat."""
    global _searches, _gate
    with _lock:
        _searches += 1
        if _gate is None:
            _gate = threading.Event()
    try:
        yield
    finally:
        # Wake on the NEXT completion, not the last: even overlapping searches
        # let the worker advance. No foreground caller waits for the worker.
        with _lock:
            _searches -= 1
            assert _gate is not None
            _gate.set()
            _gate = threading.Event() if _searches else None


def _yield_to_search() -> None:
    # Snapshot the specific event. It stays signalled even if another search
    # starts before wait(). A WAL writer never holds a lock a reader needs.
    gate = _gate
    if gate is not None:
        gate.wait()


def _run() -> None:
    global _worker
    while True:
        with _lock:
            if not _pending:
                # Publish idle under the enqueue lock: no lost last wake-up.
                _worker = None
                return
            path = next(iter(_pending))
            sources = _pending.pop(path)
        try:
            with _index_run_lock:
                _refresh(path, sources)
        except (OSError, sqlite3.Error, ValueError, TypeError):
            # Read-only store, disk full or no FTS5: the main search still
            # works. A future search can retry without a poisoned ready bit.
            continue


def _schedule(path: Path, sources: SearchSources) -> None:
    global _worker
    with _lock:
        # One pending generation per journal, not one corpus per keystroke.
        # Merge instead of replacing: concurrent callers may have narrower views.
        _pending.setdefault(path, {}).update(sources)
        if _worker is None:
            thread = threading.Thread(target=_run, name="chat-search-index", daemon=True)
            try:
                thread.start()
            except RuntimeError:
                # Shutdown or out of threads; leave the work retryable.
                return
            _worker = thread


def index_sources_now(config_dir: Path, sources: SearchSources) -> None:
    """Synchronously index a bounded batch of approved journal generations.

    Store search calls this for newly discovered session directories (and a
    small set of changed candidates) so full-journal FTS recall and ``sources``
    stamps exist BEFORE the first query returns — zero sleeps and no race with
    the background worker. Shares ``_index_run_lock`` with ``_run`` so only one
    ``_refresh`` runs per process at a time, and skips generations already in
    ``sources`` by manifest equality.
    """
    if not sources:
        return
    with _index_run_lock:
        try:
            _refresh(_index_path(config_dir), sources)
        except (OSError, sqlite3.Error, ValueError, TypeError):
            # Cache failure degrades to title/head recall, never breaks search.
            return


def drain() -> None:
    """Wait for queued index work (offline measurements/tests, never the UI)."""
    while True:
        with _lock:
            thread = _worker
        if thread is None:
            return
        thread.join()


def schedule_index(config_dir: Path, sources: SearchSources) -> None:
    """Queue full-journal generations for background indexing without querying.

    Store search reads ``terms`` directly with its own bounded SQL rather than
    ``deep_matches`` (whose manifest/stamp gate and GROUP BY scoring are a
    different contract). It still drives background ingestion through the one
    incremental indexer here so ``drain()`` synchronizes tests and operators and
    a second full-journal parser never competes with it.
    """
    # Even an empty mapping runs ``_refresh``'s ``_deleted`` reclamation pass.
    _schedule(_index_path(config_dir), sources)


def _scores(db: sqlite3.Connection, ready: set[str], query: str) -> dict[str, float]:
    # Same bound as the desktop search route. Decline oversized input instead
    # of clipping a required term and silently broadening a query.
    if len(query) > 256:
        return {}
    terms = query_terms(query)
    if not terms:
        return {}
    # query_terms emits alphanumeric words only. Quote even operator names;
    # require every term within ONE message, never across unrelated turns.
    # Porter handles icons/icon but stems status/statuses and irregular
    # plurals differently. Expand only within that word's required group.
    groups = [
        "(" + " OR ".join(f'"{_fts_word(word)}"' for word in sorted(word_forms(term))) + ")"
        for term in terms
    ]
    expressions = [" AND ".join(groups)]
    if len(terms) > 1:
        expressions.append('"' + " ".join(map(_fts_word, terms)) + '"')
    scores = {}
    for tier, expression in enumerate(expressions):
        hits = db.execute(
            "SELECT docs.sid, -min(rank) FROM terms JOIN docs ON docs.rowid=terms.rowid "
            "WHERE terms MATCH ? AND rank MATCH 'bm25(5.0,1.0)' GROUP BY docs.sid",
            (expression,),
        )
        for sid, score in hits:
            if sid in ready:
                scores[sid] = tier + score / (1 + score)
        if not scores:
            break
    return scores


def deep_matches(config_dir: Path, sources: SearchSources, query: str) -> dict[str, float]:
    """Best user-weighted message in (0, 1); adjacent multi-word phrase in (1, 2)."""

    path = _index_path(config_dir).absolute()
    try:
        if not _private_file(path):
            return {}
        # Use a single snapshot for the manifest and postings. A zero timeout
        # lost 9/200 concurrent reads to WAL setup/teardown; 1,200 synthetic
        # opens at 4/8 readers took 0.57/1.19 ms median, 24.45 ms max. Bound
        # lock contention here, not at SQLite's 5-second writer default.
        uri = f"{path.as_uri()}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=0.025)) as db:
            db.execute("BEGIN")
            known = _manifest(db)
            ready = {sid for sid, source in sources.items() if known.get(sid) == _stamp(source)}
            missing = known.keys() - sources.keys()
            if len(ready) != len(sources) or (missing and _deleted(path, missing)):
                _schedule(path, sources)
            return _scores(db, ready, query) if ready else {}
    except (OSError, sqlite3.Error, ValueError, TypeError, RuntimeError):
        if sources:
            _schedule(path, sources)
        return {}
