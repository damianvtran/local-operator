"""Append-only receipts for observed directory removals, not attempted deletes.

The database lives beside the creation ledger, outside the session store. A
receipt carries filesystem facts and identifiers, never the call's source,
arguments, guard explanation, or Git status output.
"""

from __future__ import annotations

import ast
import logging
import sqlite3
import stat
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from local_operator.guardrails import hostpath
from local_operator.guardrails import provenance as prov
from local_operator.guardrails.hostpath import os
from local_operator.sqlite_file_identity import encode_stat

if TYPE_CHECKING:
    from local_operator.guardrails.resolve import Target

logger = logging.getLogger(__name__)

# The collector exists only while the live checkpoint classifies this call.
# Previews/judges don't observe removals. Booleans mark proven worktree roots.
CANDIDATES: ContextVar[dict[str, bool] | None] = ContextVar("removal_candidates", default=None)
RECURSIVE: ContextVar[set[str] | None] = ContextVar("recursive_removal_paths", default=None)


@dataclass
class Settlement:
    finish: Callable[[], None]
    deferred: bool = False


CURRENT_SETTLEMENT: ContextVar[Settlement | None] = ContextVar("removal_settlement", default=None)


def reached_worktrees(paths: Iterable[str]) -> None:
    if (candidates := CANDIDATES.get()) is not None:
        candidates.update(dict.fromkeys(paths, True))


def capture_targets(
    targets: Sequence[Target], python_paths: Sequence[str], *, globstar: bool
) -> None:
    if (candidates := CANDIDATES.get()) is None:
        return
    from local_operator.guardrails.classify import _expand_glob

    recursive = RECURSIVE.get()
    for target in targets:
        if (
            target.op != "delete"
            or target.selected
            or not target.path
            or target.credential_derived
            or target.credential_value
            or target.opaque
            or target.unknown_cwd
            or target.unpinned
            or target.critical_only
        ):
            continue
        if target.pattern is not None:
            matches = _expand_glob(target.pattern, globstar=globstar)
            paths = [path for path, _ in matches or ()]
        else:
            paths = [target.raw_path or target.path]
        for path in paths:
            candidates.setdefault(path, target.worktree_remove)
            if recursive is not None and target.recursive_delete:
                recursive.add(path)
    for path in python_paths:
        candidates.setdefault(path, False)
        if recursive is not None:
            # Literal rmtree has the same recursive effect as a resolved rm -r.
            recursive.add(path)
    if python_paths:
        reached_worktrees(prov.linked_worktrees_reached(python_paths) or ())


def python_removals(code: str, cwd: str | None) -> list[str]:
    """Observe literal rmtree operands only, never run or infer dynamic Python.

    Literal paths can be resolved before launching the interpreter. Calls in
    untaken branches are harmless candidates: only a disappearing directory
    is recorded. Relative literals inside code that changes cwd are skipped.
    """
    return [
        hostpath.internal(path) if os.path.isabs(path) else os.path.join(cwd or "", path)
        for path in python_literals(code)
        if os.path.isabs(path) or (cwd is not None and "chdir" not in code)
    ]


def python_literals(code: str) -> list[str]:
    """The ``rmtree`` operands as written: ``harness.loop`` joins them to the
    worker's cwd with the host's own ``os.path``, so they keep its spelling."""
    if "rmtree" not in code:
        return []
    try:
        tree = ast.parse(code)
    except (ValueError, SyntaxError, RecursionError):
        return []
    modules = {"shutil"}
    functions: set[str] = set()
    paths: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(imp.asname or imp.name for imp in node.names if imp.name == "shutil")
        elif isinstance(node, ast.ImportFrom) and node.module == "shutil" and not node.level:
            functions.update(imp.asname or imp.name for imp in node.names if imp.name == "rmtree")
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or any(
            kw.arg in (None, "dir_fd") for kw in node.keywords
        ):
            continue
        func = node.func
        qualified = (
            isinstance(func, ast.Attribute)
            and func.attr == "rmtree"
            and isinstance(func.value, ast.Name)
            and func.value.id in modules
        )
        if not qualified and not (isinstance(func, ast.Name) and func.id in functions):
            continue
        arg = (
            node.args[0]
            if node.args
            else next((kw.value for kw in node.keywords if kw.arg == "path"), None)
        )
        if (
            not isinstance(arg, ast.Constant)
            or not isinstance(arg.value, str)
            or not arg.value
            or "\0" in arg.value
        ):
            continue
        paths.append(arg.value)
    return paths


FILENAME = "removed.sqlite"
_SCHEMA = """CREATE TABLE IF NOT EXISTS removed (
    id INTEGER PRIMARY KEY, path TEXT NOT NULL, removed_at TEXT NOT NULL,
    acting_session TEXT, subagent_label TEXT, creating_owner TEXT,
    dirty INTEGER, untracked INTEGER, guard_decision TEXT NOT NULL,
    source TEXT NOT NULL, claim_group TEXT NOT NULL UNIQUE
)"""
_CLAIMS_SCHEMA = """CREATE TABLE IF NOT EXISTS removal_claims (
    token TEXT NOT NULL, path TEXT NOT NULL, dev INTEGER NOT NULL,
    ino INTEGER NOT NULL, birth INTEGER NOT NULL, claim_group TEXT NOT NULL,
    ambiguous INTEGER NOT NULL, pid INTEGER NOT NULL, PRIMARY KEY (token, path)
)"""


@dataclass(frozen=True)
class Observation:
    path: str
    creating_owner: str | None
    dirty: bool | None
    untracked: bool | None
    is_worktree: bool
    generation: tuple[int, int, int]


def _generation(st: os.stat_result) -> tuple[int, int, int]:
    return st.st_dev, st.st_ino, prov.creation_stamp(st)


def _path(state_root: Path | None) -> Path:
    return prov.ledger_path(state_root).with_name(FILENAME)


def is_linked_worktree(path: str) -> bool:
    if not os.path.isfile(os.path.join(path, ".git")):
        return False
    common = prov._common_dir(path)
    return common is not None and path in prov._registered_worktrees(common)


def change_flags(path: str) -> tuple[bool | None, bool | None]:
    # Porcelain -z keeps a rename's extra filename out of the status parser.
    status = prov._git_quiet(["status", "--porcelain=v1", "-z", "--untracked-files=normal"], path)
    if status is None:
        return None, None
    dirty = untracked = False
    entries = iter(status.split("\0"))
    for entry in entries:
        if entry.startswith("?? "):
            untracked = True
        elif len(entry) > 2 and entry[2] == " ":
            dirty = True
            if "R" in entry[:2] or "C" in entry[:2]:
                next(entries, None)
    return dirty, untracked


def snapshot(paths: dict[str, bool], recursive: Iterable[str] = ()) -> tuple[Observation, ...]:
    from local_operator.guardrails.classify import _GLOB_CAP, _MAX_OWN_CHECKED
    from local_operator.secrets.runtime import scrub

    roots = {
        os.path.realpath(p)
        for p in recursive
        if os.path.isdir(p)
        and (not os.path.islink(p) or p.endswith(os.sep))
        and scrub(p) == p
        and scrub(os.path.realpath(p)) == os.path.realpath(p)
    }
    # Same breadth as the existing glob cap. Only read row keys in each
    # explicit root's index range; do not walk the directory or the ledger.
    top = sorted(p for p in roots if not any(str(q) in roots for q in PurePosixPath(p).parents))
    paths = {**dict.fromkeys(prov.recorded_descendant_paths(top, limit=_GLOB_CAP), False), **paths}
    observations: dict[str, Observation] = {}
    worktrees = 0
    for path, worktree in paths.items():
        # Bound Git subprocesses by the existing reached-tree lookup cap.
        # Beyond it we still know what vanished; only the status is unknown.
        seen = observe(path, worktree=worktree, read_git=worktrees < _MAX_OWN_CHECKED)
        if seen is not None:
            worktrees += seen.is_worktree
            observations.setdefault(seen.path, seen)
    return tuple(observations.values())


def observe(
    path: str | Path,
    *,
    state_root: Path | None = None,
    worktree: bool = False,
    session_directory: bool = False,
    read_git: bool = True,
) -> Observation | None:
    """Pin an existing directory; never mistake unlinking a symlink for its removal."""
    from local_operator.secrets.runtime import scrub

    try:
        path = hostpath.internal(os.fspath(path))
        st = prov._lstat(path)
        if not stat.S_ISDIR(st.st_mode):
            return None
        real = prov._real(path)
    except (OSError, ValueError):
        return None
    if scrub(path) != path or scrub(real) != real:
        return None

    # Copies of the same creation row are stored under each eligible owner in
    # the family. The actual creating session is `creator`, not one of those
    # aliases. Require an exact, current-generation match, never an ancestor's
    # record or an old row for a now-reused path.
    worktree = worktree or is_linked_worktree(real)
    creators = prov.recorded_creators(real, state_root=state_root, worktree_generation=worktree)
    sessions = prov._real(os.fspath(prov.ledger_path(state_root).parent.parent / "sessions"))
    if not (worktree or session_directory or creators or real.startswith(sessions + "/")):
        return None
    dirty, untracked = change_flags(real) if worktree and read_git else (None, None)
    return Observation(
        real,
        creators[0] if len(creators) == 1 else None,
        dirty,
        untracked,
        worktree,
        _generation(st),
    )


def _absent(path: str | Path) -> bool:
    try:
        prov._lstat(os.fspath(path))
    except FileNotFoundError:
        return True
    except (OSError, ValueError):
        pass
    return False


_VERIFIED_AUDIT_LOCK = threading.Lock()
_VERIFIED_AUDIT_MAXSIZE = 32
_VERIFIED_AUDIT_INODES: OrderedDict[tuple[str, int, int], int] = OrderedDict()


def _audit_inode_key(path: Path) -> tuple[tuple[str, int, int] | None, bool]:
    try:
        st = os.stat(path)
    except OSError:
        return None, False
    return (os.path.realpath(os.fspath(path)), st.st_dev, st.st_ino), st.st_size > 0


def _verified_audit_get(key: tuple[str, int, int]) -> int | None:
    with _VERIFIED_AUDIT_LOCK:
        version = _VERIFIED_AUDIT_INODES.get(key)
        if version is not None:
            _VERIFIED_AUDIT_INODES.move_to_end(key)
        return version


def _verified_audit_set(key: tuple[str, int, int], schema_version: int) -> None:
    if schema_version <= 0:
        return
    with _VERIFIED_AUDIT_LOCK:
        _VERIFIED_AUDIT_INODES[key] = schema_version
        _VERIFIED_AUDIT_INODES.move_to_end(key)
        while len(_VERIFIED_AUDIT_INODES) > _VERIFIED_AUDIT_MAXSIZE:
            _VERIFIED_AUDIT_INODES.popitem(last=False)


def _verified_audit_discard(key: tuple[str, int, int]) -> None:
    with _VERIFIED_AUDIT_LOCK:
        _VERIFIED_AUDIT_INODES.pop(key, None)


def _open_audit(state_root: Path | None) -> sqlite3.Connection:
    db = _path(state_root)
    db.parent.mkdir(parents=True, exist_ok=True)
    inode_key, non_empty = _audit_inode_key(db)
    if inode_key is not None and not non_empty:
        _verified_audit_discard(inode_key)
    conn = sqlite3.connect(db, timeout=prov._DB_TIMEOUT_S)
    try:
        conn.execute(f"PRAGMA busy_timeout={int(round(prov._DB_TIMEOUT_S * 1000))}")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA temp_store=MEMORY")
        if inode_key is not None and non_empty:
            cached_version = _verified_audit_get(inode_key)
            if cached_version is not None:
                current_version = int(conn.execute("PRAGMA schema_version").fetchone()[0])
                if current_version == cached_version and current_version > 0:
                    return conn
                _verified_audit_discard(inode_key)
        wal_ok = False
        try:
            wal_row = conn.execute("PRAGMA journal_mode=WAL").fetchone()
            wal_ok = wal_row is not None and str(wal_row[0]).lower() == "wal"
        except sqlite3.OperationalError:
            wal_ok = False
        conn.execute(_SCHEMA)
        conn.execute(_CLAIMS_SCHEMA)
        conn.execute("CREATE INDEX IF NOT EXISTS removed_path ON removed(path)")
        conn.execute("CREATE INDEX IF NOT EXISTS removal_claim_path ON removal_claims(path)")
        if conn.in_transaction:
            conn.commit()
        if wal_ok:
            verified_key, verified_non_empty = _audit_inode_key(db)
            if verified_key is not None and verified_non_empty:
                schema_version = int(conn.execute("PRAGMA schema_version").fetchone()[0])
                _verified_audit_set(verified_key, schema_version)
    except BaseException:
        if inode_key is not None:
            _verified_audit_discard(inode_key)
        conn.close()
        raise
    return conn


def _pid_gone(pid: int) -> bool:
    from local_operator.procstate import pid_alive

    # Only retire a claim on proven death; os.kill(pid, 0) is not a probe
    # on Windows and can terminate the process that still owns the claim.
    return not pid_alive(pid)


def claim(observations: Iterable[Observation], *, state_root: Path | None = None) -> str | None:
    """Register the contender immediately before the executor can mutate a path.

    Recheck existence in the writer transaction: a late no-op must not join a
    settled removal or create another receipt. On Linux root ctime may move
    during a recursive deletion; an already active same-inode claim is then
    ambiguous rather than being split into two apparently independent removals.
    """
    token = uuid.uuid4().hex
    try:
        with closing(_open_audit(state_root)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            for obs in observations:
                try:
                    current = prov._lstat(obs.path)
                except OSError:
                    continue
                if _generation(current) != obs.generation or not stat.S_ISDIR(current.st_mode):
                    continue
                dev, ino, stamp = obs.generation
                # A zero birth stamp matches only active same-inode claims on
                # platforms without stable directory birth time.
                birth = stamp if getattr(current, "st_birthtime", 0) else 0
                # The active lookup and the new claim must use identical keys,
                # including on volumes with unsigned serials or wider file IDs.
                # Rows hold the host's spelling: people and other packages read
                # them, and :func:`history` looks a path up as it was typed.
                row_path = hostpath.native(obs.path)
                identity = (row_path, encode_stat(dev), encode_stat(ino), encode_stat(birth))
                active = conn.execute(
                    "SELECT token, claim_group, pid FROM removal_claims AS active"
                    f" WHERE {prov._path_column(obs.path)}=? AND dev=? AND ino=? AND birth=?"
                    " AND NOT EXISTS"
                    " (SELECT 1 FROM removed WHERE claim_group=active.claim_group)",
                    identity,
                ).fetchall()
                live: list[str] = []
                for other, group, pid in active:
                    if _pid_gone(pid):
                        conn.execute(
                            "DELETE FROM removal_claims WHERE token=? AND path=?", (other, row_path)
                        )
                    else:
                        live.append(group)
                group = live[0] if live else uuid.uuid4().hex
                if live:
                    conn.execute(
                        "UPDATE removal_claims SET ambiguous=1 WHERE claim_group=?", (group,)
                    )
                conn.execute(
                    "INSERT INTO removal_claims VALUES (?,?,?,?,?,?,?,?)",
                    (token, *identity, group, bool(live), os.getpid()),
                )
        return token
    except (OSError, sqlite3.Error, ValueError):
        logger.warning("removal audit claimant unavailable", exc_info=True)
        return None


def commit(
    token: str | None,
    observations: Iterable[Observation],
    *,
    source: str,
    guard_decision: str,
    acting_session: str | None = None,
    subagent_label: str | None = None,
    state_root: Path | None = None,
    removed_at_path: Path | None = None,
) -> None:
    """Write only paths actually absent afterward, even after a partial failure.

    A policy can stage a directory in quarantine before deleting it. In that
    case verify the removal there, but retain the original path in the receipt.
    A replacement or inaccessible path is not proof of absence.
    """
    if token is None:
        return
    now = datetime.now(timezone.utc).isoformat()
    try:
        with closing(_open_audit(state_root)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            claims = dict(
                (path, (group, ambiguous))
                for path, group, ambiguous in conn.execute(
                    "SELECT path, claim_group, ambiguous FROM removal_claims WHERE token=?",
                    (token,),
                )
            )
            for obs in observations:
                claimed_path = hostpath.native(os.fspath(removed_at_path or obs.path))
                if (
                    claimed_path not in claims
                    or not _absent(obs.path)
                    or (removed_at_path is not None and not _absent(removed_at_path))
                ):
                    continue
                group, ambiguous = claims[claimed_path]
                # First observed absence wins; overlapping calls cannot prove
                # whose effect it was, so none gets attributed, even if one
                # settles later. The receipt is immutable once published.
                conn.execute(
                    "INSERT INTO removed (path, removed_at, acting_session, subagent_label,"
                    " creating_owner, dirty, untracked, guard_decision, source, claim_group)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?) ON CONFLICT(claim_group) DO NOTHING",
                    (
                        hostpath.native(obs.path),
                        now,
                        None if ambiguous else acting_session,
                        None if ambiguous else subagent_label,
                        obs.creating_owner,
                        obs.dirty,
                        obs.untracked,
                        "unknown" if ambiguous else guard_decision,
                        "overlap" if ambiguous else source,
                        group,
                    ),
                )
            conn.execute("DELETE FROM removal_claims WHERE token=?", (token,))
    except (OSError, sqlite3.Error, ValueError):
        # This audit is not an admission control, particularly after a real
        # deletion. Do not turn a completed cleanup into a retryable failure.
        logger.warning("removal audit record unavailable", exc_info=True)


def _subprocess_actor(state_root: Path | None) -> tuple[str | None, str | None]:
    from local_operator.resume import ORIGIN_SUBAGENT
    from local_operator.secrets.access import SESSION_ID_ENV
    from local_operator.secrets.runtime import scrub

    # Same audit-only attribution as the subprocess secret-access receipt. It
    # never authorizes a cleanup. A scheduler or terminal has no acting session.
    session = os.environ.get(SESSION_ID_ENV, "")
    if (
        not session
        or scrub(session) != session
        or any(c not in "0123456789abcdefABCDEF" for c in session)
    ):
        return None, None
    origin = prov.read_origin(prov.ledger_path(state_root).parent.parent, session) or {}
    label = origin.get("label")
    return session, (
        label
        if origin.get("origin") == ORIGIN_SUBAGENT
        and isinstance(label, str)
        and label
        and scrub(label) == label
        else None
    )


@contextmanager
def audited_removal(
    path: str | Path,
    *,
    source: str,
    state_root: Path | None = None,
    worktree: bool = False,
    session_directory: bool = False,
    moved_from: Observation | None = None,
) -> Iterator[None]:
    """Wrap already-admitted disk and session policy removers, not their previews."""
    seen = moved_from or observe(
        path, state_root=state_root, worktree=worktree, session_directory=session_directory
    )
    actor, label = _subprocess_actor(state_root) if seen is not None else (None, None)
    current = (
        observe(path, state_root=state_root, session_directory=True, read_git=False)
        if (moved_from is not None)
        else seen
    )
    # A handoff claims the real quarantine generation before rmtree but its
    # receipt answers for the original path, not the temporary landing.
    token = claim((current,), state_root=state_root) if current is not None else None
    try:
        yield
    finally:
        if seen is not None:
            commit(
                token,
                (seen,),
                source=source,
                guard_decision="allow:policy",
                acting_session=actor,
                subagent_label=label,
                state_root=state_root,
                removed_at_path=(
                    hostpath.host_file(current.path) if moved_from is not None and current else None
                ),
            )


def history(path: str | Path, *, state_root: Path | None = None) -> list[dict[str, object]]:
    """Exact path lookup, newest first, without creating or changing the store."""
    db = _path(state_root)
    if not db.exists():
        return []
    # The final component normally no longer exists. Keep its lexical
    # spelling, resolving parent links as they exist at query time.
    target = os.path.abspath(os.path.expanduser(path))
    real = os.path.join(os.path.realpath(os.path.dirname(target)), os.path.basename(target))
    with closing(
        sqlite3.connect(db.absolute().as_uri() + "?mode=ro", uri=True, timeout=prov._DB_TIMEOUT_S)
    ) as conn:
        conn.execute(f"PRAGMA busy_timeout={int(round(prov._DB_TIMEOUT_S * 1000))}")
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.row_factory = sqlite3.Row
        result = []
        for row in conn.execute(
            "SELECT path, removed_at, acting_session, subagent_label, creating_owner,"
            " dirty, untracked, guard_decision, source FROM removed"
            f" WHERE {prov._path_column(target, real)} IN (?, ?) ORDER BY id DESC",
            (hostpath.native(target), hostpath.native(real)),
        ):
            entry = dict(row)
            for key in ("dirty", "untracked"):
                if entry[key] is not None:
                    entry[key] = bool(entry[key])
            result.append(entry)
        return result
