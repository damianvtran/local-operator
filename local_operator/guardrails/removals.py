"""Append-only receipts for observed directory removals, not attempted deletes.

The database lives beside the creation ledger, outside the session store. A
receipt carries filesystem facts and identifiers, never the call's source,
arguments, guard explanation, or Git status output.
"""

from __future__ import annotations

import ast
import logging
import os
import sqlite3
import stat
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from local_operator.guardrails import provenance as prov

if TYPE_CHECKING:
    from local_operator.guardrails.resolve import Target

logger = logging.getLogger(__name__)

# The collector exists only while the live checkpoint classifies this call.
# Previews/judges don't observe removals. Booleans mark proven worktree roots.
CANDIDATES: ContextVar[dict[str, bool] | None] = ContextVar("removal_candidates", default=None)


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
            for path, _ in matches or ():
                candidates.setdefault(path, False)
        else:
            candidates.setdefault(target.raw_path or target.path, target.worktree_remove)
    for path in python_paths:
        candidates.setdefault(path, False)
    if python_paths:
        reached_worktrees(prov.linked_worktrees_reached(python_paths) or ())


def python_removals(code: str, cwd: str | None) -> list[str]:
    """Observe literal rmtree operands only, never run or infer dynamic Python.

    Literal paths can be resolved before launching the interpreter. Calls in
    untaken branches are harmless candidates: only a disappearing directory
    is recorded. Relative literals inside code that changes cwd are skipped.
    """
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
        value = arg.value
        if os.path.isabs(value):
            paths.append(value)
        elif cwd and "chdir" not in code:
            paths.append(os.path.join(cwd, value))
    return paths


FILENAME = "removed.sqlite"
_SCHEMA = """CREATE TABLE IF NOT EXISTS removed (
    id INTEGER PRIMARY KEY, path TEXT NOT NULL, removed_at TEXT NOT NULL,
    acting_session TEXT, subagent_label TEXT, creating_owner TEXT,
    dirty INTEGER, untracked INTEGER, guard_decision TEXT NOT NULL,
    source TEXT NOT NULL
)"""


@dataclass(frozen=True)
class Observation:
    path: str
    creating_owner: str | None
    dirty: bool | None
    untracked: bool | None
    is_worktree: bool


def _path(state_root: Path | None) -> Path:
    return prov.ledger_path(state_root).with_name(FILENAME)


def snapshot(paths: dict[str, bool]) -> tuple[Observation, ...]:
    from local_operator.guardrails.classify import _MAX_OWN_CHECKED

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
        path = os.fspath(path)
        if not stat.S_ISDIR(os.lstat(path).st_mode):
            return None
        real = os.path.realpath(path)
    except (OSError, ValueError):
        return None
    if scrub(path) != path or scrub(real) != real:
        return None

    # Copies of the same creation row are stored under each eligible owner in
    # the family. The actual creating session is `creator`, not one of those
    # aliases. Require an exact, current-generation match, never an ancestor's
    # record or an old row for a now-reused path.
    creators = prov.recorded_creators(real, state_root=state_root)

    if not worktree and os.path.isfile(os.path.join(real, ".git")):
        # Unlike an ancestor reach query, this lookup starts at the exact
        # candidate. Its own common-dir registration must name this root.
        common = prov._common_dir(real)
        worktree = common is not None and real in prov._registered_worktrees(common)
    sessions = os.path.realpath(prov.ledger_path(state_root).parent.parent / "sessions")
    if not (worktree or session_directory or creators or real.startswith(sessions + os.sep)):
        return None
    dirty = untracked = None
    if worktree and read_git:
        # Porcelain v1 -z preserves newline/space names. A changed tracked
        # record and an untracked record are separate facts; renames may
        # carry a second filename and must not be parsed as a status record.
        status = prov._git(["status", "--porcelain=v1", "-z", "--untracked-files=normal"], real)
        if status is not None:
            dirty = untracked = False
            entries = iter(status.split("\0"))
            for entry in entries:
                if entry.startswith("?? "):
                    untracked = True
                elif len(entry) > 2 and entry[2] == " ":
                    dirty = True
                    if "R" in entry[:2] or "C" in entry[:2]:
                        next(entries, None)
    return Observation(
        real, creators[0] if len(creators) == 1 else None, dirty, untracked, worktree
    )


def _absent(path: str | Path) -> bool:
    try:
        os.lstat(path)
    except FileNotFoundError:
        return True
    except (OSError, ValueError):
        pass
    return False


def commit(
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
    now = datetime.now(timezone.utc).isoformat()
    rows = [
        (
            obs.path,
            now,
            acting_session,
            subagent_label,
            obs.creating_owner,
            obs.dirty,
            obs.untracked,
            guard_decision,
            source,
        )
        for obs in dict.fromkeys(observations)
        if _absent(obs.path) and (removed_at_path is None or _absent(removed_at_path))
    ]
    if not rows:
        return
    try:
        db = _path(state_root)
        db.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(db, timeout=prov._DB_TIMEOUT_S)) as conn, conn:
            conn.execute(_SCHEMA)
            conn.execute("CREATE INDEX IF NOT EXISTS removed_path ON removed(path)")
            conn.executemany(
                "INSERT INTO removed (path, removed_at, acting_session, subagent_label,"
                " creating_owner, dirty, untracked, guard_decision, source)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                rows,
            )
    except (OSError, sqlite3.Error):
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
    try:
        yield
    finally:
        if seen is not None:
            commit(
                (seen,),
                source=source,
                guard_decision="allow:policy",
                acting_session=actor,
                subagent_label=label,
                state_root=state_root,
                removed_at_path=Path(path) if moved_from is not None else None,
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
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        result = []
        for row in conn.execute(
            "SELECT path, removed_at, acting_session, subagent_label, creating_owner,"
            " dirty, untracked, guard_decision, source FROM removed"
            " WHERE path IN (?, ?) ORDER BY id DESC",
            (target, real),
        ):
            entry = dict(row)
            for key in ("dirty", "untracked"):
                if entry[key] is not None:
                    entry[key] = bool(entry[key])
            result.append(entry)
        return result
