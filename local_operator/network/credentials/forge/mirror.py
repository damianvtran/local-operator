"""Bare mirrors on the owner, and the two read verbs served from them.

``git_refs`` lists the forge's refs and ``git_fetch`` builds one pack from what the borrower
wants and has. A mirror is a cache: made on first use, brought up to date from the forge before
every use, and safe to delete at any time nobody holds its lock.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from local_operator.atomic_files import atomic_write_text
from local_operator.network.credentials.forge import facts as facts_mod
from local_operator.network.credentials.forge import gate, gitexec
from local_operator.network.credentials.forge.errors import ForgeRefusal
from local_operator.network.credentials.forge.gitexec import OID, OwnerGit
from local_operator.network.credentials.forge.jobs import forge_root
from local_operator.network.credentials.forge.workers import ForgeWorker

logger = logging.getLogger(__name__)

MAX_TOTAL_BYTES = 5 * 1024**3
#: Every fetch adds a pack; past this many, lookups slow down and it is worth combining them.
MAX_PACKS = 40
#: Per request. The borrower splits a larger clone into several.
MAX_WANTS = 5000
MAX_HAVES = 5000
MAX_EXTRA_REFS = 200

_EXTRA_REF = re.compile(r"refs/(?!heads/|tags/)[A-Za-z0-9_][A-Za-z0-9_./-]{0,250}")
_BUSY = "in-use"
_USED = "last-used"
_MADE = ".made.json"

_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock_for(path: Path) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(str(path), threading.Lock())


def mirrors_dir(root: Path) -> Path:
    return forge_root(root) / "mirrors"


def mirror_path(root: Path, worker: ForgeWorker, repo: str) -> Path:
    # Hashed: a repository path is a fine directory name until it is ``CON`` or 900 bytes long.
    # Lower-cased, as forges compare it, so one repository cannot fill several mirrors.
    digest = hashlib.sha256(f"{worker.host}\n{repo.lower()}".encode()).hexdigest()
    return mirrors_dir(root) / f"{digest[:40]}.git"


@contextlib.contextmanager
def open_mirror(ctx: Any, repo: str) -> Iterator[OwnerGit]:
    """The mirror of ``repo``, locked for this job and created if it is missing."""
    path = mirror_path(ctx.server.root, ctx.worker, repo)
    lock = _lock_for(path)
    while not lock.acquire(timeout=0.2):
        ctx.job.check()
    try:
        git = OwnerGit(ctx.worker, ctx.job, path)
        busy = path / _BUSY
        if busy.exists():
            _clear_leftovers(path)
        # Written last, so an ``init`` that was killed half-way is started over.
        if not (path / _USED).exists():
            shutil.rmtree(path, ignore_errors=True)
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            # An empty template: no sample hooks, no exclude file, nothing from this machine.
            git.run("init", "-q", "--bare", "--template=", str(path), repo=False)
        busy.touch()
        (path / _USED).touch()
        yield git
        busy.unlink(missing_ok=True)
    finally:
        lock.release()
    evict(ctx.server.root)


def _clear_leftovers(path: Path) -> None:
    """Remove what a killed git left behind: a stale lock file would fail every later fetch.

    Safe because the caller holds the mirror's lock, so no git is running in it.
    """
    for base, _dirs, files in os.walk(path):
        for name in files:
            if name.endswith(".lock") or name.startswith("tmp_"):
                (Path(base) / name).unlink(missing_ok=True)


def _inner(space: str, name: str) -> str:
    """Where the mirror keeps the forge's ref ``name``: flat, lower case, one per name.

    Never under its own name: on a disk that ignores case, as a Mac's does, ``fix`` and ``Fix``
    are one file, and ``a`` beside ``A/b`` is a file and a folder at once.
    """
    return f"refs/{space}/{hashlib.sha256(name.encode('utf-8', 'surrogateescape')).hexdigest()}"


def update(git: OwnerGit, repo: str, token: str) -> dict[str, str]:
    """Bring the mirror to exactly the forge's branches and tags; returns them with their tips.

    Afterwards ``--all`` means "on the forge", which the push rules and the want check rely on:
    refs fetched for one request are dropped first, and so is what was deleted there.
    """
    listed = listing(git, repo, token)
    while True:
        inner = {_inner("forge", name): name for name in listed}
        held = _held(git)
        gone = [f"delete {ref}" for ref in held if ref not in inner]
        if gone:
            git.run("update-ref", "--stdin", stdin="\n".join([*gone, ""]).encode())
        changed = {ref: name for ref, name in inner.items() if held.get(ref) != listed[name]}
        if not changed:
            return listed
        try:
            fetch_refs(git, repo, token, changed)
            break
        except ForgeRefusal:
            # A branch deleted since the listing fails the whole fetch. Only then try again.
            again = listing(git, repo, token)
            if again == listed:
                raise
            listed = again
    if len(list((git.mirror / "objects" / "pack").glob("*.pack"))) > MAX_PACKS:
        git.run("repack", "-a", "-d", "-q")
    held = _held(git)
    return {name: held[ref] for ref, name in inner.items()}


def listing(git: OwnerGit, repo: str, token: str) -> dict[str, str]:
    url = gitexec.remote_url(git.worker, repo)
    done = git.run(
        "ls-remote", "--heads", "--tags", url, token=token, what=f"listing {repo}", repo=False
    )
    rows = (
        line.split("\t", 1) for line in done.stdout.decode("utf-8", "surrogateescape").split("\n")
    )
    return {row[1]: row[0] for row in rows if len(row) == 2 and not row[1].endswith("^{}")}


def _made_rows(mirror: Path) -> dict[str, Any]:
    try:
        rows = json.loads(mirror.with_suffix(_MADE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return rows if isinstance(rows, dict) else {}


def made_branches(git: OwnerGit, tips: dict[str, str]) -> dict[str, list[str]]:
    """Branches this worker made on the forge and moved last: ``{ref: [tip, bot email]}``.

    A branch cut from somebody's commit has that person's name on its tip, so the tip alone
    cannot tell whose branch it is. A branch that is gone, or that anyone else has moved since,
    is forgotten here, on every fetch and push. Kept beside the mirror, which may be evicted.
    """
    rows = _made_rows(git.mirror)
    kept = {
        ref: row
        for ref, row in rows.items()
        if isinstance(row, list) and len(row) == 2 and row[0] == tips.get(ref)
    }
    if kept != rows:
        atomic_write_text(git.mirror.with_suffix(_MADE), json.dumps(kept), mode=0o600)
    return kept


def was_made_by_bot(ctx: Any, repo: str, ref: str, sha: str) -> bool:
    """Whether the bot made ``ref`` and it is still at ``sha``, its tip on the forge now.

    ``repo`` is the canonical path. Only reads, and answers ``False`` when nothing is recorded.
    """
    row = _made_rows(mirror_path(ctx.server.root, ctx.worker, repo)).get(ref)
    if not sha or not isinstance(row, list) or len(row) != 2 or row[0] != sha:
        return False
    return row[1] == facts_mod.identity(ctx.worker, ctx.server.root).email


def remember_branches(git: OwnerGit, tips: dict[str, str], new: dict[str, list[str]]) -> None:
    """Record ``new`` after a push. The push has happened: a full disk must not undo that."""
    if not new:
        return
    try:
        rows = {**made_branches(git, tips), **new}
        atomic_write_text(git.mirror.with_suffix(_MADE), json.dumps(rows), mode=0o600)
    except OSError as exc:
        logger.warning("forge: could not record a new branch (%s)", type(exc).__name__)


def _held(git: OwnerGit) -> dict[str, str]:
    rows = git.lines("for-each-ref", "--format=%(refname) %(objectname)")
    return dict(row.split(" ", 1) for row in rows)


def fetch_refs(git: OwnerGit, repo: str, token: str, refs: dict[str, str]) -> None:
    """Fetch the forge's refs ``{inner name: name}``, any number of them."""
    specs = "".join(f"+{name}:{ref}\n" for ref, name in refs.items())
    git.run(
        "fetch",
        "--quiet",
        "--no-tags",
        "--no-write-fetch-head",
        "--stdin",
        gitexec.remote_url(git.worker, repo),
        stdin=specs.encode("utf-8", "surrogateescape"),
        token=token,
        what=f"fetching {repo}",
    )


def evict(root: Path, limit: int | None = None) -> None:
    """Delete least recently used mirrors until all of them fit in the cap. Skips busy ones."""
    limit = MAX_TOTAL_BYTES if limit is None else limit
    found = []
    for path in mirrors_dir(root).glob("*.git"):
        size = 0
        for base, _dirs, files in os.walk(path):
            for name in files:
                with contextlib.suppress(OSError):
                    size += (Path(base) / name).stat().st_size
        try:
            used = (path / _USED).stat().st_mtime_ns
        except OSError:
            used = 0
        found.append((used, size, path))
    total = sum(size for _used, size, _path in found)
    for _used, size, path in sorted(found):
        if total <= limit:
            return
        lock = _lock_for(path)
        if not lock.acquire(blocking=False):
            continue
        try:
            shutil.rmtree(path, ignore_errors=True)
            total -= size
        finally:
            lock.release()


# -- the read verbs ----------------------------------------------------------


def git_refs(ctx: Any, fields: dict[str, Any]) -> dict[str, Any]:
    """``{repo}`` -> the forge's ref list as ``git ls-remote --symref`` prints it (a download)."""
    gitexec.unexpected_fields(fields, "repo")
    repo = gate.canonical_repo(ctx.worker, fields.get("repo", ""))
    facts_mod.repository(ctx.worker, repo, ctx.server.root)
    token = gitexec.git_token(ctx.worker, ctx.server.root, repo)
    out = ctx.job.dir / "refs"
    OwnerGit(ctx.worker, ctx.job, mirror_path(ctx.server.root, ctx.worker, repo)).run(
        "ls-remote",
        "--symref",
        gitexec.remote_url(ctx.worker, repo),
        token=token,
        stdout=out,
        what=f"listing {repo}",
        repo=False,
    )
    return {"size": ctx.job.serve(out)}


def git_fetch(ctx: Any, fields: dict[str, Any]) -> dict[str, Any]:
    """``{repo, wants, haves, refs}`` -> one thin pack (a download).

    ``refs`` names wanted refs outside branches and tags, such as a merge request's head: they
    can be many, so they are fetched only when asked for.
    """
    gitexec.unexpected_fields(fields, "repo", "wants", "haves", "refs")
    repo = gate.canonical_repo(ctx.worker, fields.get("repo", ""))
    wants = _strings(fields.get("wants"), OID, MAX_WANTS, "wants")
    haves = _strings(fields.get("haves", []), OID, MAX_HAVES, "haves")
    extra = _strings(fields.get("refs", []), _EXTRA_REF, MAX_EXTRA_REFS, "refs")
    if not wants or any(".." in ref or ref.endswith(("/", ".", ".lock")) for ref in extra):
        raise ForgeRefusal("forge_error", "the fetch request is malformed")
    facts_mod.repository(ctx.worker, repo, ctx.server.root)
    token = gitexec.git_token(ctx.worker, ctx.server.root, repo)
    started = time.monotonic()
    with open_mirror(ctx, repo) as git:
        made_branches(git, update(git, repo, token))  # forgets what others took over
        if extra:
            fetch_refs(git, repo, token, {_inner("extra", ref): ref for ref in extra})
        _check_wants(git, wants)
        # The borrower may have commits the forge never saw; those cannot shorten the pack.
        known = [
            line.split()[0]
            for line in (
                git.lines("cat-file", "--batch-check", stdin="\n".join([*haves, ""]).encode())
                if haves
                else []
            )
            if not line.endswith(" missing")
        ]
        out = ctx.job.dir / "pack"
        git.run(
            "pack-objects",
            "--revs",
            "--thin",
            "--delta-base-offset",
            "--stdout",
            "-q",
            stdin="\n".join([*wants, *(f"^{oid}" for oid in known), ""]).encode(),
            stdout=out,
            what="building the pack",
        )
        size = ctx.job.serve(out)
    logger.info("forge fetch: %d bytes in %.1f s", size, time.monotonic() - started)
    return {"size": size}


def _check_wants(git: OwnerGit, wants: list[str]) -> None:
    """Serve only what the forge offers now: a ref's own object, or a commit below one.

    The mirror can still hold objects of deleted branches, and a commit id is easy to keep.
    """
    offered = set(git.lines("for-each-ref", "--format=%(objectname)"))
    others = [oid for oid in wants if oid not in offered]
    if not others:
        return
    kinds = git.lines("cat-file", "--batch-check", stdin="\n".join([*others, ""]).encode())
    if all(line.split()[1:2] == ["commit"] for line in kinds) and not git.lines(
        "rev-list",
        "--max-count=1",
        "--stdin",
        "--not",
        "--all",
        stdin="\n".join([*others, ""]).encode(),
    ):
        return
    raise ForgeRefusal(
        "forge_error", "the forge no longer offers what was asked for; run git fetch again"
    )


def _strings(value: Any, pattern: re.Pattern[str], limit: int, name: str) -> list[str]:
    if not isinstance(value, list) or not all(
        isinstance(item, str) and pattern.fullmatch(item) for item in value
    ):
        raise ForgeRefusal("forge_error", f"the list of {name} is malformed")
    if len(value) > limit:
        raise ForgeRefusal("too_large", f"at most {limit} {name} fit in one request")
    return list(dict.fromkeys(value))


HANDLERS = {"git_refs": git_refs, "git_fetch": git_fetch}
