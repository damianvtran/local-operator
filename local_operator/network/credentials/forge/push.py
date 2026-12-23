"""``git_push`` on the owner: take one pack, check every rule, then push exactly that commit.

The pack is unpacked into a quarantine folder that sees the mirror's objects but adds nothing
to it, so a refused push leaves no trace. The forge gets the push with a lease on the branch tip
the rules were checked against: if anybody moved the branch meanwhile, the forge refuses.

EVERY RULE IS CHECKED HERE, whatever the borrower's git already did. One refused ref refuses
the whole push.
"""

from __future__ import annotations

import contextlib
import fnmatch
import logging
import re
from pathlib import Path
from typing import Any

from local_operator.network.credentials.forge import facts as facts_mod
from local_operator.network.credentials.forge import gate, gitexec
from local_operator.network.credentials.forge.errors import ForgeRefusal
from local_operator.network.credentials.forge.facts import (
    BotIdentity,
    ForgeFacts,
    RepoFacts,
    RequestFacts,
    register_facts,
)
from local_operator.network.credentials.forge.gitexec import (
    MAX_PACK_BYTES,
    OID,
    OwnerGit,
)
from local_operator.network.credentials.forge.mirror import (
    listing,
    made_branches,
    open_mirror,
    remember_branches,
    update,
)

logger = logging.getLogger(__name__)

#: The facts are this module's rules' input, so their providers import them from here.
__all__ = [
    "BotIdentity",
    "ForgeFacts",
    "HANDLERS",
    "RepoFacts",
    "RequestFacts",
    "git_push",
    "register_facts",
]

MAX_REFS = 20
#: For asking the forge what a push that ended badly has done.
READ_BACK_S = 60.0
MAX_NEW_COMMITS = 10_000
MAX_COMMIT_BYTES = 1024 * 1024

#: Refused whether or not the forge protects them: these usually deploy.
ALWAYS_PROTECTED = frozenset({"main", "master", "production"})

_HEADS = "refs/heads/"
_FORBIDDEN_IN_REF = re.compile(r"[\x00-\x20\x7f~^:?*\[\\]|\.\.|@\{|//")
_PERSON = re.compile(rb"(author|committer) (.*) <([^<>\n]*)> [0-9]+ [+-][0-9]{4}")


def git_push(ctx: Any, fields: dict[str, Any]) -> dict[str, Any]:
    """``{repo, updates: [{ref, sha}], pack_size, dry_run?}``, then an upload of that size.

    Push options have no field: a forge reads some of them as "merge this" (GitLab's
    ``merge_request.auto_merge``), so a request that carries any is refused.
    """
    gitexec.unexpected_fields(fields, "repo", "updates", "pack_size", "dry_run")
    dry_run = fields.get("dry_run", False)
    if not isinstance(dry_run, bool):
        raise ForgeRefusal("forge_error", "the push request is malformed")
    worker, root = ctx.worker, ctx.server.root
    repo = gate.canonical_repo(worker, fields.get("repo", ""))
    updates = _updates(fields.get("updates"))
    size = fields.get("pack_size")
    pack = ctx.job.uploaded
    if pack is None:
        # Asked here so that a doomed push is refused before a long upload, and again below
        # because the upload can take minutes.
        _check_protected(updates, facts_mod.repository(worker, repo, root))
        # Zero is a real case: a new branch on a commit the forge already has.
        if size != 0 or isinstance(size, bool):
            pack = ctx.job.receive(size, MAX_PACK_BYTES)
    token = gitexec.git_token(worker, root)
    with open_mirror(ctx, repo) as git:
        tips = update(git, repo, token)
        updates = {ref: sha for ref, sha in updates.items() if tips.get(ref) != sha}
        if not updates:
            return {"updates": [], "remote": []}  # a retry of a push that did arrive
        # In the job's folder: gone with the job, however the job ends.
        _unpack(git, ctx.job.dir / "quarantine", pack)
        bot = facts_mod.identity(worker, root)
        _check_history(git, updates, tips)
        _check_authors(git, updates, bot)
        # The forge's own facts last, as close to the push as they can be.
        _check_protected(updates, facts_mod.repository(worker, repo, root))
        made = {ref for ref, row in made_branches(git, tips).items() if row[1] == bot.email}
        for ref in updates:
            if ref in made:
                _check_auto_merge(ctx, repo, ref)
            else:
                _check_branch(ctx, git, repo, ref, tips.get(ref, ""), bot)
        remote: list[str] = []
        if not dry_run:
            remote = _push(ctx, git, repo, token, updates, tips)
            new = {r: [sha, bot.email] for r, sha in updates.items() if r in made or r not in tips}
            remember_branches(git, tips, new)
    return {
        "updates": [
            {"ref": ref, "old": tips.get(ref, ""), "new": sha} for ref, sha in updates.items()
        ],
        "remote": remote,
    }


def _updates(raw: Any) -> dict[str, str]:
    """The requested refs, after every rule that needs nothing but the request."""
    if not isinstance(raw, list) or not raw or len(raw) > MAX_REFS:
        raise ForgeRefusal("forge_error", f"a push names between 1 and {MAX_REFS} branches")
    updates: dict[str, str] = {}
    for item in raw:
        if not isinstance(item, dict) or set(item) != {"ref", "sha"}:
            raise ForgeRefusal("forge_error", "the push request is malformed")
        ref, sha = item["ref"], item["sha"]
        if not isinstance(ref, str) or not isinstance(sha, str):
            raise ForgeRefusal("forge_error", "the push request is malformed")
        shown = "".join(ch for ch in ref[:200] if ch.isprintable())
        if not sha.strip("0"):
            raise ForgeRefusal(
                "no_delete", f"{shown} was not deleted. Branches are deleted on the owner device."
            )
        name = ref.removeprefix(_HEADS)
        if (
            not ref.startswith(_HEADS)
            or len(ref) > 250
            # ``refs/heads/refs/heads/main`` reads as "main" in half of all tools.
            or name.startswith(("refs/", "-"))
            or name in ("", "HEAD", "@")
            or name.endswith((".", "/"))
            or _FORBIDDEN_IN_REF.search(ref)
            or any(part.startswith(".") or part.endswith(".lock") for part in name.split("/"))
        ):
            raise ForgeRefusal("branches_only", f"{shown} is not a branch. Push a feature branch.")
        if not OID.fullmatch(sha) or ref in updates:
            raise ForgeRefusal("forge_error", "the push request is malformed")
        updates[ref] = sha
    _refuse_protected(updates, ALWAYS_PROTECTED)
    return updates


def _refuse_protected(updates: dict[str, str], patterns: Any) -> None:
    # Without case, and with ``*`` reaching over slashes: forges differ on both, and refusing
    # one branch too many is the safe reading. ``**/`` may also stand for nothing at all.
    folded = [pattern.casefold().replace("**/", "*") for pattern in patterns]
    for ref in updates:
        name = ref.removeprefix(_HEADS)
        if any(fnmatch.fnmatchcase(name.casefold(), pattern) for pattern in folded):
            raise ForgeRefusal(
                "protected_branch",
                f"{name} is protected. Push a feature branch and open a merge request.",
                branch=name,
            )


def _check_protected(updates: dict[str, str], repo: RepoFacts) -> None:
    if not repo.default_branch:
        # In an empty repository the first branch pushed BECOMES the default branch.
        raise ForgeRefusal(
            "protected_branch",
            "this repository has no default branch yet. Push its first branch from the owner "
            "device.",
        )
    _refuse_protected(updates, (repo.default_branch, *repo.protected))


def _unpack(git: OwnerGit, quarantine: Path, pack: Path | None) -> None:
    (quarantine / "pack").mkdir(mode=0o700, parents=True)
    git.quarantine = quarantine
    if pack is None:
        return
    git.run(
        "index-pack",
        "--stdin",
        "--fix-thin",
        "--strict",
        f"--max-input-size={MAX_PACK_BYTES}",
        stdin=pack,
        what="reading the pushed commits (run git fetch, then push again)",
    )
    pack.unlink(missing_ok=True)


def _check_history(git: OwnerGit, updates: dict[str, str], tips: dict[str, str]) -> None:
    kinds = git.lines("cat-file", "--batch-check", stdin=_stdin(updates.values()))
    for (ref, sha), line in zip(updates.items(), kinds, strict=True):
        if line.split()[1:2] != ["commit"]:
            raise ForgeRefusal("branches_only", f"{ref} must point at a commit that was sent")
        tip = tips.get(ref)
        if tip and git.run("merge-base", "--is-ancestor", tip, sha, ok=(0, 1)).returncode:
            raise ForgeRefusal(
                "no_force",
                f"{ref.removeprefix(_HEADS)} has commits that this push would drop. "
                "Fetch, merge or rebase onto it, and push again.",
            )


def _check_authors(git: OwnerGit, updates: dict[str, str], bot: BotIdentity) -> None:
    """Every commit the forge does not have yet is by the bot, as author and as committer.

    "Have" means reachable from its branches and tags, so merging ``main`` with other people's
    commits is fine. The raw commit is read instead of ``git log``'s rendering, which decodes
    names by a charset the commit itself declares.
    """
    new = git.lines(
        "rev-list",
        f"--max-count={MAX_NEW_COMMITS + 1}",
        "--stdin",
        "--not",
        "--all",
        stdin=_stdin(updates.values()),
    )
    if len(new) > MAX_NEW_COMMITS:
        raise ForgeRefusal("too_large", f"a push may add at most {MAX_NEW_COMMITS} commits")
    if not new:
        return
    for line in git.lines("cat-file", "--batch-check", stdin=_stdin(new)):
        if int(line.split()[2]) > MAX_COMMIT_BYTES:
            raise ForgeRefusal("too_large", f"commit {line[:9]} is too large to check")
    out = git.job.dir / "commits"
    git.run("cat-file", "--batch", stdin=_stdin(new), stdout=out)
    with open(out, "rb") as handle:
        for sha in new:
            size = int(handle.readline().split()[2])
            raw = handle.read(size)
            handle.read(1)
            for role, found in _people(raw).items():
                if found != (bot.name.encode(), bot.email.encode()):
                    name = found[0].decode("utf-8", "replace")
                    shown = "".join(ch for ch in name[:100] if ch.isprintable())
                    raise ForgeRefusal(
                        "author_not_bot",
                        f"{sha[:9]} has {shown or 'nobody'} as its {role}. "
                        "Run git commit --amend --reset-author, then push.",
                        commit=sha,
                        role=role,
                    )
    out.unlink(missing_ok=True)


def _people(raw: bytes) -> dict[str, tuple[bytes, bytes]]:
    """Author and committer of a raw commit; a missing or unreadable one matches nobody."""
    people: dict[str, tuple[bytes, bytes]] = {"author": (b"", b""), "committer": (b"", b"")}
    for line in raw.split(b"\n\n", 1)[0].split(b"\n"):
        match = _PERSON.fullmatch(line)
        if match:
            people[match[1].decode()] = (match[2], match[3])
    return people


def _check_auto_merge(ctx: Any, repo: str, ref: str) -> list[Any]:
    """Refuse a branch whose open request merges by itself; returns its open requests."""
    name = ref.removeprefix(_HEADS)
    requests = facts_mod.open_requests(ctx.worker, repo, name, ctx.server.root)
    if any(request.auto_merge for request in requests):
        raise ForgeRefusal(
            "auto_merge_on",
            f"{name} has an open request that is set to merge by itself, so a push could merge "
            "it. Turn auto-merge off first.",
            branch=name,
        )
    return requests


def _check_branch(ctx: Any, git: OwnerGit, repo: str, ref: str, tip: str, bot: BotIdentity) -> None:
    name = ref.removeprefix(_HEADS)
    requests = _check_auto_merge(ctx, repo, ref)
    if not tip or any(request.by_bot for request in requests):
        return
    raw = git.run("cat-file", "commit", tip).stdout
    if _people(raw)["committer"] != (bot.name.encode(), bot.email.encode()):
        raise ForgeRefusal(
            "branch_not_ours",
            f"{name} belongs to somebody else. Push to a branch of your own.",
            branch=name,
        )


def _push(
    ctx: Any, git: OwnerGit, repo: str, token: str, updates: dict[str, str], tips: dict[str, str]
) -> list[str]:
    """Push, and answer for what the FORGE did, not for how the command here ended.

    A push can arrive and its command still fail: the connection drops before the reply, time
    runs out, the job is ended. Only the forge's own report or its branches settle it, and when
    neither can be had the borrower is told that the result is unknown.
    """
    argv = _push_argv(ctx, repo, updates, tips)
    report = ctx.job.dir / "report"
    ctx.recheck()
    ctx.job.check()
    ctx.job.settled = True
    try:
        done = git.run(*argv, token=token, stdout=report, what=f"pushing to {repo}")
        return gitexec.remote_lines(done.stderr)
    except ForgeRefusal as exc:
        failure = exc
    except Exception as exc:  # noqa: BLE001 — it may have run, so this is not an answer yet
        logger.warning("forge push could not be followed: %s", type(exc).__name__)
        failure = ForgeRefusal("forge_error", f"pushing to {repo} could not be followed")
    lines: list[str] = []
    with contextlib.suppress(OSError), open(report, errors="replace") as handle:
        lines = handle.read(256 * 1024).splitlines()
    refused = [line for line in lines if line.startswith("!")]
    if refused and not any("[remote failure]" in line for line in refused):
        raise failure  # all or nothing: one refused branch means that none was changed
    if "Done" in lines and not refused:  # the forge has reported on every branch
        return []
    now: dict[str, str] | None = None
    with contextlib.suppress(Exception):
        ctx.job.allow(READ_BACK_S)
        now = listing(git, repo, token)
    said = failure.message.rstrip(".")
    if now is not None:
        if all(now.get(ref) == sha for ref, sha in updates.items()):
            return []
        if all(now.get(ref, "") == tips.get(ref, "") for ref in updates):
            raise ForgeRefusal(
                failure.code,
                f"{said}. Nothing had arrived when the forge was asked right after.",
                **failure.params,
            )
    raise ForgeRefusal(
        failure.code,
        f"{said}. The push had already started, so it is unknown whether it arrived. "
        "Run git fetch to see.",
        **{**failure.params, "outcome": "unknown"},
    )


def _push_argv(ctx: Any, repo: str, updates: dict[str, str], tips: dict[str, str]) -> list[str]:
    argv = ["push", "--porcelain", "--no-verify", "--no-signed", "--recurse-submodules=no"]
    if len(updates) > 1:
        argv.append("--atomic")
    # An empty lease means "must not exist yet".
    argv += [f"--force-with-lease={ref}:{tips.get(ref, '')}" for ref in updates]
    argv.append(gitexec.remote_url(ctx.worker, repo))
    argv += [f"{sha}:{ref}" for ref, sha in updates.items()]
    return argv


def _stdin(items: Any) -> bytes:
    return "".join(f"{item}\n" for item in items).encode()


def git_identity(ctx: Any, fields: dict[str, Any]) -> dict[str, Any]:
    """The name and email the borrower's git must commit with to pass ``author_not_bot``."""
    gitexec.unexpected_fields(fields)
    bot = facts_mod.identity(ctx.worker, ctx.server.root)
    return {"name": bot.name, "email": bot.email}


HANDLERS = {"git_push": git_push, "git_identity": git_identity}
