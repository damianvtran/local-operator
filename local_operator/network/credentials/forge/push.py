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
import unicodedata
from pathlib import Path
from typing import Any

from local_operator.network.credentials.forge import facts as facts_mod
from local_operator.network.credentials.forge import gate, gitexec, packscan
from local_operator.network.credentials.forge.errors import ForgeRefusal
from local_operator.network.credentials.forge.facts import (
    BotIdentity,
    BranchTip,
    ForgeFacts,
    RepoFacts,
    RequestFacts,
    register_facts,
    require_bot_branch,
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
MAX_COMMITS_BYTES = 64 * 1024 * 1024
#: Delta-chain checking and strict object checks are bounded; a slow pack is stopped with its
#: process group well before the job deadline.
PUSH_VERIFY_S = 120.0
#: What one push check may put in its quarantine folder: the uploaded pack plus the mirror
#: objects a thin pack names as bases. It fits a full 256 MiB upload and a 128 MiB base object.
#: ``index-pack`` writes its temporary pack and the completed pack here; a per-file limit of
#: MAX_CHECK_PACK_BYTES on that child and the post-check below bound the transient peak to
#: about twice this pack cap plus the index (MAX_CHECK_PEAK_BYTES).
MAX_CHECK_PACK_BYTES = 384 * 1024 * 1024
MAX_CHECK_PEAK_BYTES = 2 * MAX_CHECK_PACK_BYTES + 64 * 1024 * 1024
#: Pack and compression overhead between the uploaded bytes and the completed pack.
_PACK_SLACK = 1024 * 1024
#: Per-object framing (header and zlib framing) when a thin base is appended; measured at
#: 8.47 B/object for 8 B bases, with margin for the largest object header.
_BASE_FRAMING_BYTES = 32
_BASE_BATCH = 65536

#: Refused whether or not the forge protects them: these usually deploy.
ALWAYS_PROTECTED = frozenset({"main", "master", "production"})

WORKFLOWS = ".github/workflows"

_HEADS = "refs/heads/"
_FORBIDDEN_IN_REF = re.compile(r"[\x00-\x20\x7f~^:?*\[\\]|\.\.|@\{|//")
#: Characters that show nothing although ``str.isprintable`` accepts them.
_INVISIBLE = re.compile(
    "[\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180f\u2800\u3164\ufe00-\ufe0f\uffa0"
    "\U000e0100-\U000e01ef]"
)
_PERSON = rb"%b (?P<%b>[^\0\n]*) <(?P<%b_email>[^<>\0\n]*)> [0-9]+ [+-][0-9]{4}"
_COMMIT = re.compile(
    rb"tree [0-9a-f]{40,64}(?:\nparent [0-9a-f]{40,64})*\n"
    + _PERSON % ((b"author",) * 3)
    + b"\n"
    + _PERSON % ((b"committer",) * 3)
    + rb"(?P<more>(?:\n[^\0\n]+)*)"
)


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
    names = [ref.removeprefix(_HEADS) for ref in updates]
    size = fields.get("pack_size")
    pack = ctx.job.uploaded
    if pack is None:
        # Asked here so that a doomed push is refused before a long upload, and again below
        # because the upload can take minutes.
        _check_protected(updates, facts_mod.repository(worker, repo, root, names))
        # Zero is a real case: a new branch on a commit the forge already has.
        if size != 0 or isinstance(size, bool):
            pack = ctx.job.receive(size, MAX_PACK_BYTES)
    token = gitexec.git_token(worker, root, repo)
    with open_mirror(ctx, repo) as git:
        tips = update(git, repo, token)
        updates = {ref: sha for ref, sha in updates.items() if tips.get(ref) != sha}
        if not updates:
            return {"updates": [], "remote": []}  # a retry of a push that did arrive
        # In the job's folder: gone with the job, however the job ends.
        _unpack(git, ctx.job.dir / "quarantine", pack)
        bot = facts_mod.identity(worker, root)
        _check_history(git, updates, tips)
        new = _new_commits(git, updates)
        _check_authors(git, list(new), bot)
        if worker.kind == "github":
            _check_workflows(git, new)
        # The forge's own facts last, as close to the push as they can be.
        _check_protected(updates, facts_mod.repository(worker, repo, root, names))
        made = {ref for ref, row in made_branches(git, tips).items() if row[1] == bot.email}
        for ref in updates:
            _check_branch(ctx, git, repo, ref, tips.get(ref, ""), bot, ref in made)
        remote: list[str] = []
        if not dry_run:
            token = gitexec.git_token(worker, root, repo, write=True)
            remote, created = _push(ctx, git, repo, token, updates, tips)
            new_tips = {
                r: [sha, bot.email] for r, sha in updates.items() if r in made or r in created
            }
            remember_branches(git, tips, new_tips)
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
            # A name must look like what it is; this also refuses bytes that are not UTF-8.
            or not ref.isprintable()
            or _INVISIBLE.search(ref)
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
        # Full-width and other compatibility letters read like the plain ones.
        plain = unicodedata.normalize("NFKC", name).casefold()
        if any(
            fnmatch.fnmatchcase(text, pattern)
            for text in (name.casefold(), plain)
            for pattern in folded
        ):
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


def _thin_base_bytes(git: OwnerGit, bases: frozenset[str], *, stop_over: int) -> int:
    """Bytes the mirror objects a thin pack names as bases add when copied into the pack.

    Each base counts its uncompressed size and its per-object pack/zlib framing. Missing
    names are not counted: they are either already in the upload (the complete pack carries
    them) or ``index-pack`` refuses the pack itself. Stops once over ``stop_over``, since
    only the comparison with the budget remains.
    """
    total = 0
    ordered = sorted(bases)
    for start in range(0, len(ordered), _BASE_BATCH):
        batch = ordered[start : start + _BASE_BATCH]
        done = git.run(
            "cat-file",
            "--batch-check=%(objectsize)",
            stdin="".join(f"{oid}\n" for oid in batch).encode(),
            what="reading the pushed commits (run git fetch, then push again)",
        )
        for line in done.stdout.splitlines():
            text = line.strip()
            if text.isdigit():
                total += int(text) + _BASE_FRAMING_BYTES
        if total > stop_over:
            return total
    return total


def _object_id_bytes(git: OwnerGit) -> int:
    """The mirror's object id width (sha1=20, sha256=32), never the borrower's update sha."""
    fmt = git.lines("rev-parse", "--show-object-format")
    return 32 if fmt and fmt[0].strip() == "sha256" else 20


def _check_quarantine(quarantine: Path) -> None:
    """The post-check for OSes that do not enforce the index-pack file-size limit."""
    total = 0
    for path in quarantine.rglob("*"):
        if not path.is_file():
            continue
        size = path.stat().st_size
        total += size
        if size > MAX_CHECK_PACK_BYTES:
            raise ForgeRefusal(
                "too_large",
                "checking this push would need more than "
                f"{MAX_CHECK_PACK_BYTES // (1024 * 1024)} MiB of temporary space on the "
                "owner device",
            )
    if total > MAX_CHECK_PEAK_BYTES:
        raise ForgeRefusal(
            "too_large",
            f"checking this push would use more than {MAX_CHECK_PEAK_BYTES // (1024 * 1024)} MiB "
            "of temporary space on the owner device",
        )


def _unpack(git: OwnerGit, quarantine: Path, pack: Path | None) -> None:
    (quarantine / "pack").mkdir(mode=0o700, parents=True)
    if pack is None:
        git.quarantine = quarantine
        return
    info = packscan.check_pack(pack, git.job.check, id_bytes=_object_id_bytes(git))
    uploaded = pack.stat().st_size
    budget = MAX_CHECK_PACK_BYTES - _PACK_SLACK - uploaded
    if budget < 0:
        raise ForgeRefusal(
            "too_large",
            f"this push needs more than {MAX_CHECK_PACK_BYTES // (1024 * 1024)} MiB of "
            "temporary space on the owner device",
        )
    left = max(0, packscan.MAX_EXPANDED_BYTES - info.expanded)
    thin_bytes = _thin_base_bytes(git, info.bases, stop_over=min(budget, left))
    if thin_bytes > budget:
        raise ForgeRefusal(
            "too_large",
            f"this push needs more than {MAX_CHECK_PACK_BYTES // (1024 * 1024)} MiB of "
            "temporary space on the owner device",
        )
    if info.expanded + thin_bytes > packscan.MAX_EXPANDED_BYTES:
        raise ForgeRefusal(
            "too_large",
            f"this push expands to more than {packscan.MAX_EXPANDED_BYTES // 1024**3} GiB",
        )
    git.quarantine = quarantine
    git.run(
        "index-pack",
        f"--threads={gitexec.OWNER_GIT_THREADS}",
        "--stdin",
        "--fix-thin",
        "--strict",
        f"--max-input-size={MAX_PACK_BYTES}",
        stdin=pack,
        what="reading the pushed commits (run git fetch, then push again)",
        timeout=PUSH_VERIFY_S,
        file_bytes=MAX_CHECK_PACK_BYTES,
    )
    _check_quarantine(quarantine)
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


def _new_commits(git: OwnerGit, updates: dict[str, str]) -> dict[str, list[str]]:
    """Every commit the forge does not have yet, with its parents.

    "Have" means reachable from its branches and tags, so merging ``main`` with other people's
    commits adds one commit and not theirs.
    """
    rows = git.lines(
        "rev-list",
        "--parents",
        f"--max-count={MAX_NEW_COMMITS + 1}",
        "--stdin",
        "--not",
        "--all",
        stdin=_stdin(updates.values()),
    )
    if len(rows) > MAX_NEW_COMMITS:
        raise ForgeRefusal("too_large", f"a push may add at most {MAX_NEW_COMMITS} commits")
    return {row.split()[0]: row.split()[1:] for row in rows}


def _check_authors(git: OwnerGit, new: list[str], bot: BotIdentity) -> None:
    """Every new commit is by the bot, as author and as committer.

    The raw commit is read instead of ``git log``'s rendering, which decodes names by a
    charset the commit itself declares.
    """
    if not new:
        return
    total = 0
    for line in git.lines("cat-file", "--batch-check", stdin=_stdin(new)):
        size = int(line.split()[2])
        total += size
        if size > MAX_COMMIT_BYTES:
            raise ForgeRefusal("too_large", f"commit {line[:9]} is too large to check")
    if total > MAX_COMMITS_BYTES:
        raise ForgeRefusal("too_large", "the commit messages of this push are too large to check")
    out = git.job.dir / "commits"
    git.run("cat-file", "--batch", stdin=_stdin(new), stdout=out)
    with open(out, "rb") as handle:
        for sha in new:
            size = int(handle.readline().split()[2])
            raw = handle.read(size)
            handle.read(1)
            people = _people(raw)
            if people is None:
                raise ForgeRefusal(
                    "author_not_bot",
                    f"{sha[:9]} is not a commit as git writes it, so its author is not certain. "
                    "Make it again with git commit, then push.",
                    commit=sha,
                )
            _require_bot(sha, people, bot)
    out.unlink(missing_ok=True)
    # What git shows must agree with what was read here: other tools see the commit through git.
    shown = git.run(
        "log",
        "-z",
        "--no-walk=unsorted",
        "--no-show-signature",
        "--encoding=UTF-8",
        "--format=%H%x00%an%x00%ae%x00%cn%x00%ce",
        "--stdin",
        stdin=_stdin(new),
    ).stdout.split(b"\0")
    if shown[0::5][: len(new)] != [sha.encode() for sha in new] or len(shown) != 5 * len(new) + 1:
        raise ForgeRefusal("forge_error", "the authors of the pushed commits could not be read")
    for at, sha in enumerate(new):
        _tree, name, email, committer, address = shown[5 * at : 5 * at + 5]
        _require_bot(sha, {"author": (name, email), "committer": (committer, address)}, bot)


def _check_workflows(git: OwnerGit, new: dict[str, list[str]]) -> None:
    """No new commit touches the workflows folder, whatever the branch looks like at the end.

    GitHub runs the workflow files of a pushed branch with the repository's own secrets. It
    refuses such a push too, from a token without ``workflows``; this does not depend on that.

    A commit is compared with its parent by the folder's tree id, which changes with any file
    in it. A merge must take the folder from one parent as a whole, and not from one that left
    it alone while the other changed it: that would undo a change under the name of a merge.
    """
    folders: dict[str, str] = {}

    def look_up(commits: Any) -> None:
        missing = sorted(set(commits) - set(folders))
        if missing:
            asked = [f"{sha}:{WORKFLOWS}" for sha in missing]
            found = git.lines("cat-file", "--batch-check", stdin=_stdin(asked))
            for sha, line in zip(missing, found, strict=True):
                folders[sha] = "" if line.endswith(" missing") else line.split()[0]

    look_up([*new, *(parent for parents in new.values() for parent in parents)])
    for sha, parents in new.items():
        mine = folders[sha]
        others = [parent for parent in parents if folders[parent] != mine]
        if not others and (parents or not mine):
            continue
        same = [parent for parent in parents if folders[parent] == mine]
        kept = bool(same)
        for other in others if same else ():
            base = git.run("merge-base", same[0], other, ok=(0, 1)).stdout.decode().split()
            look_up(base)
            kept = kept and folders[base[0]] != mine if base else False
        if not kept:
            raise ForgeRefusal(
                "workflow_file",
                f"{sha[:9]} changes {WORKFLOWS}. Workflow files are changed on the owner device. "
                "Take that change out of the commit, then push.",
                commit=sha,
            )


def _require_bot(sha: str, people: dict[str, tuple[bytes, bytes]], bot: BotIdentity) -> None:
    for role, found in people.items():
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


def _people(raw: bytes) -> dict[str, tuple[bytes, bytes]] | None:
    """Author and committer of a raw commit, or ``None`` if it is not exactly as git writes one.

    Tools differ in which of two ``author`` lines they believe, and ``index-pack --strict``
    lets a second pair through. So the order is fixed (tree, parents, author, committer) and
    no further author/committer header may appear. Tools such as Jujutsu, GitButler and hg-git
    add other headers after the committer; those are allowed and cannot change who git names.
    """
    head, blank, _message = raw.partition(b"\n\n")
    match = _COMMIT.fullmatch(head)
    if not blank or match is None:
        return None
    more = match["more"].split(b"\n")[1:]
    if more and more[0].startswith(b" "):
        return None  # it would continue the committer line
    for line in more:
        name = line.partition(b" ")[0].lower()
        if name in (b"author", b"committer"):
            return None
    return {
        "author": (match["author"], match["author_email"]),
        "committer": (match["committer"], match["committer_email"]),
    }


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


def _check_branch(
    ctx: Any, git: OwnerGit, repo: str, ref: str, tip: str, bot: BotIdentity, made: bool
) -> None:
    requests = _check_auto_merge(ctx, repo, ref)
    # Only here: a branch whose open request is the bot's was checked when that was opened.
    if any(request.by_bot for request in requests):
        return
    found = None
    if tip and not made:
        people = _people(git.run("cat-file", "commit", tip).stdout) or {}
        # An unusual commit names nobody for certain, so it is not the bot's.
        name, email = people.get("committer", (b"", b""))
        found = BranchTip(tip, name.decode("utf-8", "replace"), email.decode("utf-8", "replace"))
    require_bot_branch(ref=ref, tip=found, bot=bot, made=made)


def _push(
    ctx: Any, git: OwnerGit, repo: str, token: str, updates: dict[str, str], tips: dict[str, str]
) -> tuple[list[str], set[str]]:
    """Push, and answer for what the FORGE did, not for how the command here ended.

    A push can arrive and its command still fail: the connection drops before the reply, time
    runs out, the job is ended. Only the forge's own report or its branches settle it, and when
    neither can be had the borrower is told that the result is unknown.

    Also returns the branches that THIS push created, by the forge's report. A branch that
    somebody else made at the same moment and commit is "up to date" there, not new.
    """
    argv = _push_argv(ctx, repo, updates, tips)
    report = ctx.job.dir / "report"
    ctx.recheck()
    ctx.job.check()
    ctx.job.settled = True
    try:
        done = git.run(*argv, token=token, stdout=report, what=f"pushing to {repo}")
        return gitexec.remote_lines(done.stderr), _created(_report_lines(report))
    except ForgeRefusal as exc:
        failure = exc
    except Exception as exc:  # noqa: BLE001 — it may have run, so this is not an answer yet
        logger.warning("forge push could not be followed: %s", type(exc).__name__)
        failure = ForgeRefusal("forge_error", f"pushing to {repo} could not be followed")
    lines = _report_lines(report)
    refused = [line for line in lines if line.startswith("!")]
    if refused and not any("[remote failure]" in line for line in refused):
        raise failure  # all or nothing: one refused branch means that none was changed
    if "Done" in lines and not refused:  # the forge has reported on every branch
        return [], _created(lines)
    now: dict[str, str] | None = None
    with contextlib.suppress(Exception):
        ctx.job.allow(READ_BACK_S)
        now = listing(git, repo, token)
    said = failure.message.rstrip(".")
    if now is not None:
        if all(now.get(ref) == sha for ref, sha in updates.items()):
            return [], set()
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


def _report_lines(report: Path) -> list[str]:
    with contextlib.suppress(OSError), open(report, "rb") as handle:
        return handle.read(256 * 1024).decode("utf-8", "replace").split("\n")
    return []


def _created(lines: list[str]) -> set[str]:
    """``*<tab>sha:ref<tab>[new branch]`` -> the refs."""
    rows = [line.split("\t") for line in lines if line.startswith("*\t")]
    return {row[1].partition(":")[2] for row in rows if row[2:3] == ["[new branch]"]}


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
