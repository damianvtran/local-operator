"""The session's WORKING SET for a move: which git worktrees it worked in (manifest half).

WHY THIS EXISTS (operator, 2026-11-18): ``lop sessions move`` carries the session
directory — transcript, scratchpad, session memory, todos, wakes, linked projects
(``network/sync.py`` ``COPY_SET_NAMES``/``COPY_SET_TREES``, ``network/carry.py``) —
but NOT the work the session did outside it: git worktrees, their unpushed commits
and their staged/unstaged/untracked changes. A user who moved a coding session
mid-task arrived on a device where none of it existed, and nothing had told them
before the source let go. This module computes, READ-ONLY, what that work is, so
every move surface can show it and the owner can refuse a move whose working set
the user never confirmed (design note ``docs/design/move-working-set.md`` §3, §11).

SCOPE OF THIS MODULE: the manifest only — discovery, per-worktree facts, secret
classification, the scope digest. The transfer and restore halves (snapshot,
bundle, restore, mark-departed) live in ``network/workset_transfer.py`` and import
the frozen dataclasses below; keep their field names stable.

CONSTRAINTS:

- **Runs in the relay**, so stdlib + ``subprocess`` only at import time (the same
  import-weight reason as ``carry.py``); the denylist, secret guard and runtime
  registry are imported lazily inside the functions that need them.
- **Never writes.** Every git call runs with ``GIT_OPTIONAL_LOCKS=0`` so
  ``git status`` cannot refresh the index of a worktree another writer is using,
  and ``GIT_TERMINAL_PROMPT=0`` so a relay thread can never block on a credential
  prompt. Nothing here touches HEAD, the index or a working file.
- **Metadata only.** The manifest carries paths, branch names, counts and sizes —
  never file contents, never a secret value (only the denylist rule id or the
  credential CLASS), and never a full dirty-file list: only the withheld names are
  listed (security lead + manager, 2026-11-18: "minimum needed for consent").
- **Bounded.** Every input has a cap below (sessions in the tree, seeds, mentions,
  status entries, content-scan bytes, history-diff bytes); hitting a cap is
  recorded rather than silently truncating where it would change what is safe.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: The ``working_set`` block's schema version (design §3.4, ``lop://session_move/working_set/v1``).
WORKSET_VERSION = 1

#: Per-move payload cap (design §8.4): ~6x the measured max delta (43.1 MB, n=60
#: worktrees on the Linux node, 2026-11-18) and equal to the scratchpad cap already in
#: force. Over it the move is refused ``working_set_over_cap`` naming the sizes.
DEFAULT_CAP_BYTES = 256 * 1024 * 1024

#: The working-set PROTOCOL a build speaks, carried as ``version`` on every consent
#: frame (``mobility._consent_frame``) and on the recall's ``workset_preflight``.
#: ``1`` = PR A (manifest + consent, nothing transferred); ``2`` = the transfer half
#: (snapshot, ``workset_plan``/``workset_fetch``, restore). The OWNER carries files only
#: when the destination's prepare says ``>= 2`` and the user's consent covers a manifest
#: that said ``carries_files: true``; any older peer keeps PR A's behaviour exactly.
#: Kept apart from ``WORKSET_VERSION`` (the block schema and a digest input) so the
#: negotiation can move without changing every scope digest.
WORKSET_TRANSFER_VERSION = 2

#: The lowest peer protocol the OWNER sends files to. Separate from the number this
#: build speaks so the two halves of a negotiation are separately addressable (and an
#: in-process test can make one relay "old" without making the other one forget).
WORKSET_TRANSFER_MIN_VERSION = 2

#: Config key for the per-move cap (``mesh.move.working_set_max_bytes``; AGENTS.md
#: "Adding a configuration key"). The default is ``DEFAULT_CAP_BYTES``.
CAP_CONFIG_PATH = ("mesh", "move", "working_set_max_bytes")
#: Config key for the destination's restore roots (``mesh.move.working_set_roots``;
#: security review #4245 S1). Mirrored by ``workset_transfer.DEFAULT_RESTORE_ROOTS``.
RESTORE_ROOTS_CONFIG_PATH = ("mesh", "move", "working_set_roots")
DEFAULT_RESTORE_ROOTS: tuple[str, ...] = ("~",)

#: The states a worktree row may carry (§3.4). PR A computes only the first and last;
#: the transfer half adds the middle three.
#: ``unclear``: the session's own calls ran here, it has unsaved work, and nothing says
#: whose it is. The gate refuses the move until a person takes or leaves each one.
WORKTREE_STATES = ("planned", "carried", "restored", "pending_restore", "left_behind", "unclear")

#: Why a worktree is ``left_behind`` (§3.4 plus the 2026-11-18 rulings). Machine codes
#: only; every surface renders the sentence from its own catalogue (design §12).
#: ``not_transferred`` is PR A's honest arrival state: the move was confirmed, but this
#: build does not carry worktrees yet, so each planned row ends up here on the receipt.
#: ``history_unscannable``: the outgoing history was too large (or unreadable) to scan, which
#: the security ruling treats exactly like a detected secret (no opt-in in v1).
LEFT_BEHIND_REASONS = (
    "contended",
    "outside_home",
    "unmerged",
    "in_progress_operation",
    "submodule",
    "lfs",
    "history_secret",
    "history_unscannable",
    "over_cap",
    "destination_conflict",
    "destination_cannot_clone",
    "unsupported_by_peer",
    "not_transferred",
    # Why a CONFIRMED move left the files on the source on a build that transfers
    # (QA Q3 / security-lead ruling, #4245 round 2).
    "kept_as_confirmed",
    "import_not_granted",
    # Shared with the transfer half (workset_transfer.py), one spelling each: a path
    # that cannot be recreated safely on the destination, and a destination that
    # lacks the free space the restore needs.
    "unsafe_path",
    "insufficient_space",
    # Decided before the move, so the preview can name every folder that stays.
    "left_by_choice",  # an ``unclear`` folder the person chose to leave
    "already_merged",  # clean, pushed, and its change is in the default branch
    "too_many_worktrees",  # past the destination's row limit (``MAX_PLANNED_WORKTREES``)
    "ownership_unknown",  # only mentioned, has unsaved work, and the ledger is unreadable
)

#: A person's answers for ``unclear`` folders, by the path the preview printed.
DECISIONS = ("take", "leave")

#: The most worktrees one move plans. Equal to the destination's ``MAX_OFFER_ROWS``
#: (``workset_move.py``), which declines later rows by name AFTER the move has started.
#: Applying it here, unsaved work first, puts that answer in the preview instead.
MAX_PLANNED_WORKTREES = 64

#: Bounds. Each is a ceiling far above anything observed, so it only stops a
#: pathological input from stalling a relay thread; none is a tuning knob.
_MAX_PROVENANCE = 4000  # file-provenance records read per session
_MAX_MENTIONED = 20  # mention-only worktrees listed on a block (display bound only)
#: Worktrees read at once. Each is ~12 short git processes that mostly wait, so a few
#: together cut a large preview's wall time; more only adds load to a busy machine.
_GIT_WORKERS = 6
#: Wall-clock budget for the unsaved-work check of MENTIONED folders. It is advice about
#: folders the move never touches, so it may not hold a preview up; a folder it did not
#: reach is reported as not checked, never as clean.
_MENTION_CHECK_S = 20.0
_MAX_LANDED_PATHS = 200  # files in a branch's diff before the merged check gives up
_MAX_STATUS_ENTRIES = 50_000  # porcelain entries per worktree
_CONTENT_SCAN_MAX_BYTES = 1024 * 1024  # §8.1: text files <= 1 MiB are content-scanned
_HISTORY_SCAN_MAX_BYTES = 64 * 1024 * 1024  # file bytes a preview reads from unpushed commits
_HISTORY_DIFF_MAX_BYTES = 16 * 1024 * 1024  # patch text compared by the merged check
_GIT_TIMEOUT_S = 30.0

#: An absolute or ``~/`` path inside text. Deliberately loose: a mention only becomes a
#: seed if it resolves to an existing directory inside a git work tree, so a false
#: match costs a few ``stat`` calls and nothing else.
_PATH_MENTION = re.compile(r"(?:(?<=[\s\"'`(=:])|^)((?:~|/)[A-Za-z0-9._@+\-/]{2,512})")


# ---------------------------------------------------------------------------
# Data shapes (frozen; the transfer half imports these)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Seed:
    """A path that says the session tree worked somewhere, and why we think so."""

    path: str
    #: ``cwd`` | ``provenance`` | ``created`` (the guard ledger, current generation) |
    #: ``recreated`` (a ledger row for a folder that is no longer provably the same one) |
    #: ``ran`` (the session's own tool calls) | ``mention``. A child's cwd/provenance is
    #: ``subagent:<id>``; its ``ran``/``mention`` keep their kind as a suffix.
    source: str


def mention_only(sources: Iterable[str]) -> bool:
    """Whether every source that found a worktree is a transcript MENTION.

    WHY IT MATTERS (review R8 / security S5, round 1). A mention is any ``~/`` path
    string in the transcript — a file the agent only READ, a path in fetched web
    text, ``find ~ -name .git`` output. Planning such a repository put the shared
    primary checkout (and other sessions' dirty counts) on the consent list, sent
    its remote to the destination's probe, and would ship it once bytes travel. A
    worktree the session never ran in (cwd) and never wrote through a file tool
    (provenance) is therefore listed ``mentioned`` — shown, never planned, never
    counted, never a digest input.
    """
    items = tuple(sources)
    return bool(items) and all(_source_kind(s) in ("mention", "named") for s in items)


def _source_kind(source: str) -> str:
    return source.rsplit(":", 1)[-1]


def ownership_unclear(sources: Iterable[str]) -> bool:
    """Whether the session WORKED here but nothing says the folder is its own.

    WHY (live moves, 2026-12-23): a session that runs from the home folder edits its
    worktrees through bash, which leaves neither a cwd nor a provenance record, so the
    folder used to fall through to ``mentioned`` and its uncommitted files stayed behind
    without a word. Its own calls are too weak to SEND a repository on (it may have run
    one command in somebody else's checkout) and too strong to ignore, so a person
    decides (state ``unclear``).
    """
    items = tuple(sources)
    return not mention_only(items) and all(
        _source_kind(s) in ("ran", "recreated", "mention", "named") for s in items
    )


@dataclass(frozen=True)
class Excluded:
    """A path withheld from the transfer. ``rule`` is a rule id or credential class,
    never the value."""

    path: str  # home-relative (~/...) when under home; repo-relative from the history scan
    #: secret_path | secret_content | unscannable, or for the outgoing commits
    #: history_secret_path | history_secret_content | history_unscannable
    why: str
    rule: str = ""
    #: Blob/tree id a history-scan finding is about (``workset_transfer.history_check``),
    #: so a finding is addressable by digest. Empty for manifest-time path/content hits.
    object: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"path": self.path, "why": self.why}
        if self.rule:
            out["rule"] = self.rule
        if self.object:
            out["object"] = self.object
        return out


@dataclass(frozen=True)
class Recipe:
    """How to recreate a dependency tree on the destination (§9). Listed, never run."""

    kind: str
    run: str
    cwd: str

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "run": self.run, "cwd": self.cwd}


@dataclass(frozen=True)
class LeftBehind:
    """A non-git item that stays on the source (dependency tree, build output)."""

    path: str
    kind: str  # dependency_tree | build_output | ignored | loose_file
    recipe: Recipe | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"path": self.path, "kind": self.kind}
        if self.recipe is not None:
            out["recipe"] = self.recipe.to_dict()
        return out


@dataclass(frozen=True)
class WorktreeFacts:
    """Everything the manifest says about one worktree. All read-only git facts.

    ``path``/``repo`` are home-relative (``~/...``) when under home — the form both
    devices understand (§7) — and ``abs_path``/``abs_repo`` keep the source's own
    absolute form for the transfer half, which runs on this device. The ``abs_*``
    fields never leave the owner (``to_dict`` omits them).
    """

    path: str
    repo: str
    abs_path: str
    abs_repo: str
    head: str = ""
    branch: str = ""
    upstream: str = ""
    remote_url: str = ""
    base: str = ""
    unpushed_commits: int = 0
    staged: int = 0
    unstaged: int = 0
    untracked: int = 0
    dirty_bytes: int = 0
    bundle_bytes: int = 0
    is_primary: bool = False
    sources: tuple[str, ...] = ()
    state: str = "planned"
    reason: str = ""
    #: Fingerprint of what is unsaved here (HEAD, status, sizes and times), and the same value
    #: once a person has answered for this folder: only then is it a digest input, so an
    #: answer never outlives the state it was given for (review M1). The session's own
    #: folders stay unbound; it keeps editing them while a queued move waits.
    fingerprint: str = ""
    decided: str = ""
    contended_by: tuple[str, ...] = ()
    excluded: tuple[Excluded, ...] = ()
    left_behind: tuple[LeftBehind, ...] = ()
    #: Toolchain marker files at the worktree root (``go.mod``, ``pnpm-lock.yaml``...),
    #: from ``workset_probe.TOOLCHAIN_MARKERS``. File NAMES only: the destination's
    #: probe turns them into "this device lacks <tool>" warnings (never a block), and
    #: it cannot read the source's tree, so the owner names them here.
    markers: tuple[str, ...] = ()

    @property
    def dirty_files(self) -> int:
        return self.staged + self.unstaged + self.untracked

    @property
    def unsaved(self) -> bool:
        """Work that exists only on this device: uncommitted files or unpushed commits."""
        return bool(self.dirty_files or self.unpushed_commits)

    @property
    def bytes(self) -> int:
        return self.dirty_bytes + self.bundle_bytes

    def to_dict(self) -> dict[str, Any]:
        if self.reason == "ownership_unknown":
            # Known only from a MENTION, so its facts stay on this device (the counts are
            # shown by ``Manifest.local_details``); the block names the folder and why.
            return {
                "path": self.path,
                "repo": self.repo,
                "state": self.state,
                "reason": self.reason,
                "sources": list(self.sources),
            }
        out: dict[str, Any] = {
            "path": self.path,
            "repo": self.repo,
            "head": self.head,
            "state": self.state,
            "unpushed_commits": self.unpushed_commits,
            "staged": self.staged,
            "unstaged": self.unstaged,
            "untracked": self.untracked,
            "bundle_bytes": self.bundle_bytes,
            "snapshot_bytes": self.dirty_bytes,
            "sources": list(self.sources),
            # Coordinator ruling (2026-11-18): whether the DESTINATION can clone the
            # primary with its own credential is the destination's answer, which the
            # owner cannot know by itself. This is the UNPROBED default every block
            # carries; the preflight (``mobility._workset_preflight_local``) asks the
            # destination (``net_session_move {phase: "workset_probe"}``) and replaces
            # it per row (``workset_probe.CLONE_CHECKS``) BEFORE the user confirms.
            "clone_check": "pending_destination",
            "markers": list(self.markers),
        }
        for key in ("branch", "upstream", "base", "remote_url"):
            value = getattr(self, key)
            if value:
                out[key] = value
        if self.is_primary:
            out["primary"] = True
        if self.reason:
            out["reason"] = self.reason
        if self.decided:
            out["decided"] = self.decided
        if self.contended_by:
            out["by"] = list(self.contended_by)
        return out


@dataclass(frozen=True)
class MentionedWork:
    """What a folder the transcript only MENTIONS holds. Never leaves this device."""

    path: str
    dirty_files: int = 0
    unpushed_commits: int = 0
    #: False: git could not answer, or not in time. Reported as unknown, never as clean.
    checked: bool = True
    #: The session's own commands spell this folder's path out (``workset_scan.named``).
    named: bool = False


@dataclass(frozen=True)
class RepoLeftover:
    """Work in a repository of this set that no worktree row shows: its stashes, and the
    branches checked out nowhere that have commits on no remote. A move carries neither,
    so both are named (review M4). A branch checked out in some worktree is left out: that
    folder is a row of its own, or another conversation's."""

    repo: str
    stashes: int = 0
    branches: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"repo": self.repo, "stashes": self.stashes, "branches": list(self.branches)}


@dataclass(frozen=True)
class Manifest:
    """The ``working_set`` block (§3.4) and the inputs of its scope digest (§3.5)."""

    to_device: str
    to_name: str
    worktrees: tuple[WorktreeFacts, ...] = ()
    cap_bytes: int = DEFAULT_CAP_BYTES
    state: str = "preflight"
    #: Whether the move that follows this manifest TRANSFERS the planned worktrees.
    #: ``False`` in PR A (the manifest is shown and confirmed, the work stays on the
    #: source and the receipt says so); the transfer half flips it. Surfaces branch on
    #: it for their sentence: "sends its working files there" vs "they stay here".
    carries_files: bool = False
    #: The OWNER (the device that keeps the files when they do not travel). Named on
    #: the block because a recall's surfaces run on the DESTINATION, where "this
    #: device" would name the wrong machine. Not a digest input.
    from_device: str = ""
    from_name: str = ""
    #: Home-relative worktrees the transcript only MENTIONS (``mention_only``):
    #: shown so the user knows they were seen and not included, never planned,
    #: never counted, never a digest input, never probed. Not part of ``empty``: a
    #: session that only read about a repository needs no confirmation.
    mentioned: tuple[str, ...] = ()
    #: Whether ANY source named the root session's working directory
    #: (``mobility._session_cwd_at``: wake index, marker, runtime record, ``cwd.json``).
    #: ``False`` means the plan cannot know where the session
    #: worked, so a ``mentioned`` worktree may be its real work rather than something
    #: it only read about — see :attr:`cwd_gap`. Not a digest input.
    cwd_known: bool = True
    #: Machine reason when ``cwd_known`` is false: ``not_recorded`` or ``rejected``.
    #: Rejected records are disclosed through metadata-only left-behind rows.
    cwd_unknown_reason: str = ""
    #: ``mentioned`` folders with unsaved work, or that could not be checked. Filled only
    #: for a preview, and OWNER-LOCAL: ``to_dict`` is what crosses the mesh and omits it,
    #: because these are facts about repositories the session merely read about.
    mentioned_work: tuple[MentionedWork, ...] = ()
    leftovers: tuple[RepoLeftover, ...] = ()

    @property
    def named_work(self) -> tuple[str, ...]:
        """Folders the session's own commands name by path that hold unsaved work, or that
        could not be checked. Never planned, but a move that leaves them needs a person to
        have read their names: ``sed -i``, ``cp`` or a script may have made that work, and
        no list of commands could tell (review M3). Paths only; the counts stay here."""
        return tuple(sorted(item.path for item in self.mentioned_work if item.named))

    @property
    def needs_answer(self) -> bool:
        """Whether the move waits for a person: files, a cwd gap, :attr:`named_work`, or a
        stash or side branch in a repository its commands ran in."""
        return not self.empty or self.cwd_gap or bool(self.named_work or self.leftovers)

    @property
    def empty(self) -> bool:
        """No worktree at all — the move needs no confirmation and the receipt carries
        no ``working_set`` key (frozen-contract parity for chat-only sessions)."""
        return not self.worktrees

    @property
    def cwd_gap(self) -> bool:
        """The session's cwd is unknown AND it mentions worktrees: needs confirmation.

        WHY (coordinator retest on v0.111.4): with no recorded cwd the mention rule
        (``mention_only``) still lists the worktree unplanned — a mention is never
        trusted as work, security S5 — but "only mentioned" is no longer a safe
        reading: it may be exactly where the session committed and edited. So the
        move asks instead of passing silently, nothing is planned or carried, and
        the preview says why (``workset_text``). The owner's gate treats this like a
        non-empty manifest, which is what makes ``--yes`` refuse it (#4380).
        """
        return not self.cwd_known and bool(self.mentioned)

    @property
    def cwd_rejected(self) -> bool:
        """Display-only cwd refusals require consent even for a keep copy."""
        return any(row.sources == ("cwd:rejected",) for row in self.worktrees)

    @property
    def planned(self) -> tuple[WorktreeFacts, ...]:
        return tuple(w for w in self.worktrees if w.state == "planned")

    @property
    def unclear(self) -> tuple[WorktreeFacts, ...]:
        """Folders a person must take or leave before this move may run."""
        return tuple(w for w in self.worktrees if w.state == "unclear")

    def local_details(self) -> dict[str, Any]:
        """The block members only THIS device's own preview may show (``mentioned_work``,
        and the counts ``WorktreeFacts.to_dict`` withholds). Never put this on the wire."""
        work = [asdict(item) for item in self.mentioned_work]
        work.extend(
            asdict(MentionedWork(w.path, w.dirty_files, w.unpushed_commits))
            for w in self.worktrees
            if w.reason == "ownership_unknown"
        )
        return {"mentioned_work": work} if work else {}

    @property
    def excluded(self) -> tuple[Excluded, ...]:
        return tuple(item for w in self.worktrees for item in w.excluded)

    @property
    def left_behind(self) -> tuple[LeftBehind, ...]:
        return tuple(item for w in self.worktrees for item in w.left_behind)

    @property
    def total_bytes(self) -> int:
        return sum(w.bytes for w in self.planned)

    @property
    def over_cap(self) -> bool:
        return self.total_bytes > self.cap_bytes

    def to_dict(self) -> dict[str, Any]:
        planned = self.planned
        return {
            "version": WORKSET_VERSION,
            "scope_digest": scope_digest(self),
            "state": self.state,
            "carries_files": self.carries_files,
            "destination": {"device_id": self.to_device, "name": self.to_name},
            "source": {"device_id": self.from_device, "name": self.from_name},
            "totals": {
                "worktrees": len(planned),
                "unpushed_commits": sum(w.unpushed_commits for w in planned),
                "dirty_files": sum(w.dirty_files for w in planned),
                "bytes": self.total_bytes,
                "cap_bytes": self.cap_bytes,
            },
            "worktrees": [w.to_dict() for w in self.worktrees],
            "excluded": [item.to_dict() for item in self.excluded],
            "left_behind": [item.to_dict() for item in self.left_behind],
            # Additive and absent when empty (frozen-contract parity).
            **({"mentioned": list(self.mentioned)} if self.mentioned else {}),
            **({"named_unsaved": list(self.named_work)} if self.named_work else {}),
            **({"only_here": [r.to_dict() for r in self.leftovers]} if self.leftovers else {}),
            "cwd_known": self.cwd_known,
            **({"cwd_unknown_reason": self.cwd_unknown_reason} if not self.cwd_known else {}),
        }


# ---------------------------------------------------------------------------
# The scope digest (§3.5) — what "confirmed" means
# ---------------------------------------------------------------------------


def scope_digest(manifest: Manifest) -> str:
    """``sha256:<hex>`` over WHICH trees go to WHICH device and what is withheld.

    Not a digest of the full manifest, deliberately (§3.5): a ``--queue``d session keeps
    editing until its turn ends, so byte-exact consent would refuse every queued move.
    The user confirms the SCOPE — a new worktree, a new withheld path, a different state
    or reason, or a different destination device id changes it, and the owner refuses
    ``working_set_changed`` rather than widening the move silently.

    NO SIZE INPUT WHILE NO BYTES TRAVEL (review R2, round 1). A power-of-two size
    bucket used to be an input here, and an active session crosses 512/1024/2048…
    bytes routinely while it waits at a queued or ``--wait`` safe point, so the resume
    prepare refused ``working_set_changed`` and the queue record failed — the exact
    case this digest exists to avoid. With ``carries_files`` false (PR A) the size
    describes nothing the user is consenting to send, and the gate re-checks
    ``over_cap`` against the current manifest on its own, so the bucket bought
    nothing, and it is not bound when files are carried either (``_artifact_binding``).

    NOT AN AUTHENTICATOR (security S9). The digest binds user intent and staleness:
    any ``move``-capable destination can read it from ``workset_preflight`` for
    itself. Authorisation stays the ``move`` capability (§8.2).

    BOUND TO THE AUTHENTICATED DESTINATION (security lead, 2026-11-18): ``to_device`` is
    the mesh device id the owner resolved/authenticated, never a display name, so a
    digest confirmed for one device cannot authorise a move to another. The lease
    epoch is NOT an input: it is minted by the prepare that the consent precedes, so
    it cannot exist when the user confirms. SEAM FOR THE TRANSFER HALF: it binds the
    staged, immutable artifact digests to the journal's epoch at prepare (P4) — extend
    ``_artifact_binding`` below rather than changing the inputs above, so a PR A
    consent stays comparable.
    """
    return _scope_digest_of(
        to_device=manifest.to_device,
        worktrees=[
            [w.path, w.repo, w.branch, w.state, w.reason, *([w.decided] if w.decided else [])]
            for w in manifest.worktrees
        ],
        excluded=[[item.path, item.why] for item in manifest.excluded],
        carries_files=manifest.carries_files,
        cwd_unknown_mentions=manifest.mentioned if manifest.cwd_gap else None,
        named_unsaved=manifest.named_work,
        only_here=[item.repo for item in manifest.leftovers],
    )


def _scope_digest_of(
    *,
    to_device: str,
    worktrees: Iterable[list[str]],
    excluded: Iterable[list[str]],
    carries_files: bool,
    cwd_unknown_mentions: Iterable[str] | None = None,
    named_unsaved: Iterable[str] = (),
    only_here: Iterable[str] = (),
) -> str:
    """The one canonical hash behind :func:`scope_digest` and :func:`block_scope_digest`.

    Shared so the destination's recompute of a peer's block (S13) can never drift
    from what the owner mints: a new digest input lands here, for both, or nowhere.

    ``cwd_unknown_mentions`` is the CWD GAP's scope (QA #4403, Q-4): the mentioned
    folders the user agreed to leave behind because the session's cwd is unknown.
    Without it a gap's digest was the empty plan's, so a "nothing here" digest from an
    unrelated session confirmed a gap move, and a folder mentioned after the
    confirmation did not read as ``working_set_changed``. Added ONLY when there is a
    gap (``None`` otherwise), so every non-gap digest is byte-identical to before.
    ``named_unsaved`` (``Manifest.named_work``) is an input under the same rule, and so is
    ``only_here``: the REPOSITORIES with stashes or side branches, not how many. Every
    session of a shared repository adds and drops those, so counting them would refuse a
    confirmed or queued move over somebody else's branch; the receipt names what is there.
    """
    payload = {
        "version": WORKSET_VERSION,
        "to_device": to_device,
        "worktrees": sorted(worktrees),
        "excluded": sorted(excluded),
        **_artifact_inputs(carries_files),
    }
    if cwd_unknown_mentions is not None:
        payload["cwd_unknown"] = sorted(str(p) for p in cwd_unknown_mentions)
    named = sorted(str(p) for p in named_unsaved)
    if named:
        payload["named_unsaved"] = named
    repos = sorted(str(p) for p in only_here)
    if repos:
        payload["only_here"] = repos
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def block_scope_digest(block: Mapping[str, Any], *, to_device: str) -> str:
    """Recompute the scope digest a ``working_set`` block's OWN rows name, for ``to_device``.

    WHY (#4245 security round 4, S13/M1): on a recall the block is the OWNER's answer
    and its ``scope_digest`` is the owner's claim. The destination keeps the planned
    rows of each block by digest, and the operator confirms a digest, so that claim
    must be checked: recomputed from the rows that were shown, with ``to_device``
    set to THIS device (never the block's own ``destination``), the digest names one
    row set for one device. A block whose claim differs is a forgery or a
    version skew, and either way it is not recorded (fail closed: no record, no
    files). Reads exactly the fields :meth:`Manifest.to_dict` writes for the inputs
    of :func:`scope_digest`: ``worktrees[].path/repo/branch/state/reason`` (absent
    keys are the empty string ``to_dict`` omits), top-level ``excluded[].path/why``
    and ``carries_files``.
    """
    rows = [r for r in block.get("worktrees") or [] if isinstance(r, Mapping)]
    withheld = [e for e in block.get("excluded") or [] if isinstance(e, Mapping)]
    return _scope_digest_of(
        to_device=to_device,
        worktrees=[
            [str(r.get(k) or "") for k in ("path", "repo", "branch", "state", "reason")]
            + ([str(r["decided"])] if r.get("decided") else [])
            for r in rows
        ],
        excluded=[[str(e.get("path") or ""), str(e.get("why") or "")] for e in withheld],
        carries_files=block.get("carries_files") is True,
        # The same gap rule as ``Manifest.cwd_gap``, read from the block's own fields.
        cwd_unknown_mentions=(
            [str(p) for p in block.get("mentioned") or []]
            if block.get("cwd_known") is False and block.get("mentioned")
            else None
        ),
        named_unsaved=[str(p) for p in block.get("named_unsaved") or []],
        only_here=[
            str(r.get("repo") or "") for r in block.get("only_here") or [] if isinstance(r, Mapping)
        ],
    )


def _artifact_binding(manifest: Manifest) -> dict[str, Any]:
    """Extra digest inputs that exist only when the move SENDS files.

    Empty while ``carries_files`` is false, so a "files stay" consent is immune to
    the session's own edits (see ``scope_digest``). When files are carried, only
    ``carries_files`` itself is bound, which the transfer half (PR B) relies on to
    keep a "they stay" consent from authorising a move that sends them.

    NO SIZE BUCKET, EVEN WHEN FILES TRAVEL (review R11, round 2). A bucket here would
    bring R2 back for every move that carries files: an active session crosses
    512/1024/2048… bytes while it waits at a queued or ``--wait`` safe point, and the
    resume would refuse ``working_set_changed``. Size is bounded where it is real —
    the gate re-checks ``over_cap`` against the current manifest, and the transfer
    enforces the cap on the bytes it stages — so the consent binds only that files
    travel at all.
    """
    return _artifact_inputs(manifest.carries_files)


def _artifact_inputs(carries_files: bool) -> dict[str, Any]:
    """:func:`_artifact_binding` by its one input, so a block recompute shares it."""
    if not carries_files:
        return {}
    return {"carries_files": True}


def transfer_binding(
    scope: str, *, lease_epoch: str, to_device: str, snapshots: Iterable[Mapping[str, Any]]
) -> str:
    """``sha256:`` binding the CONFIRMED scope digest to one prepare (design §4 P4).

    Computed by the owner right after it snapshots the planned worktrees, journaled with
    the move, and handed to the destination in the prepare reply: the confirmed scope,
    the lease epoch the prepare minted, the authenticated destination and the IMMUTABLE
    snapshot commit ids (path -> head/index/worktree, in plan order). Every later
    ``workset_plan``/``workset_fetch`` is authorised against the journal this digest
    names, so bytes can only leave for the scope the user confirmed, to the device it
    named, inside the move that minted the epoch.
    """
    rows = [
        [str(s.get("path")), str(s.get("head")), str(s.get("index")), str(s.get("worktree"))]
        for s in snapshots
    ]
    payload = {
        "scope_digest": scope,
        "lease_epoch": lease_epoch,
        "to_device": to_device,
        "snapshots": rows,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def restore_roots(root: Path | None = None) -> tuple[str, ...]:
    """``mesh.move.working_set_roots``: where on THIS device a moved repository may land.

    Security review #4245 S1: the destination's own allowlist of ``~``-relative roots
    (default ``("~",)``, i.e. anywhere the path rules in
    ``workset_transfer.primary_path_refusal`` allow). An absent key is the default;
    with it, an ABSENT repository is also cloned only beside existing ones (S9, round
    2: ``restore_roots_configured`` / ``workset_transfer.clone_parent_refusal``).
    A PRESENT value is taken as written, and an unreadable one is the empty tuple,
    which refuses every restore: an allowlist that cannot be read must narrow, never
    widen (unlike the cap, where a typo must not turn every move into a refusal).
    """
    from local_operator.network import store

    try:
        value = store.read_config(RESTORE_ROOTS_CONFIG_PATH, None, root)
    except Exception:  # noqa: BLE001 — unreadable: refuse rather than widen
        return ()
    if value is None:
        return DEFAULT_RESTORE_ROOTS
    if isinstance(value, str):
        value = [part.strip() for part in value.split(",")]
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(str(item) for item in value if str(item).strip())


def restore_roots_configured(root: Path | None = None) -> bool:
    """Whether the operator SET ``mesh.move.working_set_roots`` (S9, round 2).

    Unset is the default clone policy (``workset_transfer.clone_parent_refusal``: an
    absent repository is cloned only beside the user's existing repositories); set,
    the roots themselves decide. Unreadable reads as unset (the stricter policy).
    """
    from local_operator.network import store

    try:
        return store.read_config(RESTORE_ROOTS_CONFIG_PATH, None, root) is not None
    except Exception:  # noqa: BLE001 — unreadable: the stricter default
        return False


def cap_bytes(root: Path | None = None) -> int:
    """``mesh.move.working_set_max_bytes`` or :data:`DEFAULT_CAP_BYTES`.

    An unreadable or non-positive value falls back to the default rather than raising:
    a typo in config must not turn every move into a refusal (same rule as the audit
    log's bounds, ``audit._resolve``).
    """
    try:
        from local_operator.network import store

        value = int(store.read_config(CAP_CONFIG_PATH, DEFAULT_CAP_BYTES, root))
    except Exception:  # noqa: BLE001 — a bad value is the default, never a refusal
        return DEFAULT_CAP_BYTES
    return value if value > 0 else DEFAULT_CAP_BYTES


# ---------------------------------------------------------------------------
# Discovery (§3.2)
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def session_tree(root: Path, session_id: str) -> list[str]:
    """The session plus every subagent under it that has a directory on this device."""
    sessions = Path(root) / "sessions"
    return [
        sid for sid in tree_ids(root, session_id) if sid == session_id or (sessions / sid).is_dir()
    ]


def tree_ids(root: Path, session_id: str) -> list[str]:
    """The session plus every subagent it launched, recursively, in BFS order.

    Includes children whose own directory is gone: a finished subagent is cleaned up
    long before the worktree it created, and the ledger still names it as the creator.

    THE LINK IS READ FROM THE CHILD'S SIDE (live moves, 2026-12-23). This used to look
    for ``subagent-lane-*`` receipts in the PARENT's directory, but the harness writes
    them in the child's, so every real session read as having no subagents and none of
    their folders was ever considered. The guard's lineage registry names each child's
    parent in one file, and each session's own ``origin.json`` says it too. Receipts
    naming a child are still honoured. ``opener`` links are not followed: an opened
    session is separate work.
    """
    from local_operator.guardrails.evidence import _children_index
    from local_operator.guardrails.provenance import read_lineage

    children: dict[str, list[str]] = {}
    try:
        for child, row in read_lineage(root, strict=True).items():
            parent = row.get("parent")
            if isinstance(parent, str) and parent:
                children.setdefault(parent, []).append(child)
    except (OSError, ValueError):
        logger.warning("workset: lineage registry unreadable; origin.json only", exc_info=True)
    # BOTH, ALWAYS: the registry is this device's own launch log, so a subagent that arrived
    # from another device is in ``origin.json`` only (review of #5715).
    for parent, found in _children_index(Path(root) / "sessions").items():
        children.setdefault(parent, []).extend(found)
    seen = {session_id: None}  # insertion-ordered set: BFS order, no quadratic lookups
    queue = [session_id]
    for current in queue:
        for child in (*children.get(current, ()), *_receipt_children(Path(root), current)):
            if child not in seen and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", child):
                seen[child] = None
                queue.append(child)
    return list(seen)


def _receipt_children(root: Path, session_id: str) -> list[str]:
    directory = root / "sessions" / session_id
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        return []
    out = []
    for name in names:
        if name.startswith(("subagent-lane-", "subagent-stop-")):
            receipt = _read_json(directory / name)
            child = receipt.get("child_session_id") if isinstance(receipt, dict) else ""
            if isinstance(child, str) and child:
                out.append(child)
    return out


@dataclass(frozen=True)
class Discovery:
    """Every seed for a session tree, and whether the creation ledger could be read."""

    seeds: tuple[Seed, ...]
    ledger_readable: bool = True


def candidate_seeds(
    root: Path,
    session_ids: list[str],
    *,
    cwd_hint: str | None = None,
    home: Path | None = None,
    rejected: list[str] | None = None,
) -> list[Seed]:
    """:func:`collect_seeds` without the ledger verdict."""
    return list(
        collect_seeds(root, session_ids, cwd_hint=cwd_hint, home=home, rejected=rejected).seeds
    )


def collect_seeds(
    root: Path,
    session_ids: list[str],
    *,
    cwd_hint: str | None = None,
    home: Path | None = None,
    rejected: list[str] | None = None,
) -> Discovery:
    """Path seeds for every session in the tree (§3.2 step 2), in authority order.

    1. The recorded cwd: ``cwd_hint`` for the root session (the owner's
       ``_source_session_cwd``), else :func:`recorded_cwd`, for every subagent too.
    2. File-provenance records (``.file-provenance/*.json`` ``file.path``; metadata only).
    3. Worktrees the guard's creation ledger says this tree made. Asked BY CREATOR, so it
       needs neither a cwd nor a transcript, and a finished subagent's still count.
    4. Folders the tree's own tool calls ran in (``workset_scan``). Evidence of work, not
       of ownership (:func:`ownership_unclear`).
    5. Any other path in the transcript: a mention, listed and never planned.

    ``session_ids`` may name subagents whose directory is gone; they only feed (3). The
    session directory itself is never a seed.
    """
    from local_operator.network.workset_scan import read_evidence

    home_path = Path(home) if home is not None else Path.home()
    sessions = Path(root) / "sessions"
    seeds: list[Seed] = []
    mentions_seen: set[str] = set()
    for index, sid in enumerate(session_ids):
        tag = "" if index == 0 else f"subagent:{sid}"
        directory = sessions / sid
        if index and not directory.is_dir():
            continue
        # ONE RESOLVER FOR THE ROOT AND EVERY CHILD (``recorded_cwd``): a subagent's
        # own cwd lives in the same places its parent's does, and the bare marker
        # read it used to get missed an exec/TUI child's ``cwd.json`` entirely.
        # A ROOT HINT OF "" IS AN ANSWER, NOT A MISS (review #4403, R1-n2): the owner
        # already ran the five-step resolver (``_source_session_cwd``) and found
        # nothing, so resolving again here would repeat it — 16 MiB tail read and
        # all. Only ``None`` (no caller answer) resolves here.
        if index == 0 and cwd_hint is not None:
            recorded = cwd_hint
        else:
            recorded = recorded_cwd(root, sid, home=home_path, rejected=rejected)
        cwd = _absolute_seed(recorded, home_path)
        if cwd and os.path.realpath(cwd) != os.path.realpath(directory):
            seeds.append(Seed(cwd, tag or "cwd"))
        evidence = read_evidence(directory, home=home_path, cwd=cwd)
        if not evidence.complete:
            # The transcript is what says where bash worked. Unread, "nothing unclear"
            # would be a guess, so the move is refused like an unreadable repository.
            raise WorksetUnknown(
                "transcript", str(directory), "transcript unreadable", "transcript_unreadable"
            )
        seeds.extend(Seed(p, tag or "provenance") for p in sorted(evidence.wrote))
        seeds.extend(_provenance_seeds(directory, tag, evidence.calls, home_path))
        seeds.extend(Seed(p, f"{tag}:ran" if tag else "ran") for p in sorted(evidence.ran))
        seeds.extend(Seed(p, f"{tag}:named" if tag else "named") for p in sorted(evidence.named))
        fresh = evidence.mentions - mentions_seen
        mentions_seen |= fresh
        # A child's mention keeps its kind (``subagent:<id>:mention``) so ``mention_only``
        # can tell it from the child's own cwd.
        seeds.extend(Seed(p, f"{tag}:mention" if tag else "mention") for p in sorted(fresh))
    created, readable = _created_seeds(root, session_ids)
    return Discovery((*seeds, *created), readable)


def _provenance_seeds(
    directory: Path, tag: str, calls: Mapping[str, str], home: Path
) -> Iterable[Seed]:
    """Seeds from one session's ``.file-provenance`` records, by what each one proves.

    A RECORD IS NOT A WRITE (measured 2026-12-23: of 720 tool records in 40 sessions, 639
    were ``read`` or ``grep``, and a subagent's launch brief leaves one for every path its
    text names). Taking them all as "the session wrote here" planned repositories it had
    only read, which review R8/S5 forbids; it went unnoticed because subagents were never
    found. So: a write or edit owns the folder, a path in text or a read is a mention, and
    a call made inside another tool (``eval``), which could be either, is ``ran``. A
    record without a source class predates the field and keeps its old meaning.
    """
    from local_operator.network.workset_scan import WRITING_TOOLS

    try:
        records = sorted((directory / ".file-provenance").glob("*.json"))
    except OSError:
        return
    for record in records[:_MAX_PROVENANCE]:
        proof = _read_json(record)
        frozen = proof.get("file") if isinstance(proof, dict) else None
        path = _absolute_seed(frozen.get("path") if isinstance(frozen, dict) else None, home)
        if not path:
            continue
        kind = ""
        if proof.get("source_class") in ("user", "assistant"):
            kind = "mention"
        elif proof.get("source_class") is not None:
            tool = calls.get(str(proof.get("call_id") or ""))
            kind = "ran" if tool is None else ("" if tool in WRITING_TOOLS else "mention")
        if kind:
            yield Seed(path, f"{tag}:{kind}" if tag else kind)
        else:
            yield Seed(path, tag or "provenance")


def _created_seeds(root: Path, session_ids: Iterable[str]) -> tuple[list[Seed], bool]:
    """Seeds from the guard's creation ledger, and whether it could be read at all."""
    import sqlite3

    from local_operator.guardrails.provenance import worktrees_created_by

    try:
        rows = worktrees_created_by(session_ids, state_root=root)
    except (OSError, sqlite3.Error):
        logger.warning("workset: the creation ledger could not be read", exc_info=True)
        return [], False
    return [Seed(path, "created" if current else "recreated") for path, current in rows], True


def recorded_cwd(
    root: Path, session_id: str, *, home: Path | None = None, rejected: list[str] | None = None
) -> str:
    """``session_id``'s recorded working directory, or "" — the move's one resolver.

    Delegates to ``mobility._session_cwd_at`` (wake index → marker → runtime record
    → ``cwd.json``, each through the S-2 ``usable`` rule) so the
    manifest, the prepare's ``source_cwd`` and the stale-relay check can never
    disagree about where a session worked. Imported lazily: mobility imports this
    module the same way. Never raises — an unreadable record is "unknown", which
    the manifest reports (``cwd_known``) rather than failing the move. ``rejected``
    receives only safe reason codes for consent disclosure, never a rejected path.
    """
    try:
        from local_operator.network.mobility import _session_cwd_at

        return _session_cwd_at(Path(root), session_id, home=home, rejected=rejected)
    except Exception:  # noqa: BLE001
        logger.debug("workset: could not resolve %s's cwd", session_id, exc_info=True)
        return ""


def _usable_local_dir(path: str, home: Path) -> bool:
    """Whether ``path`` resolves to an existing directory under ``home`` (S4). Never raises."""
    try:
        real = os.path.realpath(path)
        real_home = os.path.realpath(str(home))
        under = real == real_home or real.startswith(real_home.rstrip(os.sep) + os.sep)
        return under and os.path.isdir(real)
    except (OSError, ValueError):
        return False


def _absolute_seed(value: object, home: Path) -> str:
    """``value`` with a leading ``~`` expanded against ``home``, or "" if not absolute.

    SEEDS ARE READ AS ABSOLUTE PATHS (security S-2, round 9). A recorded ``~/proj``
    is the user's home spelled the short way — the transcript mentions are already
    expanded the same way below — and must reach its repo; a relative value would
    otherwise resolve against the RELAY process's cwd and could seed an unrelated
    tree, so it is dropped rather than guessed at.
    """
    if not isinstance(value, str) or not value.strip():
        return ""
    text = value.strip()
    if text == "~" or text.startswith("~/"):
        text = str(home) + text[1:]
    return text if os.path.isabs(text) else ""


def _git_env() -> dict[str, str]:
    env = dict(os.environ)
    # Read-only probes: never take the index lock (``status`` would otherwise refresh
    # the index of a tree another writer is using) and never prompt.
    env["GIT_OPTIONAL_LOCKS"] = "0"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env.pop("GIT_DIR", None)
    env.pop("GIT_WORK_TREE", None)
    env.pop("GIT_INDEX_FILE", None)
    return env


class WorksetUnknown(Exception):
    """A fact the consent depends on could not be read (manager ruling, 2026-11-18).

    FAIL CLOSED: an unreadable ``git status`` or ``worktree list`` is exactly the
    silent-loss case this module exists to stop, so it is never read as "clean". The
    owner refuses the move ``working_set_unknown`` naming ``step`` and ``repo``; the
    explicit escape is ``--without-working-set``.
    """

    def __init__(self, step: str, repo: str = "", detail: str = "", cause: str = "") -> None:
        super().__init__(f"{step} failed in {repo or '?'}: {detail}")
        self.step = step
        self.repo = repo
        self.detail = detail
        #: One of :data:`GIT_FAILURE_CAUSES` — the CLASS of git's error, never its
        #: text (which can carry paths outside home or a remote's error body).
        self.cause = cause if cause in GIT_FAILURE_CAUSES else "git_error"


#: What a failed read-only git call is classed as (review U6, round 1): enough for the
#: user to know what to fix ("dubious ownership" needs ``safe.directory``; a corrupt
#: index needs ``git status`` run by hand) without echoing git's stderr. Every
#: surface renders the sentence from its own catalogue; an unknown class is shown
#: as ``git_error``.
GIT_FAILURE_CAUSES = (
    "not_a_repository",
    "dubious_ownership",
    "index_corrupt",
    "object_corrupt",
    "git_missing",
    "timeout",
    "git_error",
    # Not git's: the conversation's own transcript could not be read to its end.
    "transcript_unreadable",
)


def git_failure_cause(stderr: bytes | str = b"", exc: BaseException | None = None) -> str:
    """Class git's failure (a stderr text or a launch exception) into a cause code."""
    if isinstance(exc, FileNotFoundError):
        return "git_missing"
    if isinstance(exc, subprocess.TimeoutExpired):
        return "timeout"
    text = (stderr.decode("utf-8", "replace") if isinstance(stderr, bytes) else stderr).lower()
    if "dubious ownership" in text or "safe.directory" in text:
        return "dubious_ownership"
    if "index file" in text or "index uses" in text:
        return "index_corrupt"
    if "not a git repository" in text:
        return "not_a_repository"
    if "bad object" in text or "corrupt" in text or "loose object" in text:
        return "object_corrupt"
    return "git_error"


def _git(
    cwd: Path | str,
    *args: str,
    binary: bool = False,
    limit: int = 0,
    required: str = "",
    stdin: bytes | None = None,
) -> Any:
    """Run one read-only git command; ``None`` on failure (absent ref, not a repo).

    ``required`` names the step when the answer is load-bearing for consent: a failure
    then raises :class:`WorksetUnknown` instead of reading as "nothing there".

    ``limit`` STREAMS: at most ``limit`` bytes are read and the process is killed past
    it, so an enormous ``git log -p`` cannot be buffered whole in the relay (the
    caller sees ``len(out) == limit`` and treats the range as unscannable).
    """
    command = ["git", "-C", str(cwd), *args]
    stderr = b""
    try:
        if limit:
            with subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=_git_env()
            ) as process:
                assert process.stdout is not None
                out = process.stdout.read(limit)
                truncated = len(out) >= limit
                if truncated:
                    process.kill()
                code = process.wait(timeout=_GIT_TIMEOUT_S)
            if truncated:
                return out if binary else out.decode("utf-8", "replace")
        else:
            completed = subprocess.run(
                command,
                input=stdin,
                stdin=subprocess.DEVNULL if stdin is None else None,
                capture_output=True,
                env=_git_env(),
                timeout=_GIT_TIMEOUT_S,
                check=False,
            )
            out, code, stderr = completed.stdout, completed.returncode, completed.stderr
    except (OSError, subprocess.SubprocessError) as exc:
        if required:
            raise WorksetUnknown(
                required, str(cwd), type(exc).__name__, git_failure_cause(exc=exc)
            ) from exc
        return None
    if code != 0:
        if required:
            raise WorksetUnknown(
                required, str(cwd), f"git exited {code}", git_failure_cause(stderr or b"")
            )
        return None
    return out if binary else out.decode("utf-8", "replace").strip()


def _nearest_existing_dir(path: str) -> Path | None:
    current = Path(os.path.normpath(path))
    for _ in range(64):
        try:
            if current.is_dir():
                return current
        except OSError:
            return None
        if current.parent == current:
            return None
        current = current.parent
    return None


def _work_tree_top(directory: Path) -> Path | None:
    """The work-tree root containing ``directory`` by walking up for ``.git`` (a stat
    walk, no subprocess — mentions can be thousands of paths)."""
    found = _walk_up_for_git(directory)
    if found is not None:
        return found
    # THE LINK'S TARGET, WHEN ITS OWN PATH FINDS NOTHING (security S-3, round 9). A
    # cwd symlinked into a repo SUBDIRECTORY (``~/work -> ~/repo/sub``) walks up the
    # link's parents (``~``), never the target's (``~/repo``), so the repo was missed
    # and its working set never shown. The literal walk runs first so a path that
    # already finds a repo keeps the spelling the user recorded.
    try:
        real = directory.resolve()
    except (OSError, RuntimeError):  # a symlink loop, or a path that cannot resolve
        return None
    return _walk_up_for_git(real) if real != directory else None


def _walk_up_for_git(directory: Path) -> Path | None:
    current = directory
    for _ in range(64):
        if (current / ".git").exists():
            return current
        if current.parent == current:
            return None
        current = current.parent
    return None


#: How much of a ``.git`` file :func:`_broken_gitdir_pointer` reads. A ``gitdir:``
#: line is one path; 4096 covers PATH_MAX on Linux and macOS (1024).
_GITDIR_POINTER_MAX_BYTES = 4096


def _broken_gitdir_pointer(top: Path) -> bool:
    """Whether ``top/.git`` is a ``gitdir:`` pointer FILE whose target is gone.

    A linked worktree or submodule carries a ``.git`` file naming its real gitdir; a
    removed gitdir leaves the pointer behind. Stat-only so the cause code does not
    depend on how a given git version words the failure. Relative targets resolve
    against the pointer file's directory, as git resolves them. Anything unreadable
    or unparseable returns False and is left to git (still fail-closed there).
    """
    pointer = top / ".git"
    try:
        if not pointer.is_file():
            return False
        # A BOUNDED PREFIX (review N-1, round 9): a real pointer is one short line,
        # and a ``.git`` that is some other, huge file must not be read whole just
        # to learn that it is not a pointer.
        with pointer.open("rb") as handle:
            head = handle.read(_GITDIR_POINTER_MAX_BYTES)
        first = head.decode("utf-8", "replace").splitlines()[:1]
    except OSError:
        return False
    if not first or not first[0].startswith("gitdir:"):
        return False
    target = first[0][len("gitdir:") :].strip()
    if not target:
        return False
    resolved = Path(target) if os.path.isabs(target) else top / target
    try:
        return not resolved.exists()
    except OSError:
        return False


@dataclass(frozen=True)
class Candidate:
    """A worktree this session tree touched, before facts are read."""

    path: Path
    common_dir: Path
    primary: Path
    is_primary: bool
    sources: tuple[str, ...] = field(default_factory=tuple)


def _worktree_list(top: Path) -> list[Path]:
    # REQUIRED (fail closed): a directory with a ``.git`` that git cannot list is a
    # repository whose worktrees this session may have used; "none" would be a guess.
    listing = _git(top, "worktree", "list", "--porcelain", required="worktree_list")
    if not isinstance(listing, str):
        return [top]
    paths = []
    for line in listing.splitlines():
        if line.startswith("worktree "):
            paths.append(Path(line[len("worktree ") :]))
    return paths or [top]


def _worktree_list_quiet(top: Path) -> list[Path]:
    """``_worktree_list`` for a DESCRIPTIVE use (nested-worktree filtering): a failure
    here only means nothing is filtered, so it must not refuse the move."""
    try:
        return _worktree_list(top)
    except WorksetUnknown:
        return []


def discover_worktrees(seeds: Iterable[Seed]) -> list[Candidate]:
    """Resolve seeds to the worktrees that contain them (§3.2 steps 3–5).

    A seed is attributed to the DEEPEST registered worktree containing it, so a path
    inside ``<repo>/.worktrees/x`` attributes to ``x`` and never to the primary checkout
    that physically contains it; a sibling worktree of the same repository nobody
    touched is never included. Every kept worktree records the sources that kept it.
    """
    # A long conversation names thousands of paths in a few folders, so each folder is
    # walked and resolved once, and each worktree once per repository.
    tops: dict[Path, dict[str, None]] = {}
    walked: dict[Path, Path | None] = {}
    for seed in seeds:
        # A RELATIVE SEED NAMES NOTHING HERE. Every seed source records an absolute
        # path when it records a real one; a relative value is what a session built
        # without a cwd leaves behind (``Session`` defaults its cwd to ``"."``, and that
        # reaches the wake index the owner reads first). Resolving it would anchor it
        # to the RELAY process's own working directory, inventing a working set the
        # conversation never touched and refusing the move ``working_set_unconfirmed``
        # (the full-suite queued-move e2e, whose relay ran inside the repo checkout).
        # A move with nothing to carry must proceed exactly as before the gate existed.
        if not os.path.isabs(seed.path):
            continue
        directory = _nearest_existing_dir(seed.path)
        if directory is None:
            continue
        if directory not in walked:
            walked[directory] = _work_tree_top(directory)
        top = walked[directory]
        if top is None:
            continue
        tops.setdefault(top, {})[f"{seed.source}\0{directory}"] = None
    # Group by repository, read each repository's worktree list once.
    #
    # FAIL CLOSED ON A TOP THE SESSION WORKED IN (review R4, round 1): ``top`` holds a
    # ``.git`` entry by construction, so a failing ``rev-parse`` there is never "not a
    # repository" — it is a removed gitdir a ``.git`` file still points at, a
    # ``safe.directory`` "dubious ownership" refusal, or git missing from the relay's
    # PATH. Skipping it read as "no working files" and let the move go ahead without
    # a word, so it raises ``WorksetUnknown`` (step ``discover``). A top found ONLY
    # through transcript mentions is the exception: it is never planned
    # (``mention_only``), so an unreadable one is simply not listed rather than
    # refusing a move over a repository the session merely read about.
    #
    # STRICTNESS IS DECIDED PER REPOSITORY, NOT BY ITS FIRST TOP (review R10, round
    # 2). Seeds arrive cwd, provenance, then mentions, per session, so a root's
    # mention of worktree A could be seen before a subagent's cwd in worktree B of
    # the same repository. Listing that repository quietly because A came first meant
    # a failing ``git worktree list`` left ``worktrees == [A]`` and B was dropped
    # without a word. So every top is resolved to its repository first, and the
    # repository is listed strictly from a top the session worked in whenever it has
    # one.
    by_repo: dict[Path, tuple[Path, list[Path]]] = {}
    commons: dict[Path, Path] = {}
    members: dict[Path, list[tuple[Path, bool]]] = {}
    asked = _common_dirs(tops)
    for top, tagged in tops.items():
        passive = mention_only(item.split("\0", 1)[0] for item in tagged)
        if _broken_gitdir_pointer(top):
            # Classed from the filesystem, not from git's stderr: git 2.50 says "not a
            # git repository" here while CI's git 2.56 words it differently (the
            # PR #4241 merge gate read `git_error`). Still fail closed for a top the
            # session worked in; a mention-only top is simply not listed, as below.
            if passive:
                continue
            raise WorksetUnknown(
                "discover", str(top), "gitdir pointer target is missing", "not_a_repository"
            )
        common = asked[top]
        if isinstance(common, WorksetUnknown):
            if passive:
                continue
            raise common
        if not isinstance(common, str) or not common:
            if passive:
                continue
            raise WorksetUnknown("discover", str(top), "empty git-common-dir")
        common_dir = Path(common)
        commons[top] = common_dir
        members.setdefault(common_dir, []).append((top, passive))
    for common_dir, repo_tops in members.items():
        worked_in = [top for top, passive in repo_tops if not passive]
        if worked_in:
            worktrees = _worktree_list(worked_in[0])
        else:
            first = repo_tops[0][0]
            worktrees = _worktree_list_quiet(first) or [first]
        primary = worktrees[0] if worktrees else repo_tops[0][0]
        by_repo[common_dir] = (primary, worktrees)
    roots: dict[Path, dict[str, Path]] = {}
    for common_dir, (_primary, worktrees) in by_repo.items():
        resolved = roots.setdefault(common_dir, {})
        for worktree in worktrees:
            resolved.setdefault(os.path.realpath(worktree), worktree)
    holders: dict[str, Path | None] = {}
    kept: dict[Path, tuple[Path, dict[str, None]]] = {}
    for top, tagged in tops.items():
        common_path = commons.get(top)
        if common_path is None or common_path not in by_repo:
            continue
        for item in tagged:
            source, directory = item.split("\0", 1)
            if directory not in holders:
                holders[directory] = _deepest_containing(directory, roots[common_path])
            target = holders[directory]
            if target is not None:
                kept.setdefault(target, (common_path, {}))[1][source] = None
    found = [
        Candidate(
            path=target,
            common_dir=common_path,
            primary=by_repo[common_path][0],
            is_primary=(target == by_repo[common_path][0]),
            sources=tuple(sources),
        )
        for target, (common_path, sources) in kept.items()
    ]
    return sorted(found, key=lambda c: str(c.path))


def _common_dirs(tops: Iterable[Path]) -> dict[Path, Any]:
    """Each top's git common dir, or the :class:`WorksetUnknown` that asking raised. The
    caller decides which failures matter; asking is all that runs side by side here."""

    def ask(top: Path) -> Any:
        if _broken_gitdir_pointer(top):
            return None  # the caller classes it from the filesystem
        try:
            return _git(
                top,
                "rev-parse",
                "--path-format=absolute",
                "--git-common-dir",
                required="discover",
            )
        except WorksetUnknown as failure:
            return failure

    items = list(tops)
    return dict(zip(items, _in_parallel(ask, items), strict=True))


def _deepest_containing(directory: str, roots: Mapping[str, Path]) -> Path | None:
    """The worktree of ``roots`` (resolved path -> worktree) that holds ``directory``."""
    at = os.path.realpath(directory)
    while at not in roots:
        parent = os.path.dirname(at)
        if parent == at:
            return None
        at = parent
    return roots[at]


# ---------------------------------------------------------------------------
# Per-worktree facts (§3.3)
# ---------------------------------------------------------------------------


def home_relative(path: Path | str, home: Path) -> str:
    """``~/<tail>`` for a path under ``home``, else the absolute path unchanged."""
    text = os.path.normpath(str(path))
    base = os.path.normpath(str(home))
    if text == base:
        return "~"
    if text.startswith(base + os.sep):
        return "~/" + text[len(base) + 1 :]
    return text


def _strip_userinfo(url: str) -> str:
    """Drop ``user:token@`` from an https remote: a URL that embeds a credential must
    not reach a manifest the destination and the user's screen both see."""
    return re.sub(r"^([a-z][a-z0-9+.-]*://)[^/@]*@", r"\1", url, flags=re.IGNORECASE)


def _parse_status(raw: bytes) -> tuple[list[str], list[str], list[str], bool]:
    """``git status --porcelain=v2 -z`` → (staged, unstaged, untracked, unmerged)."""
    staged: list[str] = []
    unstaged: list[str] = []
    untracked: list[str] = []
    unmerged = False
    parts = raw.split(b"\0")
    index = 0
    while index < len(parts) and index < _MAX_STATUS_ENTRIES:
        entry = parts[index].decode("utf-8", "surrogateescape")
        index += 1
        if not entry:
            continue
        kind = entry[0]
        if kind == "1":
            fields = entry.split(" ", 8)
            xy, path = fields[1], fields[8]
        elif kind == "2":
            fields = entry.split(" ", 9)
            xy, path = fields[1], fields[9]
            index += 1  # the original path follows as its own NUL-separated field
        elif kind == "u":
            unmerged = True
            continue
        elif kind == "?":
            untracked.append(entry[2:])
            continue
        else:
            continue
        if xy[0] != ".":
            staged.append(path)
        if xy[1] != ".":
            unstaged.append(path)
    return staged, unstaged, untracked, unmerged


def _in_progress_operation(git_dir: Path) -> bool:
    return any(
        (git_dir / name).exists()
        for name in (
            "MERGE_HEAD",
            "CHERRY_PICK_HEAD",
            "REVERT_HEAD",
            "rebase-merge",
            "rebase-apply",
            "BISECT_LOG",
        )
    )


def classify_exclusions(
    worktree: Path, entries: Iterable[str], *, home: Path, staged: Iterable[str] = ()
) -> list[Excluded]:
    """Dirty/untracked files withheld from the transfer (§8.1), each by name.

    Path classifier first (``supplements/denylist.is_sensitive`` — the one the peer
    file-read and upload gates use), then ``workset_transfer.scan_content``, the rule the
    transfer applies to the same bytes. A file it cannot check (binary, or over 1 MiB) is
    ``unscannable``: that one file stays and the rest of its folder travels. A hit names
    the rule id or the credential class, never the value; the file's content never leaves
    this function. ``staged``: the entries whose index copy differs from HEAD.
    """
    from local_operator.network.workset_transfer import scan_content
    from local_operator.supplements.denylist import is_sensitive

    in_index = set(staged)
    verdicts: dict[str, Excluded | None] = {}
    for relative in dict.fromkeys(entries):
        absolute = worktree / relative
        shown = home_relative(absolute, home)
        rule = is_sensitive(str(absolute), cwd=str(worktree))
        if rule:
            verdicts[relative] = Excluded(shown, "secret_path", rule)
            continue
        verdicts[relative] = None
        if absolute.is_symlink() or not absolute.is_file():
            continue  # a deletion, a link (its target is not read) or a nested folder
        data: bytes | None = None
        size = 0
        try:
            size = absolute.stat().st_size
            if size <= _CONTENT_SCAN_MAX_BYTES:
                data = absolute.read_bytes()
        except OSError:
            data = None  # there, but unreadable: unscannable, never clean
        for why, label in scan_content(data, size, max_bytes=_CONTENT_SCAN_MAX_BYTES)[:1]:
            verdicts[relative] = Excluded(shown, why, label)
    # QA Q4 (#4245): the STAGED copy travels too (the snapshot's index commit), and it
    # can hold a secret the working file no longer does — or the working file is gone.
    # Scanned here so the consent screen lists it withheld; the snapshot then reverts
    # that index entry (``_trees``) instead of the outgoing-object scan refusing the
    # whole worktree as a "history" secret with push-or-rewrite advice. All in two
    # processes: one per changed file was most of a dirty worktree's preview time.
    unsettled = [relative for relative, verdict in verdicts.items() if verdict is None]
    for relative, copy, size in _index_blobs(worktree, unsettled):
        for why, label in scan_content(copy, size, max_bytes=_CONTENT_SCAN_MAX_BYTES)[:1]:
            # An index copy equal to HEAD's is not sent, so an image deleted or replaced
            # by text must not be withheld for what it used to be.
            if why == "unscannable" and relative not in in_index:
                continue
            verdicts[relative] = Excluded(home_relative(worktree / relative, home), why, label)
    return [verdict for verdict in verdicts.values() if verdict is not None]


def _index_blobs(worktree: Path, paths: list[str]) -> Iterable[tuple[str, bytes | None, int]]:
    """``(path, bytes, size)`` of the staged copy of each of ``paths``.

    Sizes first, then only the blobs small enough to scan, so a huge staged file is
    never read (its bytes are ``None``). ``cat-file --batch`` takes one name per line, so
    a path holding a newline is asked for on its own.
    """
    plain = [p for p in paths if "\n" not in p]
    for path in (p for p in paths if "\n" in p):
        blob = _git(
            worktree,
            "cat-file",
            "blob",
            f":{path}",
            binary=True,
            limit=_CONTENT_SCAN_MAX_BYTES + 1,
        )
        if isinstance(blob, bytes):
            yield path, blob, len(blob)
    if not plain:
        return
    names = "".join(f":{p}\n" for p in plain).encode("utf-8", "surrogateescape")
    sizes = _git(worktree, "cat-file", "--batch-check", binary=True, stdin=names)
    lines = sizes.split(b"\n")[: len(plain)] if isinstance(sizes, bytes) else []
    wanted: list[tuple[str, bytes]] = []
    for path, line in zip(plain, lines, strict=False):
        fields = line.split(b" ")
        # "<oid> blob <size>"; anything else is "<name> missing" (untracked, deleted).
        if len(fields) != 3 or fields[1] != b"blob":
            continue
        if int(fields[2]) > _CONTENT_SCAN_MAX_BYTES:
            yield path, None, int(fields[2])
        else:
            wanted.append((path, fields[0]))
    if not wanted:
        return
    oids = b"".join(oid + b"\n" for _path, oid in wanted)
    raw = _git(worktree, "cat-file", "--batch", binary=True, stdin=oids)
    at = 0
    for path, _oid in wanted if isinstance(raw, bytes) else []:
        header, _, _ = raw[at:].partition(b"\n")
        size = int(header.split(b" ")[2])
        start = at + len(header) + 1
        yield path, raw[start : start + size], size
        at = start + size + 1  # the newline after the blob


def _history_exclusions(worktree: Path, *, home: Path) -> tuple[list[Excluded], bool]:
    """What the OUTGOING history holds that may not travel (§8.1, ruled 2026-11-18: no
    opt-in in v1). Returns (findings, scanned).

    A bundle carries every blob of the commits it contains, so history cannot be
    path-filtered: any hit leaves the whole worktree behind. The scan is the transfer's
    own (``workset_transfer.history_check``: raw blobs, so no attribute, textconv or
    binary marking hides one), over ``HEAD --not --remotes``, the owner-side stand-in for
    the transfer's ``<tips> --not <have>``. ``scanned`` is False when it could not be
    done: unverifiable is unscannable (security ruling), never "clean".
    """
    from local_operator.network.workset_transfer import MoveWorksetError, history_check

    try:
        check = history_check(
            worktree, ["HEAD"], [], against_remotes=True, max_total_bytes=_HISTORY_SCAN_MAX_BYTES
        )
    except (MoveWorksetError, OSError, subprocess.SubprocessError):
        return [], False
    found: dict[tuple[str, str, str], Excluded] = {}
    for item in check.findings:
        shown = home_relative(worktree / item.path if item.path else worktree, home)
        found.setdefault((shown, item.why, item.rule), Excluded(shown, item.why, item.rule))
    return list(found.values()), True


#: Every ``Recipe.run`` this build writes, by ``Recipe.kind`` — THE CLOSED SET a
#: peer's recipe is checked against (security S11, round 3). A recipe's ``run`` is a
#: command the consent card, the receipt and the model's arrival note all show as
#: "recreate with: <run>", and on a recall it is the REMOTE owner that computed the
#: block, so a hostile owner could otherwise write any command there.
#: ``dependency_left_behind`` builds its recipes from these constants, so the table
#: cannot drift from what an honest peer of this build sends.
RECIPE_RUNS: dict[str, tuple[str, ...]] = {
    "pnpm_share_primary": ("rm -rf node_modules && ln -s ../../node_modules node_modules",),
    "pnpm": ("pnpm install --frozen-lockfile",),
    "npm": ("npm ci",),
    "yarn": ("yarn install --immutable", "yarn install --frozen-lockfile"),
    "uv": ("uv venv && uv sync --frozen",),
}

#: ``uv_pip`` names the worktree's first ``requirements*.txt`` (a glob match, so the
#: name is the only variable part); only a shell-inert name is accepted from a peer.
_UV_PIP_RUN = re.compile(r"uv venv && uv pip install -r requirements[A-Za-z0-9._-]*\.txt")


def trusted_recipe(raw: Any) -> dict[str, Any] | None:
    """``raw`` (a peer's ``left_behind[].recipe``) if this build would have written
    it, else ``None`` — the row then reads as a tree with no recipe, never a command
    of the peer's choosing (security S11). ``cwd`` is shown as a path, not run."""
    if not isinstance(raw, Mapping):
        return None
    kind = str(raw.get("kind") or "")
    run = str(raw.get("run") or "")
    known = run in RECIPE_RUNS.get(kind, ()) or (
        kind == "uv_pip" and _UV_PIP_RUN.fullmatch(run) is not None
    )
    if not known:
        return None
    return {"kind": kind, "run": run, "cwd": str(raw.get("cwd") or "")}


def dependency_left_behind(worktree: Path, primary: Path, *, home: Path) -> list[LeftBehind]:
    """Dependency trees present in ``worktree`` that never travel, with the §9 recipe."""
    shown_cwd = home_relative(worktree, home)
    out: list[LeftBehind] = []
    node_modules = worktree / "node_modules"
    if node_modules.exists() or node_modules.is_symlink():
        recipe: Recipe | None = None
        if (worktree / "pnpm-lock.yaml").is_file():
            shares = (
                worktree != primary
                and worktree.parent == primary / ".worktrees"
                and (primary / "node_modules").is_dir()
                and _same_bytes(worktree / "pnpm-lock.yaml", primary / "pnpm-lock.yaml")
            )
            recipe = (
                Recipe("pnpm_share_primary", RECIPE_RUNS["pnpm_share_primary"][0], shown_cwd)
                if shares
                else Recipe("pnpm", RECIPE_RUNS["pnpm"][0], shown_cwd)
            )
        elif (worktree / "package-lock.json").is_file():
            recipe = Recipe("npm", RECIPE_RUNS["npm"][0], shown_cwd)
        elif (worktree / "yarn.lock").is_file():
            berry, classic = RECIPE_RUNS["yarn"]
            run = berry if (worktree / ".yarnrc.yml").is_file() else classic
            recipe = Recipe("yarn", run, shown_cwd)
        out.append(LeftBehind(home_relative(node_modules, home), "dependency_tree", recipe))
    venv = worktree / ".venv"
    if venv.exists():
        recipe = None
        if (worktree / "uv.lock").is_file():
            recipe = Recipe("uv", RECIPE_RUNS["uv"][0], shown_cwd)
        else:
            requirements = sorted(worktree.glob("requirements*.txt"))
            if requirements:
                recipe = Recipe(
                    "uv_pip", f"uv venv && uv pip install -r {requirements[0].name}", shown_cwd
                )
        out.append(LeftBehind(home_relative(venv, home), "dependency_tree", recipe))
    return out


def _same_bytes(a: Path, b: Path) -> bool:
    try:
        return a.read_bytes() == b.read_bytes()
    except OSError:
        return False


@dataclass(frozen=True)
class _Status:
    """One ``git status``: the changes, and the branch facts the same call reports."""

    staged: list[str]
    unstaged: list[str]
    untracked: list[str]
    unmerged: bool
    truncated: bool
    head: str  # "" on an unborn branch
    branch: str  # "" when detached
    upstream: str  # "" when unset, or set to a remote branch that is gone

    @property
    def paths(self) -> list[str]:
        return list(dict.fromkeys([*self.staged, *self.unstaged, *self.untracked]))


def _status(path: Path) -> _Status:
    """Read one worktree's status; :class:`WorksetUnknown` when git cannot say (a failed
    ``status`` is not clean).

    ``--branch`` IN THE SAME CALL because a preview's time is process starts, not git's
    work: on a loaded machine each one took about a second (2026-12-23), and HEAD, the
    branch and its upstream used to be three more per worktree.
    """
    out = _git(
        path,
        "status",
        "--porcelain=v2",
        "--branch",
        "--no-ahead-behind",
        "-z",
        "--untracked-files=all",
        binary=True,
        required="status",
    )
    raw = out if isinstance(out, bytes) else b""
    staged, unstaged, untracked, unmerged = _parse_status(raw)
    facts: dict[str, str] = {}
    for entry in raw.split(b"\0"):
        if not entry.startswith(b"# "):
            break  # headers come first
        key, _, value = entry[2:].decode("utf-8", "surrogateescape").partition(" ")
        facts[key] = value
    # NESTED REGISTERED WORKTREES ARE NOT THIS TREE'S DIRTY STATE. A primary whose
    # ``.worktrees/`` is not gitignored reports each nested worktree as an untracked
    # directory (an embedded repository); snapshotting that would carry it as a gitlink
    # and double-count it. Each nested worktree is its own manifest row (or not part
    # of this session at all), so it is dropped from this tree's set. Git reports an
    # embedded repository with a trailing slash, so a tree without one skips the listing.
    if any(entry.endswith("/") for entry in untracked):
        nested = [
            os.path.relpath(other, path)
            for other in _worktree_list_quiet(path)
            if other != path and str(other).startswith(str(path).rstrip(os.sep) + os.sep)
        ]
        untracked = [
            entry
            for entry in untracked
            if not any(
                entry.rstrip("/") == prefix or entry.startswith(prefix + "/") for prefix in nested
            )
        ]
    head = facts.get("branch.oid", "")
    branch = facts.get("branch.head", "")
    return _Status(
        staged=staged,
        unstaged=unstaged,
        untracked=untracked,
        unmerged=unmerged,
        truncated=raw.count(b"\0") > _MAX_STATUS_ENTRIES,
        head="" if head == "(initial)" else head,
        branch="" if branch == "(detached)" else branch,
        # Git prints ``branch.ab`` only when the upstream ref still exists.
        upstream=facts.get("branch.upstream", "") if "branch.ab" in facts else "",
    )


def _git_dir(path: Path) -> Path:
    """The worktree's own git directory, from its ``.git`` entry (no process)."""
    entry = path / ".git"
    try:
        if entry.is_file():
            with entry.open("rb") as handle:
                first = handle.read(_GITDIR_POINTER_MAX_BYTES).decode("utf-8", "replace")
            target = first.splitlines()[0].removeprefix("gitdir:").strip()
            return Path(target) if os.path.isabs(target) else path / target
    except (OSError, IndexError):
        pass
    return entry


def _unsaved_counts(path: Path) -> tuple[int, int]:
    """``(uncommitted files, commits on no remote)``; raises :class:`WorksetUnknown`."""
    status = _status(path)
    unpushed = "0"
    if status.head:
        unpushed = str(
            _git(path, "rev-list", "--count", "HEAD", "--not", "--remotes", required="unpushed")
        )
    return (
        len(status.staged) + len(status.unstaged) + len(status.untracked),
        int(unpushed) if unpushed.isdigit() else 0,
    )


def _already_landed(facts: WorktreeFacts) -> bool:
    """Whether a CLEAN, fully pushed worktree's change is already in the default branch.

    True needs proof; every doubt answers False, which only costs the destination one
    checkout. Two proofs, because forges merge two ways:

    - the tip is an ancestor of ``origin/HEAD`` AND its reflog shows a commit made here.
      Ancestry alone is also true of a worktree created a minute ago, which the session
      is about to use and must find on the other side;
    - squash: some commit since the fork point has the same patch-id as the whole branch.
      Binary changes have no comparable text patch, so a branch with one is not judged.
    """
    path = facts.abs_path
    trunk = next(
        (
            r
            for r in ("origin/HEAD", "origin/main", "origin/master")
            if _git(path, "rev-parse", "--verify", "-q", r)
        ),
        "",
    )
    fork = _git(path, "merge-base", "HEAD", trunk) if trunk and facts.head else ""
    if not fork:
        return False
    if fork == facts.head:
        reflog = _git(path, "log", "-g", "--format=%gs", "HEAD") or ""
        return any(
            line.startswith(("commit", "cherry-pick", "rebase (pick)"))
            for line in reflog.splitlines()
        )
    stat = _git(path, "diff", "--numstat", "--no-renames", "-z", fork, "HEAD") or ""
    rows = [row.split("\t", 2) for row in stat.split("\0") if row]
    if not rows or len(rows) > _MAX_LANDED_PATHS or any(r[0] == "-" or len(r) != 3 for r in rows):
        return False
    plain = ("--no-ext-diff", "--no-textconv", "--no-renames", "--no-color")
    mine = _patch_ids(path, "diff", *plain, fork, "HEAD")
    files = [f":(top,literal){r[2]}" for r in rows]
    theirs = _patch_ids(
        path,
        "log",
        "-p",
        "--first-parent",
        "--format=commit %H",
        *plain,
        f"{fork}..{trunk}",
        "--",
        *files,
    )
    return bool(mine) and mine <= theirs


def _patch_ids(path: str, *command: str) -> set[str]:
    """The patch-ids of a git diff/log's output; empty on any failure."""
    patch = _git(path, *command, binary=True, limit=_HISTORY_DIFF_MAX_BYTES)
    if not isinstance(patch, bytes) or not patch or len(patch) >= _HISTORY_DIFF_MAX_BYTES:
        return set()
    try:
        done = subprocess.run(
            ["git", "-C", path, "patch-id", "--stable"],
            input=patch,
            capture_output=True,
            env=_git_env(),
            timeout=_GIT_TIMEOUT_S,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return set()
    return {line.split()[0] for line in done.stdout.decode("ascii", "replace").splitlines() if line}


def worktree_facts(
    candidate: Candidate | Path,
    *,
    home: Path,
    primary: Path | None = None,
    sources: tuple[str, ...] = (),
    scan_files: bool = True,
) -> WorktreeFacts:
    """Read one worktree's git facts (§3.3), its exclusions and what stays behind.

    Sets ``state: left_behind`` with a machine reason for the shapes the transfer
    cannot carry faithfully (outside home, unmerged/in-progress, submodules, LFS,
    secret-shaped or unscannable outgoing history). Descriptive facts (upstream, base,
    remote) degrade to empty; the load-bearing ones (``status``, the unpushed count)
    raise :class:`WorksetUnknown` rather than read as clean.

    ``scan_files`` False skips reading every changed file for secrets, for a folder that
    sends nothing as things stand.
    """
    if isinstance(candidate, Candidate):
        path, primary, sources, is_primary = (
            candidate.path,
            candidate.primary,
            candidate.sources,
            candidate.is_primary,
        )
    else:
        path = Path(candidate)
        primary = Path(primary) if primary is not None else path
        is_primary = path == primary
    status = _status(path)
    head, branch, upstream = status.head, status.branch, status.upstream
    remote = upstream.split("/", 1)[0] if upstream else "origin"
    remote_url = _strip_userinfo(_git(path, "remote", "get-url", remote) or "")
    base_ref = upstream or "origin/HEAD"
    base = _git(path, "merge-base", "HEAD", base_ref) or ""
    # An unborn branch has no HEAD and nothing unpushed; otherwise the count is
    # load-bearing (it decides whether history is scanned) and must not read as 0.
    unpushed_raw = (
        _git(path, "rev-list", "--count", "HEAD", "--not", "--remotes", required="unpushed")
        if head
        else "0"
    )
    unpushed = int(unpushed_raw) if isinstance(unpushed_raw, str) and unpushed_raw.isdigit() else 0
    bundle_raw = (
        _git(path, "rev-list", "--objects", "--disk-usage", "HEAD", "--not", "--remotes")
        if unpushed
        else "0"
    )
    bundle_bytes = int(bundle_raw) if isinstance(bundle_raw, str) and bundle_raw.isdigit() else 0
    dirty_paths = status.paths
    dirty_bytes = 0
    # HEAD, what git calls changed, and each changed file's size and time.
    stamps = [head, *status.staged, "", *status.unstaged, "", *status.untracked, ""]
    for relative in dirty_paths:
        try:
            seen = (path / relative).lstat()
            dirty_bytes += seen.st_size
            stamps.append(f"{relative}\0{seen.st_size}\0{seen.st_mtime_ns}")
        except OSError:
            stamps.append(relative)  # a deletion: nothing to carry but the fact
    excluded = (
        classify_exclusions(path, dirty_paths, home=home, staged=status.staged)
        if scan_files
        else []
    )
    reason = ""
    home_text = os.path.normpath(str(home))
    if not os.path.normpath(str(path)).startswith(home_text + os.sep):
        reason = "outside_home"  # §7: home-relative is the only path both devices share
    elif status.truncated:
        # The parse stopped at the bound, so the counts and the secret scan cover only
        # part of the tree. Never present a partial set as the whole: no move can carry
        # tens of thousands of dirty paths under the cap anyway.
        reason = "over_cap"
    elif status.unmerged:
        reason = "unmerged"
    elif _in_progress_operation(_git_dir(path)):
        reason = "in_progress_operation"
    elif (path / ".gitmodules").is_file():
        reason = "submodule"
    elif _uses_lfs(path):
        reason = "lfs"
    if not reason and unpushed:
        history, scanned = _history_exclusions(path, home=home)
        excluded = [*excluded, *history]
        if not scanned or (history and all(h.why == "history_unscannable" for h in history)):
            reason = "history_unscannable"
        elif history:
            reason = "history_secret"
    return WorktreeFacts(
        path=home_relative(path, home),
        repo=home_relative(primary, home),
        abs_path=str(path),
        abs_repo=str(primary),
        head=head,
        branch=branch,
        upstream=upstream,
        remote_url=remote_url,
        base=base,
        unpushed_commits=unpushed,
        staged=len(status.staged),
        unstaged=len(status.unstaged),
        untracked=len(status.untracked),
        dirty_bytes=dirty_bytes,
        bundle_bytes=bundle_bytes,
        is_primary=is_primary,
        sources=tuple(sources),
        state="left_behind" if reason else "planned",
        reason=reason,
        fingerprint=hashlib.sha256("\n".join(stamps).encode("utf-8", "replace")).hexdigest()[:32],
        excluded=tuple(excluded),
        left_behind=tuple(dependency_left_behind(path, primary, home=home)),
        markers=_toolchain_markers(path),
    )


def _toolchain_markers(path: Path) -> tuple[str, ...]:
    """Which ``workset_probe.TOOLCHAIN_MARKERS`` files sit at the worktree root."""
    from local_operator.network.workset_probe import TOOLCHAIN_MARKERS

    return tuple(name for name in TOOLCHAIN_MARKERS if (path / name).is_file())


def _uses_lfs(path: Path) -> bool:
    try:
        return "filter=lfs" in (path / ".gitattributes").read_text(
            encoding="utf-8", errors="replace"
        )
    except OSError:
        return False


# ---------------------------------------------------------------------------
# Contention and the manifest
# ---------------------------------------------------------------------------


def _live_cwds(root: Path, exclude: set[str]) -> list[tuple[str, str]]:
    """(session_id, cwd) of every LIVE runtime outside the moving tree (§3.2)."""
    try:
        from local_operator.session.runtime import registry

        scanned = registry.scan(Path(root), reap=False)
    except Exception:  # noqa: BLE001 — no registry reads as "no other writer known"
        logger.debug("workset: runtime registry unreadable", exc_info=True)
        return []
    out = []
    for record, state in scanned:
        sid = str(getattr(record, "session_id", "") or "")
        cwd = str(getattr(record, "cwd", "") or "")
        if state == "live" and sid and cwd and sid not in exclude:
            out.append((sid, cwd))
    return out


def _contenders(path: Path, live: Iterable[tuple[str, str]]) -> tuple[str, ...]:
    """Live sessions outside the moving tree whose cwd is inside ``path``."""
    real = os.path.realpath(path)
    prefix = real.rstrip(os.sep) + os.sep
    return tuple(
        sorted(
            sid
            for sid, cwd in live
            if os.path.realpath(cwd) == real or os.path.realpath(cwd).startswith(prefix)
        )
    )


def _in_parallel(work: Callable[[Any], Any], items: Sequence[Any]) -> list[Any]:
    """``work`` over ``items`` in order, a few at a time. The first exception propagates."""
    if len(items) < 2:
        return [work(item) for item in items]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(_GIT_WORKERS, thread_name_prefix="workset-git") as pool:
        return list(pool.map(work, items))


def decision_key(path: str, home: Path) -> str:
    """A path the person typed, in the spelling the preview printed (``~/...``)."""
    text = os.path.expanduser(path) if path.startswith("~") else path
    if path == "~" or path.startswith("~/"):
        text = str(home) + path[1:]
    return home_relative(text, home)


def _named_in_a_command(candidate: Candidate) -> bool:
    return any(_source_kind(source) == "named" for source in candidate.sources)


def _mentioned_work(candidates: list[Candidate], home: Path) -> tuple[MentionedWork, ...]:
    """Which MENTIONED folders hold unsaved work. Never raises, and never runs long over
    folders that are only text (:data:`_MENTION_CHECK_S`). A folder one of the session's
    commands names is always checked: the move's answer depends on it, and a time limit
    would give two answers for one state."""
    deadline = time.monotonic() + _MENTION_CHECK_S

    def look(candidate: Candidate) -> MentionedWork | None:
        shown = home_relative(candidate.path, home)
        named = _named_in_a_command(candidate)
        if not named and time.monotonic() > deadline:
            return MentionedWork(shown, checked=False)
        try:
            dirty, unpushed = _unsaved_counts(candidate.path)
        except WorksetUnknown:
            return MentionedWork(shown, checked=False, named=named)
        return MentionedWork(shown, dirty, unpushed, named=named) if dirty or unpushed else None

    return tuple(item for item in _in_parallel(look, candidates) if item is not None)


def _leftovers(facts: Iterable[WorktreeFacts], home: Path) -> tuple[RepoLeftover, ...]:
    """:class:`RepoLeftover` for each repository in the set. A warning about work the move
    never touches, so a repository git cannot answer for is skipped, not fatal."""

    def look(repo: str) -> RepoLeftover | None:
        path = Path(repo)
        refs = _git(
            path,
            "for-each-ref",
            "--format=%(refname)%00%(objectname)%00%(worktreepath)",
            "refs/heads",
            "refs/stash",
        )
        rows = [line.split("\0") for line in (refs or "").splitlines() if isinstance(refs, str)]
        idle = [r for r in rows if len(r) == 3 and r[0].startswith("refs/heads/") and not r[2]]
        stashes = 0
        if any(r[0] == "refs/stash" for r in rows):
            listed = _git(path, "stash", "list", "--format=%H")
            stashes = max(1, len((listed or "").split())) if isinstance(listed, str) else 1
        ahead = _git(path, "rev-list", "--branches", "--not", "--remotes") if idle else ""
        unpushed = set((ahead or "").split()) if isinstance(ahead, str) else set()
        names = tuple(r[0].removeprefix("refs/heads/") for r in idle if r[1] in unpushed)
        if not stashes and not names:
            return None
        return RepoLeftover(home_relative(path, home), stashes, names)

    repos = sorted({fact.abs_repo for fact in facts if fact.abs_repo})
    return tuple(item for item in _in_parallel(look, repos) if item is not None)


def compute_manifest(
    root: Path,
    session_id: str,
    *,
    to_device: str,
    to_name: str = "",
    home: Path | None = None,
    cap: int = DEFAULT_CAP_BYTES,
    cwd_hint: str | None = None,
    cwd_rejected: tuple[str, ...] = (),
    from_device: str = "",
    from_name: str = "",
    decisions: Mapping[str, str] | None = None,
    preview: bool = False,
) -> Manifest:
    """The owner's read-only manifest for moving ``session_id`` to ``to_device``.

    ``to_device`` must be the AUTHENTICATED mesh device id of the destination (the
    prepare's link peer, or the id the owner resolved for an offload) — it is a digest
    input. Called at preflight (runtime still serving) and again at prepare after the
    retire (P3), so it must be cheap and deterministic for an unchanged tree.

    ``decisions`` maps a folder (as printed) to one of :data:`DECISIONS`. ``take``
    only settles an ``unclear`` row, so a caller cannot use it to pull in a repository the
    session merely read about; ``leave`` also keeps a planned folder here. ``preview``
    adds the owner-local unsaved-work check of mentioned folders.
    """
    home_path = Path(home) if home is not None else Path.home()
    tree = tree_ids(Path(root), session_id)
    rejected = list(cwd_rejected)
    found = collect_seeds(Path(root), tree, cwd_hint=cwd_hint, home=home_path, rejected=rejected)
    seeds = found.seeds
    # Whether the ROOT session's cwd was known: its seed is the only one tagged
    # plain "cwd" (a child's is ``subagent:<id>``). A cwd that resolved but is not in
    # a repository is still KNOWN — the session worked there, so its mentions really
    # are only mentions; only the absence of any record makes them ambiguous.
    #
    # KNOWN MEANS A USABLE LOCAL DIRECTORY, VERIFIED (security review #4403, S4). A
    # recorded string alone used to count: a stale record (the folder removed, a
    # path from another device) produced no worktree of its own, yet set
    # ``cwd_known`` and so hid the gap — a real mentioned worktree stayed passive and
    # the move went ahead without asking. Now the seed must resolve (``realpath``) to
    # an existing directory under this home; anything else keeps the gap.
    cwd_known = any(
        seed.source == "cwd" and _usable_local_dir(seed.path, home_path) for seed in seeds
    )
    everything = discover_worktrees(seeds)
    passive = [c for c in everything if mention_only(c.sources)]
    candidates = [c for c in everything if not mention_only(c.sources)]
    live = _live_cwds(Path(root), set(tree))
    choices = {decision_key(k, home_path): v for k, v in (decisions or {}).items()}

    def judge(candidate: Candidate) -> WorktreeFacts:
        unclear = ownership_unclear(candidate.sources)
        choice = choices.get(home_relative(candidate.path, home_path), "")
        # A folder nobody has said to take sends nothing, and a session run from home often
        # passed through a main checkout with thousands of stray files: reading them all
        # was most of a slow preview (live: over 2 minutes for one). The answer "take"
        # makes a new list, and that one names what is withheld before anything moves.
        scan = choice != "leave" and (choice == "take" or not unclear)
        fact = worktree_facts(candidate, home=home_path, scan_files=scan)
        if unclear and not fact.unsaved:
            return fact  # sorted into ``mentioned`` below: nothing would be lost
        contenders = _contenders(candidate.path, live)
        if contenders and fact.state == "planned":
            # Another live session's cwd is in this tree: handing it to a second device
            # would give a tree another writer is using to two machines.
            return replace(fact, state="left_behind", reason="contended", contended_by=contenders)
        if fact.state != "planned":
            return fact
        if choice == "leave":
            # Any planned folder, not only an unclear one: this only ever sends less, and
            # it is the way on when the destination turns out not to take one of them.
            return replace(
                fact, state="left_behind", reason="left_by_choice", decided=fact.fingerprint
            )
        if unclear:
            if choice == "take":
                return replace(fact, decided=fact.fingerprint)
            return replace(fact, state="unclear")
        if "cwd" not in candidate.sources and not fact.unsaved and _already_landed(fact):
            # A manager session owns dozens of these. The work is on the remote's default
            # branch, so a checkout there would only cost the destination time and disk.
            # Never the session's own cwd: it needs somewhere to run.
            return replace(fact, state="left_behind", reason="already_merged")
        return fact

    judged = _in_parallel(judge, candidates)
    clean = [
        (candidate, fact)
        for candidate, fact in zip(candidates, judged, strict=True)
        if ownership_unclear(candidate.sources) and not fact.unsaved
    ]
    harmless = [candidate for candidate, _fact in clean]
    gone = {id(fact) for _candidate, fact in clean}
    judged = [fact for fact in judged if id(fact) not in gone]
    # Rejected cwd metadata cannot enter discovery or transfer: no absolute path,
    # repository, git facts or recorded bytes survive. The existing left-behind
    # disposition supplies truthful translated disclosure AND binds the consent
    # digest, including a recorded cwd with no transcript mentions at all.
    facts: list[WorktreeFacts] = [
        WorktreeFacts(
            path="…",
            repo="",
            abs_path="",
            abs_repo="",
            sources=("cwd:rejected",),
            state="left_behind",
            reason=reason,
        )
        for reason in sorted(set(rejected))
        if reason in {"outside_home", "unsafe_path"}
    ]
    facts.extend(_within_row_limit(judged))
    # Mention-only worktrees are LISTED, never planned (``mention_only``): they are not
    # counted, not digest inputs, and never reach the destination's probe. What unsaved
    # work they hold is read for this device's own preview, except where a command of the
    # session names the folder: that is always read, and the move waits (``named_work``).
    work: tuple[MentionedWork, ...] = ()
    look_at = (
        passive
        if preview or not found.ledger_readable
        else [c for c in passive if _named_in_a_command(c)]
    )
    if look_at:
        work = _mentioned_work(look_at, home_path)
    if not found.ledger_readable:
        # AN UNREADABLE LEDGER IS NOT "NOTHING OWNED". Any of these folders may be one
        # the session created, so unsaved work in them needs a confirmation. They still
        # cannot be taken: the only thing naming them is text.
        by_path = {home_relative(c.path, home_path): c for c in passive}
        facts.extend(
            WorktreeFacts(
                path=item.path,
                repo=home_relative(by_path[item.path].primary, home_path),
                abs_path=str(by_path[item.path].path),
                abs_repo=str(by_path[item.path].primary),
                unpushed_commits=item.unpushed_commits,
                unstaged=item.dirty_files,
                sources=by_path[item.path].sources,
                state="left_behind",
                reason="ownership_unknown",
            )
            for item in work
        )
        passive = [
            c for c in passive if home_relative(c.path, home_path) not in {w.path for w in work}
        ]
        work = ()
    # The cut keeps folders with unsaved work, but the ORDER is by path: this list goes to
    # the other device, and listing those first told it which ones hold unsaved work.
    urgent = [item.path for item in work]
    rest = sorted(home_relative(c.path, home_path) for c in (*passive, *harmless))
    mentioned = tuple(sorted(tuple(dict.fromkeys((*urgent, *rest)))[:_MAX_MENTIONED]))
    return Manifest(
        to_device=to_device,
        to_name=to_name,
        worktrees=tuple(facts),
        cap_bytes=int(cap),
        from_device=from_device,
        from_name=from_name,
        mentioned=mentioned,
        mentioned_work=work,
        # The clean folders too: ``git stash`` and a commit on a branch it then left are what
        # MAKE a folder read as clean.
        leftovers=_leftovers([*facts, *(fact for _c, fact in clean)], home_path),
        cwd_known=cwd_known,
        cwd_unknown_reason="" if cwd_known else ("rejected" if rejected else "not_recorded"),
    )


def _within_row_limit(facts: list[WorktreeFacts]) -> list[WorktreeFacts]:
    """``facts`` with planned rows past :data:`MAX_PLANNED_WORKTREES` left behind by name.

    The session's own cwd and unsaved work are kept first, so only a tree with nothing
    unsaved is dropped until there are more than the limit WITH unsaved work, and then
    the preview says which.
    """
    planned = [f for f in facts if f.state == "planned"]
    if len(planned) <= MAX_PLANNED_WORKTREES:
        return facts
    planned.sort(key=lambda f: ("cwd" not in f.sources, not f.unsaved, f.path))
    dropped = {f.path for f in planned[MAX_PLANNED_WORKTREES:]}
    return [
        replace(f, state="left_behind", reason="too_many_worktrees") if f.path in dropped else f
        for f in facts
    ]


def arrival_block(manifest: Manifest, reason: str = "not_transferred") -> dict[str, Any]:
    """The receipt's ``working_set`` block for a move that did NOT transfer the files.

    PR A's honest arrival (brief, 2026-11-18): the user confirmed the manifest, the
    session moved, and every planned worktree stayed on the source — so each planned
    row is reported ``left_behind``/``not_transferred`` and the block says
    ``transferred: false``. ``scope_digest`` is the CONFIRMED scope (computed before
    the rewrite), so a surface can match the receipt to the dialog it showed.

    ``reason`` (QA Q3, #4245): WHY the rows stayed, from the owner's gate — the user
    left them (``kept_as_confirmed``), the destination cannot receive files
    (``unsupported_by_peer``) or has not allowed this device to send them
    (``import_not_granted``). ``not_transferred`` ("this version does not transfer
    files yet") is only true of a PR A owner, and stays the default for that reading.
    """
    block = manifest.to_dict()
    block["state"] = "left_behind"
    block["transferred"] = False
    for row in block["worktrees"]:
        # An ``unclear`` row reaches here only through ``--without-working-set`` or a keep
        # copy, both of which leave every folder where it is.
        if row.get("state") in ("planned", "unclear"):
            row["state"] = "left_behind"
            row["reason"] = reason if reason in LEFT_BEHIND_REASONS else "not_transferred"
    return block


def facts_to_json(facts: WorktreeFacts) -> dict[str, Any]:
    """Every field including the owner-local ``abs_*`` ones (for the transfer half's
    journal, which stays on this device). Never put this on the wire."""
    return asdict(facts)


def manifest_summary(block: Mapping[str, Any]) -> dict[str, int]:
    """Counts a log line or audit row may carry (no paths)."""
    raw = block.get("totals")
    totals: dict[str, Any] = raw if isinstance(raw, dict) else {}
    return {
        "worktrees": len(block.get("worktrees") or []),
        "planned": int(totals.get("worktrees") or 0),
        "bytes": int(totals.get("bytes") or 0),
        "excluded": len(block.get("excluded") or []),
    }
