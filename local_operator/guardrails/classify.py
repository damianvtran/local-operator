"""Rank what a shell command would destroy: LOW (run), HIGH (judge), CRITICAL (refuse).

WHY. The 2026-11-04 incident was an empty-substitution delete of the state root:
a recursive delete whose path collapsed onto ``~/.local-operator`` because a
command substitution printed nothing. The operator's direction was explicit —
NOT a deterministic rule that blocks every delete, but a check that recognises
*dangerous* deletions and sends them for review. So the ranking is narrow:

* CRITICAL — the target is, or is an ancestor of, something whose loss is
  unrecoverable for this harness: the state root (``paths.config_dir()``),
  ``config.yml``, anything in ``secrets/``, the install layout
  (``update.stable_root()`` / generations), ``$HOME``, ``/``. Refused with no
  model call and no auto/yolo bypass; the incident shape lands here.
* HIGH — plausibly intended but expensive to get wrong: another session's
  directory or anything in the state root outside this session's own
  directory, a direct child of ``$HOME``, a git repository root, ``git clean``
  of untracked/ignored work, and every target the resolver could not pin down
  (opaque substitution, empty expansion, unknown cwd). Sent to the forked judge.
* LOW — everything else, including the session's own scratchpad, deep paths,
  ``/tmp`` and build directories. Returns with ZERO model calls: ordinary
  ``rm`` must keep working at no cost.

Pure function of (command, cwd, env, scratchpad); filesystem probes are
best-effort ``stat`` calls whose failure never lowers a rank.
"""

from __future__ import annotations

import contextvars
import dataclasses
import enum
import functools
import re
import sqlite3
import stat
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from local_operator.guardrails import (
    expansion_tripwire,
    git_launcher,
    git_secrets,
    hostpath,
)
from local_operator.guardrails.hostpath import os
from local_operator.guardrails.repository_reach import git_reach
from local_operator.guardrails.resolve import (
    OPAQUE_MARK,
    Creation,
    MoveRelation,
    Target,
    kernel_path,
    lex,
    physical_path,
    resolve_command,
    scan,
)

if TYPE_CHECKING:
    # Runtime import is deferred: ``provenance`` imports this module.
    from local_operator.guardrails.provenance import (
        FinishedForeign,
        ForeignCreations,
        WorktreeActivity,
    )

_STATE_DIRNAME = ".local-operator"
_CONFIG_FILE = "config.yml"
_SECRETS_DIRNAME = "secrets"
_SESSIONS_DIRNAME = "sessions"
_DESTROYING_OPS = frozenset({"delete", "move", "clean"})
#: The ranking reason of a permission change that unlocks a tree for removal
#: (``resolve._unprotected_operands``). It reaches the judge verbatim as the
#: target's "ranked because" fact, so the judge is told it is a forced removal.
FORCED_REMOVAL_REASON = (
    "permission escalation that unlocks write-protected files for removal "
    "(a forced removal of protected files the session did not create)"
)
# Spelled here rather than imported: ``provenance`` imports this module.
_LEDGER_DIRNAME = "guardrails"
#: ``team_bridge.responders.policy.policy_path`` relative to a state root. Spelled
#: here rather than imported so the guard's import graph stays free of team_bridge.
_RESPONDER_POLICY_PARTS = ("team_bridge", "responders.yaml")
_LEDGER_FILENAME = "created.sqlite"


class Risk(enum.IntEnum):
    LOW = 0
    HIGH = 1
    CRITICAL = 2


@dataclass
class RankedTarget:
    target: Target
    risk: Risk
    reason: str
    #: What a refusal or preview names instead of ``path``: for a glob whose
    #: matches were vouched for, the matches — not the directory the glob
    #: lives in, which read as though ``$HOME`` itself were owned (QA Q5).
    shown: str = ""
    cleanup_hold: bool = False
    #: Which preservation condition a ``cleanup_hold`` failed (``HOLD_*`` below);
    #: empty = the general hold. Only an exact verified ask can lift the
    #: ignored-only condition; other preservation holds remain unconditional.
    hold_conditions: tuple[str, ...] = ()
    #: A lifted ignored-only hold still needs the live-holder settlement check.
    cleanup_consent: bool = False
    #: Display only: exact registration and an open change on a single plain
    #: removal. The legacy route can emit the same reason without that proof.
    registered_open_worktree: str | None = None

    @property
    def path(self) -> str:
        return self.target.path or "<unresolved>"


#: Exact plain ``git worktree remove`` found ignored entries it cannot prove
#: regenerable (Git would delete them).
HOLD_IGNORED_UNVERIFIED = "ignored-unverified"
#: The strict status read behind that check failed, so nothing was proven.
HOLD_IGNORED_UNREADABLE = "ignored-unreadable"
#: Tracked or untracked changes sit beside the ignored payload.
HOLD_CHANGES = "changes"
#: Plain Git refuses a checkout with tracked deletions, regardless of consent.
HOLD_TRACKED_DELETIONS = "tracked-deletions"
#: A confirmed live process held its cwd inside an otherwise-eligible worktree
#: (not ``busy=unknown``, not an open PR, not a running owning session).
HOLD_BUSY = "busy"


@dataclass
class Verdict:
    risk: Risk
    targets: list[RankedTarget] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    #: Steering notes a LOW verdict carries to the agent (``GuardOutcome.warnings``):
    #: today the facts behind a finished-foreign-worktree LOW (item A).
    warnings: list[str] = field(default_factory=list)
    #: A pathless refusal, not a ranked path a judge or an ask could clear.
    vanished_delete_operands: bool = False

    @property
    def critical_targets(self) -> list[RankedTarget]:
        return [t for t in self.targets if t.risk is Risk.CRITICAL]

    @property
    def flagged_targets(self) -> list[RankedTarget]:
        return [t for t in self.targets if t.risk is not Risk.LOW]


def _norm(path: str) -> str:
    return os.path.normpath(os.path.abspath(os.path.expanduser(path)))


def _has_null(word: str | None) -> bool:
    """True when ``word`` carries an embedded NUL (e.g. ``OPAQUE_MARK``).

    POSIX path syscalls (``os.path.realpath``, ``os.lstat``, ``os.open``) raise
    ``ValueError`` rather than ``OSError`` on embedded NULs. Checking upfront
    keeps opaque-marked words from crashing classification with ``guard_error``.
    """
    return bool(word) and ("\x00" in word or OPAQUE_MARK in word)


def _safe_realpath(word: str | None) -> str | None:
    """``os.path.realpath(word)``, or ``None`` for empty/opaque/unresolvable words."""
    if not word or _has_null(word):
        return None
    try:
        return os.path.realpath(word)
    except (OSError, ValueError):
        return None


def _opaque_prefix(word: str) -> str | None:
    """Normalised literal directory above the first ``OPAQUE_MARK``/NUL in ``word``.

    Slices BEFORE ``os.path.normpath`` so trailing ``..`` after ``OPAQUE_MARK``
    (e.g. ``<state>/\\x00/../../tmp/safe``) can never lexically cancel the marker
    and climb out of a protected root (review S-4 / R-MAJOR).
    """
    if not _has_null(word):
        return None
    expanded = os.path.expanduser(word)
    cut = len(expanded)
    for mark in (OPAQUE_MARK, "\x00"):
        at = expanded.find(mark)
        if at != -1:
            cut = min(cut, at)
    prefix = expanded[:cut]
    if not prefix.startswith("/"):
        prefix = os.path.join(os.getcwd(), prefix)
    if "/" not in prefix:
        return None
    parent = prefix[: prefix.rfind("/") + 1] or "/"
    return os.path.normpath(parent)


def _add_word_spellings(spellings: set[str], word: str) -> None:
    """Add normalised and resolved spellings for ``word``.

    For a word carrying ``OPAQUE_MARK``/NUL, add ONLY the normalised/resolved
    literal directory prefix above the marker — never ``_norm(word)``, whose
    ``os.path.normpath`` could collapse ``\\x00/..`` into a NUL-free decoy path
    (review S-4).
    """
    if _has_null(word):
        prefix = _opaque_prefix(word)
        if prefix is not None:
            spellings.add(prefix)
            if (prefix_real := _safe_realpath(prefix)) is not None:
                spellings.add(prefix_real)
        return
    spellings.add(_norm(word))
    if (real := _safe_realpath(word)) is not None:
        spellings.add(real)


def _spellings(path: str) -> set[str]:
    """The normalised path and, when it exists, its resolved form (symlinks).

    R9: on a case-insensitive volume (the macOS default) ``~/.LOCAL-OPERATOR``
    IS the state root. ``realpath`` keeps the caller's case for components it
    did not have to resolve, so each existing component is re-cased from its
    directory listing — the on-disk spelling is what the protected roots use.
    """
    out: set[str] = set()
    _add_word_spellings(out, path)
    for spelled in list(out):
        if _has_null(spelled):
            continue
        cased = _on_disk_case(spelled)
        if cased is not None:
            out.add(cased)
    return out


try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows has no fcntl
    _fcntl = None  # type: ignore[assignment]


def _split_below_root(path: str) -> tuple[str, str] | None:
    """Split off one component, stopping at *any* host filesystem anchor.

    A missing drive or UNC share (even just ``//``) can be its own parent.
    Existence isn't a termination condition: repeated SMB probes can stall
    the session thread, and even a purely lexical walk would spin forever.
    """
    if hostpath.is_root(path):
        return None
    parent, tail = os.path.split(path)
    return (parent, tail) if parent != path else None


def _on_disk_case(path: str) -> str | None:
    """``path`` with its EXISTING prefix in on-disk case; ``None`` if unchanged.

    R2-4: walking the components with ``os.listdir`` cost 10-300 ms per call on
    a real state root (``sessions/`` holds thousands of entries). macOS can
    report a directory's canonical path from an open descriptor
    (``F_GETPATH``) in one syscall; Windows realpath uses the final path
    of a handle. Other platforms keep the listing walk.
    """
    if _has_null(path):
        return None
    prefix = path
    rest: list[str] = []
    while (parts := _split_below_root(prefix)) is not None:
        if os.path.lexists(prefix):
            break
        prefix, tail = parts
        rest.append(tail)
    else:
        return None  # no existing name below the anchor to re-case
    is_dir = os.path.isdir(prefix)
    canonical = _canonical_dir(prefix if is_dir else parts[0])
    if canonical is None:
        return None
    if not is_dir:
        leaf = os.path.basename(prefix)
        try:
            names = os.listdir(canonical)
        except (OSError, ValueError):
            return None
        if leaf not in names:
            leaf = next((n for n in names if n.casefold() == leaf.casefold()), leaf)
        canonical = os.path.join(canonical, leaf)
    out = os.path.join(canonical, *reversed(rest)) if rest else canonical
    return out if out not in (path, hostpath.internal(path)) else None


def _canonical_dir(directory: str) -> str | None:
    flag = getattr(_fcntl, "F_GETPATH", None) if _fcntl is not None else None
    if _fcntl is None or flag is None:
        if os.name == "nt":
            # Keep the drive/share anchor and avoid a directory listing per
            # component over SMB. The POSIX fallback starts at a literal '/'.
            return _safe_realpath(directory)
        return _canonical_dir_by_listing(directory)
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return None
    try:
        raw = _fcntl.fcntl(fd, flag, bytes(1024))
    except OSError:
        return None
    finally:
        os.close(fd)
    return raw.split(b"\0", 1)[0].decode("utf-8", "surrogateescape")


def _canonical_dir_by_listing(directory: str) -> str | None:
    current = "/"
    for part in [p for p in directory.split("/") if p]:
        candidate = os.path.join(current, part)
        if not os.path.exists(candidate):
            return None
        try:
            names = os.listdir(current)
        except OSError:
            return None
        if part not in names:
            part = next((n for n in names if n.casefold() == part.casefold()), part)
        current = os.path.join(current, part)
    return current


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


@functools.lru_cache(maxsize=8)
def _case_insensitive(probe: str) -> bool:
    """Is the volume holding ``probe`` case-insensitive? Probed once per path
    per process: does the case-swapped spelling of the nearest existing
    ancestor resolve? Unknown → the platform default (APFS/HFS+ on darwin
    are case-insensitive by default)."""
    path = probe
    while path not in ("", "/"):
        flipped = path.swapcase()
        if flipped != path and os.path.lexists(path):
            return os.path.lexists(flipped)
        parts = _split_below_root(path)
        if parts is None:
            break
        path = parts[0]
    return sys.platform == "darwin" or hostpath.active()


def _under_evidence(path: str, root: str) -> bool:
    """``_under`` for the evidence check: case-folded on a case-insensitive
    volume, where ``~/.LOCAL-OPERATOR/sessions`` IS the state root
    (review round 9, MINOR-1)."""
    if _under(path, root):
        return True
    return _case_insensitive(root) and _under(path.casefold(), root.casefold())


def _is_ancestor_or_self(path: str, of: str) -> bool:
    return _under(of, path)


def _eq_ci(path: str, target_path: str) -> bool:
    if path == target_path:
        return True
    return _case_insensitive(target_path) and path.casefold() == target_path.casefold()


def _under_ci(path: str, root: str) -> bool:
    if _under(path, root):
        return True
    return _case_insensitive(root) and _under(path.casefold(), root.casefold())


def _is_ancestor_or_self_ci(path: str, of: str) -> bool:
    if _is_ancestor_or_self(path, of):
        return True
    return _case_insensitive(of) and _is_ancestor_or_self(path.casefold(), of.casefold())


#: Top-level OS / system directories whose exact deletion is ALWAYS CRITICAL.
#: Matched by exact equality (NOT ``_under``), so legitimate temp/cache children
#: like ``/var/folders/.../T/...`` and ``/Library/Caches/...`` remain allowed.
_SYSTEM_CRITICAL_ROOTS = frozenset(
    {
        "/System",
        "/Users",
        "/Applications",
        "/Library",
        "/usr",
        "/etc",
        "/var",
        "/bin",
        "/sbin",
        "/private/etc",
        "/private/var",
    }
)
_SYSTEM_CRITICAL_ROOTS_FOLDED = frozenset(p.casefold() for p in _SYSTEM_CRITICAL_ROOTS)
#: Protected system directories whose subtrees must never be treated as a
#: safe LOW ``mv`` destination (excludes ``/Users``, ``/var``, ``/Library``
#: roots so user paths, macOS temp folders, and user caches stay unaffected).
_SYSTEM_MOVE_PROTECTED_ROOTS = (
    "/System",
    "/etc",
    "/private/etc",
    "/usr",
    "/bin",
    "/sbin",
    "/Library/LaunchDaemons",
    "/Library/LaunchAgents",
)
#: Credential directories under ``$HOME`` whose deletion (or ancestor/child
#: deletion) is ALWAYS CRITICAL.
_CREDENTIAL_DIRNAMES = (".ssh", ".aws", ".gnupg")
#: Home-relative cache directories that are deterministically regenerable and
#: safe to delete (exact path or any descendant, never ``~/Library`` itself).
_HOME_CACHE_RELPATHS = (
    ".cache",
    ".npm",
    ".pnpm-store",
    "go/pkg/mod",
    "Library/Caches",
    "Library/Developer/Xcode/DerivedData",
    ".cargo/registry/cache",
    ".cargo/registry/src",
    ".gradle/caches",
    ".m2/repository",
    ".local/share/pnpm/store",
    ".bun/install/cache",
    "Library/Application Support/pnpm/store",
    "Library/Application Support/Local Operator/python-bytecode-cache",
)
#: Deep build/cache directory basenames that are deterministically regenerable
#: when outside the harness state root, not a top-level home child (unless also
#: in :data:`_HOME_CACHE_RELPATHS`), and not holding a ``.git`` entry.
_DEEP_BUILD_CACHE_BASENAMES = frozenset(
    {
        "target",
        "node_modules",
        ".venv",
        "venv",
        "dist",
        "dist-ssr",
        "build",
        ".next",
        ".turbo",
        ".parcel-cache",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "__pycache__",
        "python-bytecode-cache",
        "coverage",
        ".tox",
        ".eggs",
        ".cache",
        ".expo",
        ".pnpm-store",
        "DerivedData",
        ".gradle",
    }
)
#: Policy and analytics state entries under ``<state>`` whose deletion is
#: ALWAYS CRITICAL (``rules`` covers the directory and everything under it;
#: the others are exact files).
_PROTECTED_STATE_DIRNAMES = ("rules",)
_PROTECTED_STATE_FILENAMES = (
    "hooks.json",
    "analytics.db",
    "analytics.db-wal",
    "analytics.db-shm",
)


@dataclass(frozen=True)
class _Protected:
    state_roots: set[str]
    config_files: set[str]
    secrets_dirs: set[str]
    install_roots: set[str]
    homes: set[str]
    own_session: set[str]
    own_scratchpad: set[str]
    #: The provenance ledger(s) (``provenance.ledger_path``): CRITICAL to
    #: overwrite or delete, because a session that could rewrite it could
    #: claim any directory as its own creation.
    ledger_files: set[str] = field(default_factory=set)
    #: User credential directories (``~/.ssh``, ``~/.aws``, ``~/.gnupg``).
    credential_dirs: set[str] = field(default_factory=set)
    #: Protected harness state/policy paths (``rules``, ``hooks.json``, ``analytics.db*``).
    protected_state_paths: set[str] = field(default_factory=set)
    #: Protected harness state/policy directories (``<state>/rules``) whose
    #: children are also CRITICAL to delete.
    protected_state_dirs: set[str] = field(default_factory=set)


def _protected(env: Mapping[str, str], scratchpad: str | None, session_id: str) -> _Protected:
    from local_operator.paths import config_dir

    key = (
        env.get("HOME"),
        os.path.expanduser("~"),
        env.get("LOCAL_OPERATOR_CONFIG_DIR"),
        str(config_dir()),
        scratchpad,
        session_id,
    )
    cached = _PROTECTED_CACHE.get(key)
    if cached is None:
        if len(_PROTECTED_CACHE) > 64:
            _PROTECTED_CACHE.clear()
        cached = _PROTECTED_CACHE[key] = _build_protected(env, scratchpad, session_id)
    return cached


#: R2-4: the protected roots' spellings depend only on the inputs above, so
#: they are computed once per process per distinct key, not per bash call.
_PROTECTED_CACHE: dict[tuple[str | None, ...], _Protected] = {}


def _build_protected(env: Mapping[str, str], scratchpad: str | None, session_id: str) -> _Protected:
    # Imported lazily: ``update`` is a large module and this runs per bash call
    # only when a command actually destroys something.
    from local_operator.paths import config_dir
    from local_operator.update import generations_dir, stable_root

    homes: set[str] = set()
    for home in (env.get("HOME"), os.path.expanduser("~")):
        if home:
            homes |= _spellings(home)
    states: set[str] = set(_spellings(str(config_dir())))
    override = env.get("LOCAL_OPERATOR_CONFIG_DIR")
    if override:
        states |= _spellings(override)
    for home in list(homes):
        states |= _spellings(os.path.join(home, _STATE_DIRNAME))
    installs = _spellings(str(stable_root())) | _spellings(str(generations_dir()))
    own_session: set[str] = set()
    own_pad: set[str] = set()
    if scratchpad:
        own_pad = _spellings(scratchpad)
        own_session = {os.path.dirname(p) for p in own_pad}
    elif session_id:
        for state in states:
            own_session.add(os.path.join(state, _SESSIONS_DIRNAME, session_id))
    credential_dirs: set[str] = set()
    for home in list(homes):
        for cname in _CREDENTIAL_DIRNAMES:
            credential_dirs |= _spellings(os.path.join(home, cname))
    protected_state_dirs: set[str] = {
        os.path.join(s, d) for s in states for d in _PROTECTED_STATE_DIRNAMES
    }
    protected_state_paths: set[str] = protected_state_dirs | {
        os.path.join(s, f) for s in states for f in _PROTECTED_STATE_FILENAMES
    }
    return _Protected(
        state_roots=states,
        config_files={os.path.join(s, _CONFIG_FILE) for s in states},
        secrets_dirs={os.path.join(s, _SECRETS_DIRNAME) for s in states},
        install_roots=installs,
        homes=homes,
        own_session=own_session,
        own_scratchpad=own_pad,
        ledger_files={
            os.path.join(s, _LEDGER_DIRNAME, name + sidecar)
            for s in states
            for name in (_LEDGER_FILENAME, "removed.sqlite")
            for sidecar in _EVIDENCE_SUFFIXES
        },
        credential_dirs=credential_dirs,
        protected_state_paths=protected_state_paths,
        protected_state_dirs=protected_state_dirs,
    )


def _pattern_reaches(pattern: str, protected: str, *, fold: bool = False) -> bool:
    """Could a glob pattern match ``protected`` or one of its ancestors?

    Component-wise so ``*`` never crosses ``/`` (``fnmatch`` alone would let it).
    """
    if fold:
        pattern, protected = pattern.casefold(), protected.casefold()
    pat = [c for c in pattern.split("/") if c]
    prot = [c for c in protected.split("/") if c]
    if len(pat) > len(prot):
        return False
    return all(hostpath.name_matches(p, q) for p, q in zip(prot, pat, strict=False))


#: The files the provenance checks READ as evidence (``guardrails/evidence.py``,
#: ``provenance.py``): a session's transcript, its lineage and its ask store,
#: matched per ``<state>/sessions/<id>/``. Any write to them — including an
#: append — could forge a creating call, a child, or an operator's answer
#: (review R1-MAJOR-1), so every op on them is CRITICAL. ``temporary.json`` is
#: the temporary-chat mark the cleanup pass DELETES on: a shell that could plant
#: one in another session could get that conversation deleted.
_EVIDENCE_FILES = (
    "transcript.jsonl",
    "origin.json",
    "asks.jsonl",
    "subagent-roster*.json",
    "temporary.json",
    ".guard-private",
    ".guard-sealed",
    ".guard-work-scope.json",
)
#: Matched case-insensitively (APFS/HFS+ are case-insensitive, so
#: ``ORIGIN.JSON`` is the same file) and with sqlite's side files (review
#: round 7, MINOR-2).
_EVIDENCE_SUFFIXES = ("", "-wal", "-shm", "-journal")


def _is_evidence_name(name: str) -> bool:
    folded = name.casefold()
    return any(
        hostpath.name_matches(folded, f + suffix)
        for f in _EVIDENCE_FILES
        for suffix in _EVIDENCE_SUFFIXES
    )


_EVIDENCE_SAMPLES = {"subagent-roster*.json": "subagent-roster.v1.json"}


def _evidence_reason(path: str, target: Target, prot: _Protected) -> str | None:
    for state in prot.state_roots:
        if _under(path, os.path.join(state, _LEDGER_DIRNAME)):
            return "the guardrail's own records"
        if _in_policy_region(path, state):
            # Team Integrations RFC §7.1 (S-34/S-40): the owner's alert-responder policy
            # is the ONLY thing that authorizes work from an inbound alert, so the agent
            # it authorizes must never be able to write, move or delete it — by the file
            # tools or by bash. Evidence class = CRITICAL for every op, no ask can lift it.
            return RESPONDER_POLICY_REASON
        sessions = os.path.join(state, _SESSIONS_DIRNAME)
        if not _under(path, sessions) or path == sessions:
            continue
        rel = path[len(sessions) + 1 :].split("/")
        if len(rel) == 2 and _is_evidence_name(rel[1]):
            return "a session's transcript, lineage or ask record"
        if len(rel) == 1 and target.op in ("overwrite", "append"):
            # Writing a directory INTO ``sessions/`` (``mv /tmp/x sessions/``)
            # plants a session the lineage walk would read.
            return "a session directory written in place"
    return None


#: A session's working directory (``paths.session_scratchpad``). Its files are
#: the agent's own scratch — keys, logs, rigs — never anything the guard reads
#: as provenance, so ANY session's scratchpad is outside the evidence class.
#: Another session's scratchpad still ranks HIGH ("another session's files",
#: ``_high_reason``), which the judge or a verified ask can lift; ranking it
#: CRITICAL made an operator-approved cleanup of a leftover key file
#: impossible (v0.101.22 false refusal).
_SCRATCHPAD_DIRNAME = "scratchpad"


def _in_session_scratchpad(path: str, sessions: str, *, pattern: bool = False) -> bool:
    """Is ``path`` (or every match of glob ``path``) inside SOME session's
    scratchpad, ``<sessions>/<id>/scratchpad[/...]``, judged lexically?

    Callers pass every spelling, the realpath included, so a link in a
    scratchpad resolving into evidence is still caught by its resolved
    spelling. Fail closed on a ``**`` session component (globstar spans
    levels) or a glob in place of the literal ``scratchpad`` component.

    ``..`` never reaches here: callers pass normalised spellings, which is
    exactly why a lexical check cannot see a ``..`` that the kernel resolves
    physically through a link. It is decided on the word as written instead
    (``Target.dotdot``, refused by ``_pad_exemptible``; review R1-MAJOR-1).
    """
    fold = _case_insensitive(sessions)
    p, root = (path.casefold(), sessions.casefold()) if fold else (path, sessions)
    root = root.rstrip("/")
    if not p.startswith(root + "/"):
        return False
    rel = [c for c in p[len(root) + 1 :].split("/") if c]
    if len(rel) < 2 or rel[1] != _SCRATCHPAD_DIRNAME:
        return False
    return not (pattern and "**" in rel[0])


#: ``_touch_reason``'s answer for a path in ANOTHER session's scratchpad that
#: reaches no evidence: not a forgery (so a write there is not CRITICAL), but
#: still someone else's files, so a mention handed to an unknown program
#: keeps the backstop's HIGH and a destroying op keeps ``_high_reason``'s.
OTHER_SCRATCHPAD = "another session's files"


def _tree_read(
    target: Target, prot: _Protected, session_id: str, *, only_assigned: bool = False
) -> str | None:
    """Case 7 (2026-11-09): a read of a TASK-TREE session's scratch file.

    The settings lane ran ``node scripts/i18n/ledger-assemble.mjs --receipt
    <auditor pad>/….json``; the auditor was its sibling under one manager,
    and the backstop refused it as another session's files. ``None`` = LOW:
    the file exists, its session is in the caller's subagent tree
    (``provenance.same_task_tree``), the interpreter runs a git-tracked script
    (``Target.script``) and no output flag names the file — or, with no
    script condition at all, when every owner is the caller's ancestor or
    descendant (``_all_in_lineage``; field report 2026-11-12). Otherwise the
    suffix shown with the HIGH: the lineage fact when there is one, so the
    judge sees it; ``""`` for a stranger's pad (unchanged). Evidence files
    never reach here (``_touch_reason`` returns another reason for them).
    """
    from local_operator.guardrails import provenance

    path = target.path
    if (
        not path
        or not session_id
        or target.pattern is not None
        or target.opaque
        or _has_null(path)
        or _has_null(target.raw_path)
    ):
        return ""
    # Review R2-M2 + S-5: every spelling (lexical + resolved ``path`` / ``raw_path``)
    # must resolve and belong to the task tree; fail closed (return ``""``) if
    # physical resolution fails rather than dropping back to lexical-only checks.
    real = _safe_realpath(path)
    if real is None:
        return ""
    spellings = {path, real}
    if target.raw_path:
        raw_real = _safe_realpath(target.raw_path)
        if raw_real is None:
            return ""
        spellings.add(raw_real)
    roots = set(prot.state_roots) | {
        r for s in prot.state_roots if (r := _safe_realpath(s)) is not None
    }
    relations: dict[str, str] = {}
    for spelling in spellings:
        owner = _pad_owner(spelling, roots)
        if owner is None:
            return ""
        if owner not in relations:
            relation = provenance.same_task_tree(
                session_id, owner, state_root=_owner_root(owner, roots)
            )
            if not relation:
                return ""
            relations[owner] = relation
    lineage = _all_in_lineage(set(relations), session_id, roots)
    if (
        lineage
        and not target.as_output
        and not target.executes
        and not target.unproven_code
        and _lineage_regular_file(path, target.raw_path)
    ):
        # Field report 2026-11-12 (UI #1888 native QA): QA child fbd3094083f4
        # read its launcher a7450d93932d's staged manifest with ``node -e
        # '…readFileSync("<parent pad>/…")…'``, and the launcher in turn ran
        # its descendants' frozen supervisor (``node <child pad>/x.mjs``) and
        # audit JSON — both refused as "another session's files". One subagent
        # LINEAGE is one owner's working state, so a read of an ancestor's or a
        # descendant's scratch that the resolver cannot pin (an interpreter
        # running opaque code) ranks as it would in the caller's own pad: LOW.
        # Kept narrow on purpose: only a ``touch`` (path handed to an unknown
        # program) reaches here — RECOGNISED deletes, overwrites and writes
        # into a lineage member's pad keep ``_high_reason``'s HIGH, because
        # that pad is a live session's state (what the caller itself created
        # there is already credited through the ledger). Opaque code handed a
        # lineage FILE may still write or delete that one file, exactly as in
        # the caller's own pad. Only an existing regular, non-symlink FILE
        # earns the credit (QA Q1 on PR #3906): handed a pad ROOT or a
        # directory, ``f["rm"+"Sync"](argv[1],{recursive:true})`` wiped a whole
        # lineage pad unreviewed; a link or a missing path is unpinnable. A
        # word named as an output, or handed to a sed that runs code
        # (``Target.executes``), or ``python -c`` CODE that #3918's read-only
        # proof refused (``Target.unproven_code``: visible code shown able to
        # write gets no blanket credit), stays HIGH. Every spelling, the realpath included, must
        # land in a lineage member's pad, so a link out to a sibling or a
        # stranger never borrows the credit. Siblings are NOT lineage (see
        # ``_all_in_lineage``): they keep case 7's tracked-script rule below.
        return None
    if (
        os.path.isfile(path)
        and not os.path.islink(path)
        and not target.as_output
        and provenance.tracked_script(target.script, state_roots=roots)
    ):
        return None
    # Incident 2026-11-13 (0.102.2): ``python3 -c`` printing lines of four logs
    # in the caller's child's pad. A tracked script must be handed a FILE (it
    # could write into a directory it is given); an inline program proven
    # unable to write anything (``Target.read_only_code``) may be handed the
    # pad directory too — it joins file names onto it and only reads.
    #
    # Deliberately READS only. A parent DELETING its descendant's scratchpad
    # keeps ``_high_reason``'s HIGH (destroying ops never come through here):
    # the harness, not the child, creates that directory, so no ledger row
    # vouches for it; the child may still be running and writing there; and
    # its pad holds the child's working evidence the parent's report cites.
    # What a subagent itself creates (``mkdir``, worktrees) is already LOW for
    # the parent through the creation ledger written under every ancestor.
    if (
        target.read_only_code
        and not target.as_output
        and os.path.lexists(path)
        and not os.path.islink(path)
    ):
        return None
    owner = _pad_owner(real, roots) or ""
    shown = f"session {owner} is this session's {relations.get(owner, '')} in one task tree"
    if lineage:
        shown += _lineage_facts(target, only_assigned=only_assigned)
    return f" ({shown})"


def _lineage_facts(target: Target, *, only_assigned: bool) -> str:
    """Why a lineage member's path still went to the judge, as provenance.

    WHY (PR #3906 round 1, field case C): the launcher's run passed
    ``LOCAL_OPERATOR_SCRATCHPAD=<child pad ROOT>``; a pad root handed to opaque
    code is the QA-M1 wipe shape, so it stays HIGH by design (no carve-out by
    variable name). The judge decides it, so it gets the facts the classifier
    PROVED rather than an inference: what the path is, how it reached the call,
    and that no recognised delete or write names it (``classify_targets``
    skips a touch whose path a write or delete already ranked).
    """
    path = _safe_realpath(target.path) or (target.path or "")
    if (
        os.path.basename(path) == _SCRATCHPAD_DIRNAME
        and os.path.basename(os.path.dirname(os.path.dirname(path))) == "sessions"
    ):
        what = "the path is that session's scratchpad root"
    elif target.as_output:
        what = "the path is named as an output"
    elif os.path.islink(target.path or "") or not os.path.exists(path):
        what = "the path is a link or does not exist"
    elif os.path.isdir(path):
        what = "the path is a directory in that session's scratchpad"
    else:
        what = "the path is handed to a program that may run code on it"
    facts = [what]
    if target.unproven_code and target.proof_gap:
        facts.append(f"its python -c code is not proven read-only: {target.proof_gap}")
    if target.assigned and only_assigned:
        facts.append(f"it reaches this call only as the inline env assignment {target.assigned}=…")
    facts.append("no recognised delete or write op names it")
    return "; " + "; ".join(facts)


def _lineage_regular_file(path: str, raw_path: str | None) -> bool:
    """Is ``path`` an existing regular file, by every spelling, never a link?

    Lexical and resolved spellings both (and the un-normalised ``raw_path``):
    a link anywhere in the word's own last component, or a directory or a
    missing path, gets no lineage read credit (QA Q1 on PR #3906).
    """
    if _has_null(path) or _has_null(raw_path):
        return False
    real = _safe_realpath(path)
    if real is None:
        return False
    spellings = [path, real]
    if raw_path:
        raw_real = _safe_realpath(raw_path)
        if raw_real is None:
            return False
        spellings += [raw_path, raw_real]
    return all(os.path.isfile(s) and not os.path.islink(s) for s in spellings)


def _all_in_lineage(owners: set[str], session_id: str, roots: set[str]) -> bool:
    """Is every ``owner`` an ancestor or a descendant of ``session_id``?

    By ``parent`` links only (``provenance.subagent_ancestors``), the full
    depth either way. An ``opener`` relation is a separate task and never
    qualifies. Siblings and cousins do not either, deliberately: they share a
    launcher, not a line of delegation — neither briefed the other, so neither
    can know what the other's opaque script does with its files, and the
    launcher, which CAN read both, is the party that hands one lane's output to
    another. Their reads keep case 7's narrower rule (a git-tracked script,
    no output flag) and otherwise the judge's HIGH.
    """
    from local_operator.guardrails import provenance

    if not owners:
        return False
    for owner in owners:
        root = _owner_root(owner, roots)
        if owner in provenance.subagent_ancestors(session_id, state_root=root):
            continue
        if session_id in provenance.subagent_ancestors(owner, state_root=root):
            continue
        return False
    return True


def _pad_owner(path: str, roots: set[str]) -> str | None:
    """The session id whose directory ``path`` lies under, in any state root."""
    for state in roots:
        sessions = os.path.join(state, _SESSIONS_DIRNAME) + os.sep
        if path.startswith(sessions):
            owner = path[len(sessions) :].split(os.sep, 1)[0]
            return owner or None
    return None


def _owner_root(owner: str, roots: set[str]) -> str:
    """The state root holding ``owner``'s session dir (lineage lives beside it)."""
    for state in sorted(roots):
        if os.path.isdir(os.path.join(state, _SESSIONS_DIRNAME, owner)):
            return state
    return sorted(roots)[0]


def _hardlinked_file(path: str | None) -> bool:
    """Is ``path`` a regular file with more than one name? ``realpath`` cannot
    see a hardlink, so ``<pad>/h`` linked to a ``transcript.jsonl`` looks like
    scratch; appending to it forges the transcript (review R1-MINOR-1)."""
    if not path or _has_null(path):
        return False
    try:
        st = os.lstat(path)
    except (OSError, ValueError):
        return False
    return stat.S_ISREG(st.st_mode) and st.st_nlink > 1


def _kernel_reason(target: Target, prot: _Protected) -> str | None:
    """``_touch_reason`` for a word written with ``..`` (``Target.dotdot``).

    The lexical normal form lies about such a word (``<pad>/sub/../<id>/
    asks.jsonl`` with ``sub`` -> a session dir reads as inside the pad; review
    R1-MAJOR-1), so it is judged ONLY where the kernel lands it: inside this
    session's own pad stays exempt (agents tidying their scratch with
    ``rig/../x`` must not hit an unliftable CRITICAL), inside another pad is
    ``OTHER_SCRATCHPAD`` (HIGH), and anything else under ``sessions/`` or
    ``guardrails/`` — or a landing that cannot be known — is CRITICAL.
    """
    kernel = kernel_path(target.raw_path)
    if kernel is None:
        # Opaque, globbed or unresolvable: no exemption, so the literal path
        # decides; under session state that is CRITICAL.
        lexical = target.path or ""
        # An unpinned ``..`` (a missing or re-linked component before it) gets
        # no own-pad exemption either: any part of the same command may make
        # that component a link to anywhere, and every attempt to carve out
        # the safe cases was bypassed by one more move/copy shape (reviews
        # R2-1, R3-1, R4-1 on PR #3811). Name the physical path instead.
        for state in prot.state_roots:
            if _under_evidence(lexical, os.path.join(state, _LEDGER_DIRNAME)):
                return "the guardrail's own records"
            if _under_evidence(lexical, os.path.join(state, _SESSIONS_DIRNAME)):
                return "session state (transcripts, lineage, ask stores)"
        return None
    linked = _hardlinked_file(kernel)
    other_pad = False
    for spelled in _spellings(kernel):
        for state in prot.state_roots:
            sessions = os.path.join(state, _SESSIONS_DIRNAME)
            if _under_evidence(spelled, os.path.join(state, _LEDGER_DIRNAME)):
                return "the guardrail's own records"
            if not _under_evidence(spelled, sessions):
                continue
            if not linked and _in_own_pad(spelled, prot):
                continue
            if not linked and _in_session_scratchpad(spelled, sessions):
                other_pad = True
                continue
            return "session state (transcripts, lineage, ask stores)"
    return OTHER_SCRATCHPAD if other_pad else None


def _own_pad_exemptible(target: Target) -> bool:
    """May this session's OWN scratchpad exempt ``target``'s LEXICAL path?
    Not when the word as written has ``..`` (``Target.dotdot``): its normal
    form may not be where it lands, so a plain literal word of that shape is
    judged by ``_kernel_reason`` instead, and an opaque/globbed one gets no
    exemption (review R1-MAJOR-1). Nor for a hardlinked regular file, whose
    other name may be evidence (R1-MINOR-1)."""
    if target.dotdot or _has_null(target.path) or _has_null(target.raw_path):
        return False
    return not _hardlinked_file(target.raw_path or target.path)


def _pad_exemptible(target: Target) -> bool:
    """Can ``target``'s literal path stand for where it lands, in ANY
    session's scratchpad? Not when an unknowable part may print ``..`` or a
    ``..`` follows one (``climbs``), when the word as written has a ``..`` at
    all, or for a hardlinked file (``_own_pad_exemptible``): then a path
    inside a scratchpad may really be the transcript beside it."""
    return (
        _own_pad_exemptible(target)
        and not target.climbs
        and (not target.opaque or target.opaque_contained)
    )


def _in_own_pad(path: str, prot: _Protected) -> bool:
    return any(_under_evidence(path, pad) for pad in prot.own_scratchpad)


#: The reason every route onto the responder policy carries. A module constant
#: so ``classify_targets`` can rank even an UNKNOWN program handed the policy
#: (``python3 -c "open(P, 'w')"``) CRITICAL, where other evidence is only HIGH.
RESPONDER_POLICY_REASON = "the owner's alert responder policy"


def _in_policy_region(path: str, state: str) -> bool:
    """Is ``path`` the responder policy, something under that name, or its
    ``team_bridge`` directory itself?

    Why the directory too (PR #4383 review M1/S-1): the loader reads
    ``<state>/team_bridge/responders.yaml`` by name, so whoever can replace,
    link, move or extract INTO the directory chooses the policy — ``ln -s
    ~/forged team_bridge``, ``mv ~/forged team_bridge``, ``cp -R x/.
    team_bridge/``, ``tar -C``/``unzip -d``/``git -C`` all name only the
    directory. Only the directory ITSELF is fenced, not everything under it:
    ``team_bridge/`` also holds the connector's locks and caches, which an
    agent may legitimately repair (those stay at their ordinary HIGH).
    Case-folded on a case-insensitive volume so ``RESPONDERS.yaml`` spelled
    before the file exists still lands on it; ``..`` is already normalised
    away by every caller (``_norm``/``realpath``).
    """
    directory = os.path.join(state, _RESPONDER_POLICY_PARTS[0])
    policy = os.path.join(directory, _RESPONDER_POLICY_PARTS[1])
    candidates = [(path, directory, policy)]
    if _case_insensitive(state):
        candidates.append((path.casefold(), directory.casefold(), policy.casefold()))
    return any(p == d or _under(p, pol) for p, d, pol in candidates)


def _policy_by_pattern(pattern: str, state: str) -> bool:
    """Could glob ``pattern`` name the policy or its directory (component-wise,
    so ``*`` never crosses ``/``)? Fails closed on case like the paths do."""
    directory = os.path.join(state, _RESPONDER_POLICY_PARTS[0])
    policy = os.path.join(directory, _RESPONDER_POLICY_PARTS[1])
    fold = _case_insensitive(state)
    pat = [c for c in (pattern.casefold() if fold else pattern).split("/") if c]
    for root in (directory, policy):
        parts = [c for c in (root.casefold() if fold else root).split("/") if c]
        if len(pat) == len(parts) and all(
            hostpath.name_matches(r, q) for r, q in zip(parts, pat, strict=True)
        ):
            return True
    return False


def _policy_reason(target: Target, prot: _Protected) -> str | None:
    """The responder-policy fence for one resolved word, on every spelling:
    lexical, realpath (a link already pointing there) and the kernel's landing
    for a ``..`` word, plus any glob that could match it."""
    spellings: set[str] = set()
    for word in (target.path, target.raw_path):
        if not word:
            continue
        _add_word_spellings(spellings, word)
    if target.raw_path:
        kernel = kernel_path(target.raw_path)
        if kernel:
            spellings.add(kernel)
    for state in prot.state_roots:
        if any(_in_policy_region(s, state) for s in spellings if not _has_null(s)):
            return RESPONDER_POLICY_REASON
        if target.pattern is not None and _policy_by_pattern(_norm(target.pattern), state):
            return RESPONDER_POLICY_REASON
    return None


#: The reason a bulk copy into a state root carries (``_bulk_reason``).
BULK_INTO_STATE_REASON = (
    "a bulk copy, sync, extract or checkout into the Local Operator state directory "
    "(it can land the owner's alert responder policy or the guardrail's records)"
)

#: The reason a bulk write with an UNKNOWABLE landing into an ancestor of a state
#: root carries (``_bulk_reason``, review S-16): HIGH, so the judge weighs it
#: against the operator's typed request instead of refusing it outright.
BULK_INTO_ANCESTOR_REASON = (
    "extracts or copies an unknown set of files into a directory that contains the "
    "Local Operator state directory (it could land the owner's alert responder policy "
    "or the guardrail's records)"
)


def _bulk_reason(target: Target, prot: _Protected) -> tuple[str, Risk] | None:
    """Does a tree-landing write (``Target.bulk``) reach into a state root?

    WHY (PR #4383 security round 2, S-12). ``rsync -a ~/forged/ ~/.local-operator/``,
    ``ditto``, ``cp -R x/``, ``cp --parents``, ``tar -x``/``unzip`` or a ``git
    checkout`` there each plant ``team_bridge/responders.yaml`` (or the
    ``guardrails/`` ledger) while naming only the state root, which is not itself
    evidence, so they all ranked LOW. An agent has no routine reason to bulk-write
    into the state root, so:

    * destination == a state root → CRITICAL, whatever lands;
    * destination == an ANCESTOR of a state root (``~``, ``/``) whose KNOWN
      landing names the next component toward the state root (``rsync -a
      ~/x/.local-operator ~``) → CRITICAL;
    * destination == an ancestor whose landing is UNKNOWABLE (an archive
      extract, a contents copy ``cp -R x/ ~``, a checkout, a pull, a stash pop)
      → HIGH with :data:`BULK_INTO_ANCESTOR_REASON` (review S-16). A session's
      cwd is home by default, so ``tar -xzf ~/Downloads/x.tgz`` or a dotfiles
      ``git --work-tree=$HOME pull`` is routine; CRITICAL there was refused with
      no lever but the global override. HIGH lets the judge read the operator's
      typed request ("extract this into my home" passes, an injected one does
      not). The residual — a judge-approved plant — is closed structurally by
      GATE R3-HASH (``team_bridge.responders.runner``), not by this rank;
    * a known landing that does not name that component (``cp -R ~/proj ~/``)
      stays as it was.

    Every spelling ``_policy_reason`` judges (lexical, realpath, the kernel's
    ``..`` landing) is judged here too, case-folded on a case-insensitive volume.
    """
    if not target.bulk:
        return None
    unknown: tuple[str, Risk] | None = None
    has_opaque = target.opaque or _has_null(target.path) or _has_null(target.raw_path)
    spellings: set[str] = set()
    for word in (target.path, target.raw_path):
        if not word:
            continue
        _add_word_spellings(spellings, word)
    if target.raw_path and (kernel := kernel_path(target.raw_path)):
        spellings.add(kernel)
    for state in prot.state_roots:
        fold = _case_insensitive(state)
        root = state.casefold() if fold else state
        names = None
        if target.bulk_names is not None and not has_opaque:
            names = {n.casefold() if fold else n for n in target.bulk_names}
        for spelling in spellings:
            if _has_null(spelling):
                continue
            dest = (spelling.casefold() if fold else spelling).rstrip("/") or "/"
            if dest == root:
                return BULK_INTO_STATE_REASON, Risk.CRITICAL
            if _under(root, dest):
                step = os.path.relpath(root, dest).split(os.sep, 1)[0]
                if names is None:
                    unknown = (BULK_INTO_ANCESTOR_REASON, Risk.HIGH)
                elif step in names:
                    return BULK_INTO_STATE_REASON, Risk.CRITICAL
    # A CRITICAL spelling (another state root, or a realpath landing on one)
    # outranks an unknown-landing HIGH, so the HIGH is returned only after
    # every spelling of every root has been judged.
    return unknown


def _touch_reason(target: Target, prot: _Protected, *, globstar: bool = False) -> str | None:
    """Does ``target`` land in the guard's evidence?

    Evidence = anything at or under ``<state>/sessions/`` outside every
    session's scratchpad (``_in_session_scratchpad``, decided on each
    spelling including the realpath), or under ``<state>/guardrails/``
    (review R2-MAJOR-1, QA Q6). The CALLER decides the rank by the touch's shape:
    write-shaped → CRITICAL, an unknown program handed the path → HIGH
    (R3-MAJOR-2; see ``resolve.Resolution.touched``). An
    unresolvable part keeps the literal directory above it, so
    ``sessions/$ID`` lands on ``sessions/`` and still counts.

    ``OTHER_SCRATCHPAD`` means "another session's scratchpad, no evidence
    reached": the caller ranks a write there by ``_rank`` (HIGH), not as a
    forgery, and a mention handed to an unknown program stays HIGH.
    """
    path = target.path
    if path is None:
        return None
    policy = _policy_reason(target, prot)
    if policy is not None:
        return policy
    lexical = {path, target.pattern or path}
    # Cheap prefilter: realpath/F_GETPATH only for words that could be there.
    # The raw (un-normalised) word's realpath resolves ``..`` physically, the
    # way the kernel will, so a ``sub/../`` through a link is judged where it
    # really lands (review R1-MAJOR-1).
    for spelled in (path, target.raw_path):
        if not spelled:
            continue
        _add_word_spellings(lexical, spelled)
    if target.pattern is None and not any(
        _SESSIONS_DIRNAME in p.casefold() or _LEDGER_DIRNAME in p.casefold() for p in lexical
    ):
        return None
    if (
        target.dotdot
        and not target.climbs
        and not target.opaque
        and not _has_null(path)
        and not _has_null(target.raw_path)
        and target.pattern is None
    ):
        return _kernel_reason(target, prot)
    exemptible = _pad_exemptible(target)
    own_ok = _own_pad_exemptible(target)
    own_prefix = bool(path) and any(_under_evidence(path, pad) for pad in prot.own_scratchpad)
    if (
        target.pattern is not None
        and exemptible
        and not own_prefix
        and any(
            _in_session_scratchpad(
                _norm(target.pattern), os.path.join(state, _SESSIONS_DIRNAME), pattern=True
            )
            for state in prot.state_roots
        )
    ):
        # ``sessions/*/scratchpad/*.env``: every lexical match is in some
        # pad, so only a match that resolves through a link can reach
        # evidence. Its literal prefix (``sessions/``) is not the target.
        linked = _glob_matches_evidence(target.pattern, prot, globstar=globstar)
        return linked if linked is not None else OTHER_SCRATCHPAD
    other_pad = False
    for spelled in {s for p in lexical for s in _spellings(p)}:
        for state in prot.state_roots:
            sessions = os.path.join(state, _SESSIONS_DIRNAME)
            if (
                exemptible
                and _in_session_scratchpad(spelled, sessions)
                and not (own_ok and _in_own_pad(spelled, prot))
            ):
                other_pad = True
            if _under_evidence(spelled, os.path.join(state, _LEDGER_DIRNAME)):
                return "the guardrail's own records"
            if (
                _under_evidence(spelled, sessions)
                and not (own_ok and _in_own_pad(spelled, prot))
                and not (exemptible and _in_session_scratchpad(spelled, sessions))
            ):
                return "session state (transcripts, lineage, ask stores)"
        if target.pattern is not None:
            prefix = target.path or ""
            # A glob cannot climb out of its literal directory (``*`` never
            # crosses ``/``), so one rooted in this session's scratchpad stays
            # there.
            if (
                prefix
                and own_ok
                and any(_under_evidence(prefix, pad) for pad in prot.own_scratchpad)
            ):
                return None
            for state in prot.state_roots:
                if _pattern_hits(
                    target.pattern,
                    os.path.join(state, _LEDGER_DIRNAME),
                    fold=_case_insensitive(state),
                ):
                    return "the guardrail's own records"
                if _pattern_hits(
                    target.pattern,
                    os.path.join(state, _SESSIONS_DIRNAME),
                    fold=_case_insensitive(state),
                ):
                    return "session state (transcripts, lineage, ask stores)"
            # Lexically elsewhere — but a match may be a SYMLINK into session
            # state (``ln -s ../../<child> $P/m`` then ``$P/m*/origin.json``),
            # so expand it now and judge each match by its realpath (review
            # round 7). Over the cap there is no way to know: protected.
            return _glob_matches_evidence(target.pattern, prot, globstar=globstar)
    return OTHER_SCRATCHPAD if other_pad else None


#: Bounds on the check-time glob expansion: matches, and directory entries
#: visited (a ``**`` over ``$HOME`` must not walk the disk inside a tool
#: call). Past either bound there is no way to know: protected.
_GLOB_CAP = 2000
_GLOB_WALK_CAP = 20_000


#: One classification's glob expansions, keyed by ``(pattern, globstar)``
#: (MINOR-4, PR #3802): the evidence check and the worktree-reach check walk
#: the SAME glob, and on a 20k-entry glob the second walk doubled the cost.
#: INVARIANT: set only for the duration of one synchronous
#: ``classify_targets`` call (``_glob_memo_scope``), so a cached expansion is
#: never older than that call — no staler than either walk alone would be.
_GLOB_MEMO: contextvars.ContextVar[dict[tuple[str, bool], Any] | None] = contextvars.ContextVar(
    "lop_glob_memo", default=None
)


def _glob_memo_scope(fn: Any) -> Any:
    @functools.wraps(fn)
    def scoped(*args: Any, **kwargs: Any) -> Any:
        token = _GLOB_MEMO.set({})
        try:
            return fn(*args, **kwargs)
        finally:
            _GLOB_MEMO.reset(token)

    return scoped


def _expand_glob(pattern: str, *, globstar: bool = False) -> list[tuple[str, bool]] | None:
    memo = _GLOB_MEMO.get()
    if memo is None:
        return _expand_glob_uncached(pattern, globstar=globstar)
    key = (pattern, globstar)
    if key not in memo:
        memo[key] = _expand_glob_uncached(pattern, globstar=globstar)
    return memo[key]


def _expand_glob_uncached(pattern: str, *, globstar: bool = False) -> list[tuple[str, bool]] | None:
    """Matches of ``pattern`` as BASH would expand it, or ``None`` past a bound.

    Bash semantics, because that is what the command will do (review round
    8, MAJOR-1: an any-depth ``**`` walked whole repositories, cost up to
    1.7 s per call and ranked ordinary ``**/*.py`` commands HIGH/CRITICAL):

    * ``**`` is ``*`` — one level — unless the command may make it
      recursive (``resolve._RECURSIVE_GLOB_RE``); then it is any depth, following directory links
      once per real directory.
    * Dot entries ALWAYS match (review round 9): bash hides them unless
      ``dotglob``/``GLOBIGNORE``/``nocaseglob``-style options say otherwise,
      and tracking every such option is a losing game. The safety walk is
      a superset of what bash expands. That is cheap for a one-level ``*``;
      under a recursive ``**`` every level includes ``.git``/``.venv``/
      ``node_modules/.pnpm``, so a deep walk over a large tree can hit the
      cap and rank HIGH (round 10, NIT-1) — the fail-closed side.

    Hand-rolled rather than ``glob.glob`` because that bounds only results,
    not the walk. Each match carries whether ANY component on its way was a
    symlink: only those need a ``realpath`` (which costs ~8 lstats each and
    dominated the check on an 800-match ``**/*.py``).
    """
    parts = [c for c in pattern.split("/") if c]
    found: list[tuple[str, bool]] = []
    visited = 0
    walked: set[str] = set()
    stack: list[tuple[str, int, bool]] = [("/", 0, False)]
    while stack:
        base, k, linked = stack.pop()
        if k == len(parts):
            found.append((base, linked))
            if len(found) > _GLOB_CAP:
                return None
            continue
        part = parts[k]
        if not any(ch in part for ch in "*?["):
            nxt = os.path.join(base, part)
            if os.path.lexists(nxt):
                stack.append((nxt, k + 1, linked or os.path.islink(nxt)))
            continue
        deep = part == "**" and globstar
        if deep:
            real = _safe_realpath(base)
            if real is None:
                return None
            if real in walked:
                continue
            walked.add(real)
        try:
            entries = list(os.scandir(base))
        except (OSError, ValueError):
            continue
        visited += len(entries)
        if visited > _GLOB_WALK_CAP:
            return None
        if deep:
            # ``**`` = zero or more directories: try the NEXT part against
            # these same entries (no second scan), and descend into each
            # directory still inside ``**``.
            nxt_part = parts[k + 1] if k + 1 < len(parts) else None
            if nxt_part is None:
                found.append((base, linked))
            for e in entries:
                via = linked or e.is_symlink()
                if nxt_part is not None and _component_matches(e.name, nxt_part):
                    stack.append((e.path, k + 2, via))
                try:
                    if e.is_dir():
                        stack.append((e.path, k, via))
                except OSError:
                    continue
            continue
        match_part = "*" if part == "**" else part
        for e in entries:
            if hostpath.name_matches(e.name, match_part):
                stack.append((e.path, k + 1, linked or e.is_symlink()))
    return found


def _component_matches(name: str, part: str) -> bool:
    if not any(ch in part for ch in "*?["):
        return name == part
    return hostpath.name_matches(name, part)


#: The reason for a glob past the expansion bounds. Unknowable, not a proven
#: write into evidence: ranked HIGH even where the target is write-shaped
#: (review round 8, MAJOR-1).
GLOB_TOO_WIDE = "a glob too wide to check against session state"


def _glob_matches_evidence(pattern: str, prot: _Protected, *, globstar: bool = False) -> str | None:
    matches = _expand_glob(pattern, globstar=globstar)
    if matches is None:
        return GLOB_TOO_WIDE
    for match, linked in matches:
        # No link on the way: the lexical path IS the real one, and the
        # caller already checked it lexically.
        if not linked:
            continue
        real = _safe_realpath(match)
        if real is None:
            return GLOB_TOO_WIDE
        for state in prot.state_roots:
            if _under_evidence(real, os.path.join(state, _LEDGER_DIRNAME)):
                return "the guardrail's own records (through a link)"
            sessions = os.path.join(state, _SESSIONS_DIRNAME)
            if (
                _under_evidence(real, sessions)
                and not any(_under_evidence(real, pad) for pad in prot.own_scratchpad)
                and not _in_session_scratchpad(real, sessions)
            ):
                return "session state (through a link)"
    return None


def _pattern_hits(pattern: str, root: str, *, fold: bool = False) -> bool:
    """Could ``pattern`` match ``root``, an ancestor of it, or anything under it?

    Component-wise over the shared length, so ``~/.local-operator/sess*/x/f``
    reaches ``sessions`` (``_pattern_reaches`` alone stops at patterns no
    longer than ``root``). Over-matches dotfiles on purpose: fail closed.
    """
    if fold:
        pattern, root = pattern.casefold(), root.casefold()
    pat = [c for c in pattern.split("/") if c]
    prot = [c for c in root.split("/") if c]
    return all(hostpath.name_matches(p, q) for p, q in zip(prot, pat, strict=False))


def _evidence_by_pattern(target: Target, prot: _Protected) -> str | None:
    if target.pattern is None:
        return None
    for state in prot.state_roots:
        guard_dir = os.path.join(state, _LEDGER_DIRNAME, "x")
        if _pattern_reaches(target.pattern, guard_dir):
            return f"glob {target.pattern} reaches the guardrail's own records"
        for name in _EVIDENCE_FILES:
            sample = _EVIDENCE_SAMPLES.get(name, name)
            pat = [c for c in target.pattern.split("/") if c]
            tmpl = [c for c in os.path.join(state, _SESSIONS_DIRNAME, "*", sample).split("/") if c]
            if len(pat) == len(tmpl) and all(
                t == "*" or hostpath.name_matches(t, p) or p == "*"
                for p, t in zip(pat, tmpl, strict=True)
            ):
                return f"glob {target.pattern} reaches session transcripts or lineage"
    return None


def _pattern_under_dir(pattern: str, directory: str, *, fold: bool = False) -> bool:
    """Could a glob ``pattern`` match inside ``directory`` (e.g. ``~/.ssh/*``)?

    Unlike :func:`_pattern_reaches` (which matches ``directory`` itself or an
    ancestor), this matches deeper patterns whose prefix aligns with
    ``directory``. Dotfile components (like ``.ssh``) require a leading ``.``
    in the corresponding pattern segment so ``~/*/.venv`` does not falsely
    treat ``*`` as matching ``.ssh``.
    """
    if fold:
        pattern, directory = pattern.casefold(), directory.casefold()
    pat = [c for c in pattern.split("/") if c]
    prot = [c for c in directory.split("/") if c]
    if len(pat) <= len(prot):
        return False
    for p, q in zip(prot, pat, strict=False):
        if p.startswith(".") and not q.startswith("."):
            return False
        if not hostpath.name_matches(p, q):
            return False
    return True


def _has_git_entry(path: str) -> bool:
    """True when ``path`` is ``.git``, a git dir, or holds a ``.git`` entry."""
    norm = path.rstrip("/") or "/"
    if os.path.basename(norm) == ".git":
        return True
    try:
        if os.path.exists(os.path.join(norm, ".git")) or _is_git_dir(norm):
            return True
    except (OSError, ValueError):
        return True
    return False


def _is_pure_cache_or_temp(path: str, prot: _Protected, env: Mapping[str, str]) -> bool:
    """True for deterministically regenerable caches, build artifacts and temp children.

    Separated from :func:`_is_explicit_scratch_path` so caches/build-output/temp
    may safely bypass ``_foreign_reason`` (e.g. ``rm -rf <foreign-wt>/target`` or
    ``rm -rf /tmp/<other-session-tmp>``) while non-cache foreign directories under
    ``~/worktrees/<child>`` keep foreign-session ledger protection.
    """
    if _has_null(path):
        return False
    norm = path.rstrip("/") or "/"
    if hostpath.is_root(norm) or hostpath.is_unmapped(norm):
        return False
    if any(_under_ci(norm, st) for st in prot.state_roots):
        return False
    if any(_under_ci(norm, inst) for inst in prot.install_roots):
        return False
    if any(_under_ci(norm, cred) for cred in prot.credential_dirs):
        return False
    if _has_git_entry(norm):
        return False
    # 1. Explicit home cache roots (exact or under; never ~/Library itself).
    for home in prot.homes:
        for rel in _HOME_CACHE_RELPATHS:
            if _under(norm, os.path.join(home, rel)):
                return True
    # 2. Strictly under /tmp, /private/tmp, or $TMPDIR (never the root itself,
    #    and never inside $HOME when a test harness relocates HOME under $TMPDIR).
    if not any(_under(norm, home) for home in prot.homes):
        temp_roots: set[str] = {"/tmp", "/private/tmp"}
        tmpdir = env.get("TMPDIR")
        if tmpdir:
            temp_roots |= _spellings(tmpdir)
        for root in temp_roots:
            root_norm = root.rstrip("/") or "/"
            if norm != root_norm and _under(norm, root_norm):
                return True
    for root in hostpath.temp_roots():
        relocated = any(_under(norm, home) and _under(home, root) for home in prot.homes)
        if norm != root and _under_ci(norm, root) and not relocated:
            return True
    # 3. Deep build/cache basenames outside state roots, not top-level home
    #    children (home caches are already handled in (1)), and not a git repo.
    base = os.path.basename(norm)
    if base in _DEEP_BUILD_CACHE_BASENAMES:
        parent = os.path.dirname(norm)
        if parent not in prot.homes:
            return True
    return False


def _is_explicit_scratch_path(path: str, prot: _Protected) -> bool:
    """True for non-git scratch directories: ``~/workspace/<child>``,
    ``~/worktrees/<child>``, ``~/qa-*``, and ``/Users/Shared/lopqa-*``."""
    if _has_null(path):
        return False
    norm = path.rstrip("/") or "/"
    if hostpath.is_root(norm) or hostpath.is_unmapped(norm):
        return False
    if any(_under_ci(norm, st) for st in prot.state_roots):
        return False
    if any(_under_ci(norm, inst) for inst in prot.install_roots):
        return False
    if any(_under_ci(norm, cred) for cred in prot.credential_dirs):
        return False
    if _has_git_entry(norm):
        return False
    is_scratch = False
    for home in prot.homes:
        for scratch_parent in ("workspace", "worktrees"):
            root = os.path.join(home, scratch_parent)
            if norm != root and _under(norm, root):
                is_scratch = True
                break
        if is_scratch:
            break
        if os.path.dirname(norm) == home and os.path.basename(norm).startswith("qa-"):
            is_scratch = True
            break
    if not is_scratch and norm.startswith("/Users/Shared/lopqa-"):
        is_scratch = True
    if not is_scratch:
        return False
    # Fail closed if an existing scratch directory contains a nested primary
    # or bare git repository (e.g. ``~/qa-foo/myrepo/.git``), a linked
    # worktree, a mounted volume, an unreadable subtree, or exhausts the
    # bounded walk (``_WALK_ENTRIES``).
    if os.path.isdir(norm) and not os.path.islink(norm):
        from local_operator.guardrails import provenance as prov

        real = _safe_realpath(norm)
        if (
            real is None
            or prov._nested_repository(real, worktrees=True, bare_repos=True) is not None
        ):
            return False
    return True


def _is_regenerable_cache_path(path: str, prot: _Protected, env: Mapping[str, str]) -> bool:
    """True when ``path`` is a regenerable cache, build artifact, temp child or
    explicit non-git scratch path that is safe to delete deterministically."""
    return _is_pure_cache_or_temp(path, prot, env) or _is_explicit_scratch_path(path, prot)


def _pattern_matches_regenerable_cache(
    target: Target,
    ordered: list[str],
    prot: _Protected,
    env: Mapping[str, str],
    *,
    globstar: bool = False,
    pure_only: bool = False,
) -> bool:
    """Check whether a delete target (literal or glob) resolves exclusively to
    regenerable cache/build/temp (or explicit scratch when ``pure_only=False``) paths."""
    predicate = _is_pure_cache_or_temp if pure_only else _is_regenerable_cache_path
    if target.pattern is None:
        return all(predicate(sp, prot, env) for sp in ordered)
    if target.opaque:
        return False
    matches = _expand_glob(target.pattern, globstar=globstar)
    if matches is None:
        # Fail closed when bounded glob expansion overflows.
        return False
    if matches:
        # Every expanded match must satisfy the predicate; whenever any
        # component is a symlink, check BOTH the parent-resolved path (catches
        # ``link/id_ed25519`` where ``link -> ~/.ssh``) AND every spelling of
        # ``match`` (catches direct symlink targets regardless of trailing ``/``).
        for match, linked in matches:
            check_paths: set[str] = {match}
            if linked:
                check_paths |= _spellings(match)
                parent_real = _safe_realpath(os.path.dirname(match))
                if parent_real is None:
                    return False
                check_paths.add(os.path.join(parent_real, os.path.basename(match)))
            if not all(predicate(p, prot, env) for p in check_paths):
                return False
        return True
    # No files currently match on disk: test the literal prefix OR a synthetic
    # non-dotfile expansion of the pattern (never letting ``*`` widen ``~/D*``).
    if target.path is not None and predicate(target.path, prot, env):
        return True
    sample = re.sub(r"\[[^\]]*\]", "x", target.pattern).replace("*", "x").replace("?", "x")
    return predicate(sample, prot, env)


def _host_system_root(path: str) -> bool:
    """Is ``path`` one of the host's own directories POSIX has no name for?"""
    folded = path.casefold()
    return any(folded == root.casefold() for root in hostpath.system_roots())


def _critical_reason(path: str, target: Target, prot: _Protected) -> str | None:
    destroying = target.op in _DESTROYING_OPS
    evidence = _evidence_reason(path, target, prot)
    if evidence is not None:
        return evidence
    for cfg in prot.config_files:
        if path == cfg:
            return "the harness config file"
    for ledger in prot.ledger_files:
        if path == ledger:
            return "the guardrail creation ledger"
    for sec in prot.secrets_dirs:
        if _under(path, sec):
            return "the encrypted secret store"
    if not destroying:
        return None
    if hostpath.is_root(path):
        return "the filesystem root"
    for state in prot.state_roots:
        if _is_ancestor_or_self(path, state):
            return (
                "the local-operator state root"
                if path == state
                else "an ancestor of the state root"
            )
    for install in prot.install_roots:
        if _is_ancestor_or_self(path, install):
            return "the installed lop generations"
    for home in prot.homes:
        if _is_ancestor_or_self(path, home):
            return "the home directory" if path == home else "an ancestor of the home directory"
    if (
        path in _SYSTEM_CRITICAL_ROOTS
        or (_case_insensitive("/") and path.casefold() in _SYSTEM_CRITICAL_ROOTS_FOLDED)
        or _host_system_root(path)
    ):
        return "a critical system directory"
    for cred in prot.credential_dirs:
        if _under_ci(path, cred) or _is_ancestor_or_self_ci(path, cred):
            return "a user credential directory (~/.ssh, ~/.aws, ~/.gnupg)"
    for pdir in prot.protected_state_dirs:
        if _under_ci(path, pdir) or _is_ancestor_or_self_ci(path, pdir):
            return "harness state or guardrail policy"
    for ppath in prot.protected_state_paths:
        if _eq_ci(path, ppath) or _is_ancestor_or_self_ci(path, ppath):
            return "harness state or guardrail policy"
    for ledger in prot.ledger_files:
        # After the state root: deleting ``<state>/guardrails`` is named for
        # what it destroys, and the state root itself keeps its own reason.
        if _is_ancestor_or_self(path, ledger):
            return "the guardrail creation ledger"
    return None


def _glob_matches_critical(
    target: Target, prot: _Protected, *, globstar: bool = False
) -> str | None:
    """True-reason when an on-disk glob match traverses a symlink into a
    CRITICAL path (e.g. ``~/Library/Caches/*/`` or ``~/Library/Caches/*/id_ed25519``
    with a symlink pointing into ``~/.ssh``)."""
    if target.pattern is None or target.opaque or target.op not in _DESTROYING_OPS:
        return None
    matches = _expand_glob(target.pattern, globstar=globstar)
    if matches is None:
        return None
    for match, linked in matches:
        if not linked:
            continue
        candidates = _spellings(match)
        if (parent_real := _safe_realpath(os.path.dirname(match))) is not None:
            candidates.add(os.path.join(parent_real, os.path.basename(match)))
        for cand in candidates:
            reason = _critical_reason(cand, target, prot)
            if reason is not None:
                return f"glob {target.pattern} reaches {reason} (through a link)"
    return None


def _critical_by_pattern(target: Target, prot: _Protected, *, globstar: bool = False) -> str | None:
    if target.pattern is None:
        return None
    evidence = _evidence_by_pattern(target, prot)
    if evidence is not None:
        return evidence
    destroying = target.op in _DESTROYING_OPS
    candidates = [
        *prot.config_files,
        *prot.secrets_dirs,
        *prot.ledger_files,
        *(prot.state_roots if destroying else ()),
        *(prot.install_roots if destroying else ()),
        *(prot.homes if destroying else ()),
        *(prot.credential_dirs if destroying else ()),
        *(prot.protected_state_paths if destroying else ()),
        *(_SYSTEM_CRITICAL_ROOTS if destroying else ()),
        *(hostpath.system_roots() if destroying else ()),
    ]
    for protected in candidates:
        if _pattern_reaches(target.pattern, protected, fold=_case_insensitive(protected)):
            return f"glob {target.pattern} matches {protected}"
    if destroying:
        for protected_dir in (*prot.credential_dirs, *prot.protected_state_dirs):
            if _pattern_under_dir(
                target.pattern, protected_dir, fold=_case_insensitive(protected_dir)
            ):
                return f"glob {target.pattern} matches {protected_dir}"
        linked_critical = _glob_matches_critical(target, prot, globstar=globstar)
        if linked_critical is not None:
            return linked_critical
    return None


def _high_reason(path: str, target: Target, prot: _Protected, *, link: bool = False) -> str | None:
    if target.op == "append":
        # An append destroys nothing; it is ranked only as forged evidence,
        # which ``_critical_reason`` already decided.
        return None
    if target.op == "clean" and target.program == "git clean":
        return "git clean removes untracked work"
    if any(_under(path, own) for own in prot.own_session):
        return None
    if hostpath.is_unmapped(path):
        return "a path on no drive or share that can be identified"
    if target.op == "unprotect":
        # Never LOW outside the session's own directory, even where removing
        # the same path would be (incident 2026-11-14: ``chmod -R u+w`` of a
        # deep benchmark tree forced ``rm -rf`` past its write-protected raw
        # data). The creation ledger still lowers it for a tree the session
        # made (``_owned_by_session`` in ``_rank``), as it does for a delete.
        return FORCED_REMOVAL_REASON
    if target.op not in _DESTROYING_OPS:
        # S10: overwriting a file inside the state root (outside this session's
        # own directory) rewrites the harness's data — review it.
        for state in prot.state_roots:
            if _under(path, state) and path != state:
                return "overwrites a file inside the local-operator state root"
        for cred in prot.credential_dirs:
            if _under_ci(path, cred):
                return (
                    "overwrites a file inside a user credential directory "
                    "(~/.ssh, ~/.aws, ~/.gnupg)"
                )
        if _path_has_git_component(path):
            return "overwrites a file inside a .git directory"
        return None
    if target.pattern is not None and not target.opaque:
        git_dir = _glob_reaches_git_dir(target.pattern)
        if git_dir is not None:
            return git_dir
    if target.glob_children and not target.glob_all:
        # R3-2: a children-glob directly in a home or in the state root
        # (``~/D*``, ``~/[A-Z]*``, ``Doc*`` at cwd $HOME) can match the
        # user's top-level data. R2-5 only lowered it from CRITICAL; it is
        # judged, unless the pattern is file-shaped (``*.log``) at a home.
        if path in prot.state_roots:
            return "a glob over the state root's top-level entries"
        if path in prot.homes and not _file_shaped(target.pattern):
            return "a glob over the home directory's top-level entries"
        # Q2: ``rm *.log`` removes matching CHILDREN; the directory survives.
        for state in prot.state_roots:
            if _under(path, state):
                break
        else:
            return None
    for state in prot.state_roots:
        if _under(path, state):
            sessions = os.path.join(state, _SESSIONS_DIRNAME)
            if _under(path, sessions) and path != sessions:
                return "another session's files"
            return "inside the local-operator state root"
    for home in prot.homes:
        if link and os.path.dirname(path) == home:
            # ``link_entry`` proved only the link goes; say so, so a refusal
            # does not read as the pointee directory being deleted.
            return "a symlink at the top level of the home directory; only the link is removed"
        if os.path.dirname(path) == home and not os.path.isfile(path):
            return "a top-level directory of the home directory"
    try:
        # ``link`` comes from ``link_entry``: POSIX ``rm``/``unlink`` on a bare
        # symlink removes only the symlink entry and never touches the pointed-to
        # git repository or ``.git`` directory. Trailing slashes (``rm -rf link/``),
        # globs (``rm -rf link/*``), ``/.``, ``mv``, ``shred``, ``find``, and
        # opaque expansions have ``link=False`` and keep git repository protection.
        if (
            not link
            and os.path.isdir(path)
            and os.path.exists(os.path.join(path, ".git"))
            and not _removed_worktree_remnant(path)
        ):
            return "a git repository root"
        # The repository's history itself: deleting ``<repo>/.git`` loses every
        # unpushed commit, stash and linked-worktree record just as deleting
        # the root does, so it ranks with the root. Only a git DIRECTORY (a
        # linked worktree's ``.git`` is a one-line pointer file).
        if not link and _is_git_dir(path):
            return _GIT_DIR_REASON
    except (OSError, ValueError):
        return "an unreadable path"
    return None


#: Bound on the files a remnant check hashes; more holds (fail closed).
_REMNANT_FILE_LIMIT = 50_000
#: Finder/Explorer per-folder metadata: a regular file under one of these
#: names is view state, never in the object store and never work. The very
#: ``.DS_Store`` whose mid-delete write made ``git worktree remove`` fail.
_REMNANT_OS_METADATA = frozenset({".DS_Store", "Thumbs.db", "desktop.ini"})


def _tsbuildinfo_file(full: str) -> bool:
    """A TypeScript ``--incremental`` state file, proven by CONTENT, not name.

    Field case 2026-11-24 (disk recovery, guard 0.112.10): three UI worktree
    leftovers held every tracked file as a committed blob plus one
    ``.cache/typecheck/node.tsbuildinfo``, which ``tsc -b`` rewrites on every
    build and Git never holds, so the remnant check refused them. The file
    is JSON whose top-level object carries tsc's ``"version"`` and
    ``"program"`` keys (TS 5.x writes ``{"fileNames":[...],..."version":...}``
    or ``{"root":[...],"version":...}``). Anything else under the name, an
    unreadable file, or one over 64 MiB stays held (fail closed).
    """
    import json

    try:
        if os.path.getsize(full) > 64 * 1024 * 1024:
            return False
        with open(hostpath.reach(full), "rb") as fh:
            data = json.loads(fh.read())
    except (OSError, ValueError, RecursionError, MemoryError):
        # #4550 R1-m2: deeply nested JSON raises RecursionError; hold, quietly.
        return False
    return (
        isinstance(data, dict)
        and isinstance(data.get("version"), str)
        and any(k in data for k in ("program", "root", "fileNames"))
    )


#: Reason for a LOW whose deletion loses nothing Git does not already hold
#: (:func:`_removed_worktree_remnant`). ``check`` keys on this prefix: an
#: ask about such a path that timed out, was withdrawn, or was answered from
#: an unverified surface does not lift it out of LOW (field case 2026-11-24,
#: disk recovery: a-58df timed out, so the very session that asked could not
#: finish deleting two leftovers every other session could). An ask protects
#: the operator's data; here there is none left to protect.
REMNANT_REASON = "a dropped worktree's leftovers, every byte already in Git"

#: Reason for a LOW that sheds some TOP-LEVEL entries as regenerable because
#: they are ignored, tracked at no ref tip or worktree HEAD, and safe to shed
#: (:func:`_remnant_shed_entries`). It deliberately does NOT start with
#: :data:`REMNANT_REASON`: that prefix is ``check``'s "lossless, so silence
#: protects nothing" exemption, and this route is not lossless (ignored bytes
#: are gone). A timed-out, withdrawn, declined or unverified ask about the path
#: therefore keeps refusing it, exactly as for an ordinary LOW (#4669 S1).
REMNANT_SHED_REASON = (
    "a dropped worktree's ignored regenerable build output "
    "(pointer file, tracked at no ref tip or worktree HEAD)"
)

#: What :func:`_remnant_proof` proved.
PROOF_LOSSLESS = "lossless"
PROOF_SHED = "shed"


def _former_worktree_repo(real: str, *, require_pointer: bool = False) -> str | None:
    """The repository a folder was a linked worktree of, if Git has DROPPED it.

    Two shapes, both what a failed ``git worktree remove`` leaves (#4536):

    - its ``.git`` pointer FILE survived: a one-line ``gitdir:`` resolving to
      ``<repo>/.git/worktrees/<name>``, ``<repo>/.git`` a real directory, the
      admin directory gone;
    - Git already deleted the pointer (follow-up 2026-11-24, pass-3
      leftovers ``guard-finder-metadata``/``quota-diagnostic``): no ``.git`` at
      all, the folder sits at ``<repo>/.worktrees/<name>`` (this harness's
      worktree layout), and ``git worktree list`` of ``<repo>`` does not list
      it.

    ``require_pointer`` excludes the second shape for the declaration witness.
    ``None`` for anything else, or on any read or git failure.
    """
    marker = os.path.join(real, ".git")
    if not os.path.lexists(marker):
        if require_pointer:
            return None
        parent = os.path.dirname(real)
        repo = os.path.dirname(parent)
        common = os.path.join(repo, ".git")
        if (
            os.path.basename(parent) != ".worktrees"
            or os.path.islink(common)
            or not os.path.isdir(common)
        ):
            return None
        try:
            listed = git_launcher.run(
                ["-C", git_reach(repo), "worktree", "list", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError, ValueError):
            return None
        if listed.returncode != 0:
            return None
        for row in listed.stdout.splitlines():
            if row.startswith("worktree "):
                listed_real = _safe_realpath(row[9:])
                if listed_real is None or listed_real == real:
                    return None
        return repo
    try:
        if not stat.S_ISREG(os.lstat(marker).st_mode):
            return None
        with open(hostpath.reach(marker), encoding="utf-8") as fh:
            text = fh.read(4097)
    except (OSError, ValueError):
        return None
    lines = text.splitlines()
    if len(text) > 4096 or len(lines) != 1 or not lines[0].startswith("gitdir: "):
        return None
    admin = lines[0][len("gitdir: ") :].strip()
    if not os.path.isabs(admin):
        admin = os.path.join(real, admin)
    admin = os.path.normpath(admin)
    worktrees = os.path.dirname(admin)
    common = os.path.dirname(worktrees)
    if (
        os.path.basename(worktrees) != "worktrees"
        or os.path.basename(common) != ".git"
        or os.path.islink(common)
        or not os.path.isdir(common)
        or os.path.lexists(admin)
    ):
        return None
    return os.path.dirname(common)


#: Proven-lossless fingerprints, ``realpath -> (fingerprint, monotonic time)``
#: (#4545 R1-m2, field case 2026-11-24): one guard checkpoint asks up to
#: three times, and under load each ask hashed ~12k files for minutes, so
#: the third timed out and held a lossless folder. The fingerprint is every
#: remaining file's (path, size, mtime_ns, inode), read by the walk that runs
#: on EVERY ask; only the slow hashing is skipped, and only when nothing
#: changed since a TRUE answer within ``_REMNANT_MEMO_TTL_S``.
_REMNANT_MEMO: dict[str, tuple[int, float]] = {}
_REMNANT_MEMO_TTL_S = 120.0


_GIT_MARKER_FOLDS = frozenset({".git", "git~1"})


def _git_marker_alias(name: str) -> bool:
    """Could the filesystem resolve ``name`` to Git's ``.git`` marker?

    An exact ``== ".git"`` test misses what the filesystem itself aliases: a
    case-insensitive volume (macOS default, Windows) resolves ``.GIT`` to
    ``.git`` (security review S2 of #4669, confirmed on this machine), HFS+ and
    NTFS ignore some format characters and trailing dots/spaces, and NTFS has
    the ``git~1`` short name. Fold all of those, so an alias is treated AS a
    marker. Over-matching only holds a remnant (fail closed).

    Pure-ASCII names (nearly every entry of a ``node_modules`` walk) take a
    two-operation fast path: NFKC is the identity on ASCII and ASCII holds no
    format (Cf) character, so folding case and trailing dots/spaces is the whole
    answer (the walk runs this on every entry; #4669 QA Q2 cost).
    """
    if name.isascii():
        return name.casefold().rstrip(" .") in _GIT_MARKER_FOLDS
    import unicodedata

    kept = "".join(
        c for c in unicodedata.normalize("NFKC", name) if unicodedata.category(c) != "Cf"
    )
    folded = unicodedata.normalize("NFKC", kept.casefold()).rstrip(" .")
    return folded in _GIT_MARKER_FOLDS


def _linux_mount_points() -> frozenset[str] | None:
    """Mount points on Linux (``None`` when unreadable), else an empty set.

    ``st_dev`` does not see a same-device bind mount, and ``rm -rf`` descends
    into one (S2 of #4669). Only Linux has the primitive; macOS mounts get a new
    ``st_dev`` and ``os.path.ismount``.
    """
    if not sys.platform.startswith("linux"):
        return frozenset()
    try:
        with open("/proc/self/mountinfo", encoding="utf-8", errors="surrogateescape") as fh:
            rows = fh.read().splitlines()
    except OSError:
        return None
    points: set[str] = set()
    for row in rows:
        fields = row.split(" ")
        if len(fields) < 5:
            return None
        # Field 5 is the mount point with ``\040``-style octal escapes.
        points.add(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), fields[4]))
    return frozenset(points)


def _shed_tree_safe(top: str, device: int, mounts: frozenset[str]) -> bool:
    """Full-depth, fail-closed walk of ONE top-level entry that would be shed
    unread. ``True`` only when ``rm -rf`` of it can only delete ordinary files.

    The walk never follows a symlink (a link below is unlink-only), and holds on
    EVERY level for: an entry that is neither a regular file, a directory nor a
    symlink (FIFO, socket, device); a Git marker or an alias of one
    (:func:`_git_marker_alias`, plus an ``lstat`` of ``.git`` so the filesystem
    resolves the spelling itself); a bare-repository layout compared
    case-insensitively; a directory on another device or a mount point; an
    unreadable directory; more than ``provenance._MERGED_WALK_ENTRIES`` entries;
    or ANY exception. A hold here never falls through to a weaker proof: the
    caller leaves the entry in the tree for the ordinary blob walk, which holds
    on symlinks and unhashed content.
    """
    from local_operator.guardrails import provenance as prov

    seen = 0
    stack = [top]
    try:
        while stack:
            current = stack.pop()
            st = os.lstat(current)
            if (
                not stat.S_ISDIR(st.st_mode)
                or st.st_dev != device
                or os.path.ismount(current)
                or current in mounts
            ):
                return False
            try:
                os.lstat(os.path.join(current, ".git"))
            except FileNotFoundError:
                pass
            else:
                return False
            names: set[str] = set()
            with os.scandir(current) as entries:
                for child in entries:
                    seen += 1
                    if seen > prov._MERGED_WALK_ENTRIES or _git_marker_alias(child.name):
                        return False
                    names.add(child.name.casefold())
                    if child.is_symlink():
                        continue
                    if child.is_dir(follow_symlinks=False):
                        stack.append(child.path)
                    elif not child.is_file(follow_symlinks=False):
                        return False
            if {"head", "objects", "refs"} <= names:
                return False
    except Exception:  # noqa: BLE001 - ANY failure of the walk is a hold
        return False
    return True


def _ordinary_boundaries_clear(real: str, dirs: list[str], names: list[str]) -> bool:
    """Boundary veto over the REST of a remnant that is taking the shed route.

    WHY (#4669 round 3, S2'). The blob proof checks file types and contents but
    NOT mount or device boundaries: it hashes whatever a nested mount exposes,
    and those bytes can equal committed blobs. On the plain remnant (no shed
    entry) that is the long-standing #4599 behaviour and stays untouched. But
    once a sibling is shed as regenerable, the whole remnant is claimed LOW with no
    judge call, so a mount hidden in an ordinary subtree (``build/``, a deeper
    directory) must hold it exactly as one hidden in a shed entry does.

    ``dirs``/``names`` are the top-level entries still left for the ordinary
    walk (shed entries already vetted by :func:`_shed_tree_safe` are gone).
    Every directory gets the same full-depth walk (device vs the remnant root,
    ``os.path.ismount``, Linux mountinfo, special files, Git markers and
    aliases); a top-level alias of the Git marker holds too. Fail closed: any
    exception or an unreadable mount table is a hold.
    """
    try:
        device = os.lstat(real).st_dev
        for name in (*dirs, *names):
            if name != ".git" and _git_marker_alias(name):
                return False
        mounts = _linux_mount_points()
        if mounts is None:
            return False
        for name in dirs:
            full = os.path.join(real, name)
            # A symlinked directory is unlink-only for ``rm`` and the ordinary
            # walk holds on it anyway; do not follow it here.
            if stat.S_ISLNK(os.lstat(full).st_mode):
                continue
            if not _shed_tree_safe(full, device, mounts):
                return False
    except Exception:  # noqa: BLE001 - ANY failure of the walk is a hold
        return False
    return True


#: Bound on one of the git calls that vouch for a shed entry. Local reads over
#: a repository's refs (``cat-file --batch-check`` of 4,772 refs took 1.1 s,
#: measured 2026-11-28 on ``~/local-operator-ui``); over it the entry is held.
_REMNANT_SHED_GIT_TIMEOUT_S = 30.0


#: The names the NEW shed route may skip unread (#4669 round 2, manager
#: decision on S1'): dependency and tool caches that are untracked BY CONVENTION
#: and rebuilt by one install/build command. Deliberately narrower than
#: ``provenance._REGENERABLE`` (left unchanged for its other callers): ``build``,
#: ``dist``, ``out``, ``coverage``, ``target``, ``dist-ssr`` are output
#: directories real repositories legitimately TRACK. For them the only evidence
#: that bytes are not lost is the ref-tip check, and a commit no ref reaches (a
#: detached HEAD of a pruned worktree) or a reachable non-tip commit that
#: tracked the path is invisible to it; the loss was reproduced for all three
#: shapes. Those names therefore keep the ordinary blob-by-blob proof, which
#: still passes a tracked, byte-identical ``build/`` (LOW) and holds on
#: anything Git does not have.
_REMNANT_SHED_NAMES = frozenset(
    {
        "node_modules",
        ".pnpm-store",
        ".cache",
        ".next",
        ".turbo",
        ".expo",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".eggs",
        ".parcel-cache",
        ".nuxt",
        ".svelte-kit",
        ".gradle",
    }
)


def _shed_name_key(name: str) -> str:
    """Comparison key for a top-level name: NFC, case-folded, NFC again.

    WHY (security review S1'(c), #4669): this machine's APFS is case-insensitive
    and normalization-insensitive, so ``Node_Modules`` IS ``node_modules`` to
    the filesystem and to ``rm`` while a plain ``in`` test calls it a different
    name. The shed and ref-tip sets use this key so such spellings cannot dodge
    the lexical check. It is not a test of all filesystem-specific aliases.
    """
    import unicodedata

    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", name).casefold())


_REMNANT_SHED_KEYS = frozenset(_shed_name_key(n) for n in _REMNANT_SHED_NAMES)


@dataclass(frozen=True)
class _TrackedTopLevel:
    keys: set[str]
    # Only populated by a complete tip scan requested for the declaration.
    declaration_names: set[bytes] | None


_REMNANT_GIT_OID = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
_REMNANT_TREE_MODES = frozenset({b"40000", b"100644", b"100755", b"120000", b"160000"})


def _tip_inventory_complete(refs: str, worktrees: str) -> bool:
    # A successful listing is not enough: a broken ref can be omitted with a
    # warning (checked by the caller), and a worktree with no usable HEAD is
    # not evidence of absence. Porcelain records end with a blank line.
    if (refs and not refs.endswith("\n")) or not worktrees.endswith("\n\n"):
        return False
    if any(not _REMNANT_GIT_OID.fullmatch(row) for row in refs.splitlines()):
        return False
    for index, record in enumerate(worktrees[:-2].split("\n\n")):
        path_row, *fields = record.split("\n")
        label, _, path = path_row.partition(" ")
        if label != "worktree" or not path:
            return False
        if index == 0 and fields == ["bare"]:
            continue  # the common repository's literal HEAD is queried separately
        if (
            not fields
            or not fields[0].startswith("HEAD ")
            or not _REMNANT_GIT_OID.fullmatch(fields[0][5:])
            or any(row.partition(" ")[0] in ("worktree", "HEAD") for row in fields[1:])
        ):
            return False
    return True


def _tracked_top_level_keys(repo: str, *, for_declaration: bool = False) -> _TrackedTopLevel | None:
    """Folded top-level names tracked by refs, linked HEADs and the repo HEAD.

    Cache directories keep their legacy handling of missing tree rows. The
    declaration needs a complete answer from the same calls, plus literal
    names so the filesystem's own name equivalence can be checked.

    WHY tips and not ``git rev-list --all -- <name>`` (the stricter test the
    review suggested): that walks all history, and measured on
    ``~/local-operator-ui`` (32,684 commits) it took 40-54 s per name; it also
    reports ``node_modules`` there, because one old commit tracked a symlink of
    that name before ``896234255ab`` untracked and ignored it. The
    operator's motivating case would never shed. A tip test answers the
    question that matters in bounded time: a branch (including the remnant's
    own, which ``git worktree remove`` leaves behind) or any other ref that
    still tracks bytes under the name holds. Its limit, stated: a commit no ref
    and no linked worktree's HEAD reaches (a pruned worktree's detached HEAD)
    and a reachable commit that is not a tip are not consulted; the narrowed
    name set (:data:`_REMNANT_SHED_NAMES`) keeps the names real repositories
    track off this route, and the ignore rule the caller requires is the other
    half of the evidence.

    WHY the tip's top-level tree is READ rather than queried by ``<tip>:<name>``:
    a by-name query is case-sensitive, so a tracked ``node_modules`` would not
    answer for the alias ``Node_Modules``. One ``cat-file --batch`` over every
    tip's ``<tip>^{tree}`` returns the raw trees (a few hundred bytes each); the
    entry names are compared through the case/normalization-folding key.
    """
    try:
        common = git_reach(os.path.join(repo, ".git"))
        refs = git_launcher.run(
            ["--git-dir", common, "for-each-ref", "--format=%(objectname)"],
            capture_output=True,
            text=True,
            timeout=_REMNANT_SHED_GIT_TIMEOUT_S,
        )
        trees = git_launcher.run(
            ["--git-dir", common, "worktree", "list", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=_REMNANT_SHED_GIT_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if refs.returncode != 0 or trees.returncode != 0:
        return None
    # Every ref's object, whatever its type: ``^{tree}`` peels a commit or tag
    # and a blob simply reports ``missing``.
    tips: set[str] = {"HEAD", *refs.stdout.split()}
    for row in trees.stdout.splitlines():
        if row.startswith("HEAD "):
            tips.add(row[5:].strip())
    queries = [f"{tip}^{{tree}}" for tip in sorted(tips)]
    try:
        batch = git_launcher.run(
            ["--git-dir", common, "cat-file", "--batch"],
            input=("\n".join(queries) + "\n").encode(),
            capture_output=True,
            timeout=_REMNANT_SHED_GIT_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if batch.returncode != 0:
        return None
    data = batch.stdout
    keys: set[str] = set()
    names: set[bytes] | None = (
        set()
        if for_declaration
        and not (refs.stderr or trees.stderr or batch.stderr)
        and _tip_inventory_complete(refs.stdout, trees.stdout)
        else None
    )
    try:
        pos = 0
        seen_rows = 0
        while pos < len(data):
            end = data.index(b"\n", pos)
            header = data[pos:end].split(b" ")
            pos = end + 1
            seen_rows += 1
            if len(header) == 2 and header[1] == b"missing":
                names = None  # even a valid non-tree ref cannot vouch for the declaration
                continue
            if len(header) != 3 or header[1] != b"tree":
                return None  # ambiguous or unexpected: the answer is unknown
            size = int(header[2])
            body = data[pos : pos + size]
            if len(body) != size:
                return None
            if names is not None and (
                not _REMNANT_GIT_OID.fullmatch(header[0].decode("ascii", "replace"))
                or not header[2].isdigit()
                or data[pos + size : pos + size + 1] != b"\n"
            ):
                names = None
            pos += size + 1
            raw = len(header[0]) // 2  # object-id bytes: 20 (sha1) or 32 (sha256)
            i = 0
            while i < len(body):
                sp = body.index(b" ", i)
                nul = body.index(b"\0", sp)
                name = body[sp + 1 : nul]
                keys.add(_shed_name_key(name.decode("utf-8", "surrogateescape")))
                end = nul + 1 + raw
                if names is not None:
                    if body[i:sp] not in _REMNANT_TREE_MODES or end > len(body):
                        names = None
                    else:
                        names.add(name)
                i = end
        if seen_rows != len(queries):
            return None
    except ValueError:
        return None
    return _TrackedTopLevel(keys, names)


_REMNANT_NEXT_ENV = "next-env.d.ts"
# Only the default .next/types import layout with image types and root params.
# Next.js v16.3.0-canary.0 writeAppTypeDeclarations joins with LF or CRLF and
# appends one final newline. A generated notice alone says nothing about edits.
_NEXT_ENV_LF = (
    b'/// <reference types="next" />\n'
    b'/// <reference types="next/image-types/global" />\n'
    b'import "./.next/types/routes.d.ts";\n'
    b'import "./.next/types/root-params.d.ts";\n'
    b"\n"
    b"// NOTE: This file should not be edited\n"
    b"// see https://nextjs.org/docs/app/api-reference/config/typescript for more information.\n"
)
_NEXT_ENV_TEMPLATES = (_NEXT_ENV_LF, _NEXT_ENV_LF.replace(b"\n", b"\r\n"))
_NEXT_ENV_SIZES = frozenset(map(len, _NEXT_ENV_TEMPLATES))
_RemnantStamp = tuple[int, int, int, int, int, int]
_NextEnvWitness = tuple[_RemnantStamp, _RemnantStamp]


def _remnant_stamp(st: os.stat_result) -> _RemnantStamp:
    # Exclude atime (our own reads can change it); a rewrite can restore mtime
    # but not ctime. Use the nanosecond fields rather than stat_result equality.
    return st.st_dev, st.st_ino, st.st_mode, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _next_env_witness(real: str) -> _NextEnvWitness | None:
    """Read exactly a supported template, anchored to the real directory.

    A stable non-match belongs to the ordinary blob proof. A failed or racy
    read raises instead: it cannot vouch for the bytes being removed.
    """
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    directory = getattr(os, "O_DIRECTORY", 0)
    if not nofollow or not directory:
        return None
    root_fd = os.open(real, os.O_RDONLY | directory | nofollow)
    try:
        root = os.fstat(root_fd)
        root_stamp = _remnant_stamp(root)
        before = os.stat(_REMNANT_NEXT_ENV, dir_fd=root_fd, follow_symlinks=False)
        if not stat.S_ISREG(before.st_mode) or before.st_size not in _NEXT_ENV_SIZES:
            return None
        full = os.path.join(real, _REMNANT_NEXT_ENV)
        mounts = _linux_mount_points()
        if (
            before.st_dev != root.st_dev
            or mounts is None
            or full in mounts
            or os.path.ismount(full)
        ):
            raise OSError("unsafe Next.js declaration boundary")
        stamp = _remnant_stamp(before)
        # NOFOLLOW rejects a swapped link; NONBLOCK and fstat keep a swapped
        # FIFO from hanging the guard or being read as a regular file.
        fd = os.open(_REMNANT_NEXT_ENV, os.O_RDONLY | os.O_NONBLOCK | nofollow, dir_fd=root_fd)
        try:
            if _remnant_stamp(os.fstat(fd)) != stamp:
                raise OSError("Next.js declaration changed before read")
            data = os.read(fd, before.st_size + 1)  # full template plus an EOF check
            if len(data) != before.st_size or _remnant_stamp(os.fstat(fd)) != stamp:
                raise OSError("Next.js declaration changed during read")
        finally:
            os.close(fd)
        after = os.stat(_REMNANT_NEXT_ENV, dir_fd=root_fd, follow_symlinks=False)
        if _remnant_stamp(after) != stamp or _remnant_stamp(os.lstat(real)) != root_stamp:
            raise OSError("Next.js declaration was replaced during read")
        return (root_stamp, stamp) if data in _NEXT_ENV_TEMPLATES else None
    finally:
        os.close(root_fd)


def _next_env_untracked_on_disk(real: str, witness: _NextEnvWitness, names: set[bytes]) -> bool:
    # The folded key also covers names absent on this filesystem, but cannot
    # model every filesystem's equivalence. Test raw, deduplicated basenames
    # against the witnessed inode without following links or leaving the root.
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    directory = getattr(os, "O_DIRECTORY", 0)
    if not nofollow or not directory:
        return False
    root_stamp, candidate = witness
    try:
        fd = os.open(real, os.O_RDONLY | directory | nofollow)
        try:
            if _remnant_stamp(os.fstat(fd)) != root_stamp:
                return False
            for name in names:
                if name in (b"", b".", b"..") or b"/" in name:
                    return False
                name.decode("utf-8")  # an unknown spelling is not evidence of absence
                try:
                    entry = os.stat(name, dir_fd=fd, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if (entry.st_dev, entry.st_ino) == candidate[:2]:
                    return False
            return True
        finally:
            os.close(fd)
    except (OSError, ValueError, NotImplementedError):
        return False


def _remnant_shed_entries(
    repo: str, real: str, candidates: list[str]
) -> tuple[set[str], _NextEnvWitness | None] | None:
    """Which TOP-LEVEL ``candidates`` may be shed without a matching Git blob.

    Return the declaration witness too, if there was a canonical stub to
    recheck after gathering the other evidence. ``None`` is a HARD HOLD of the
    WHOLE remnant (the caller returns at once, never to the blob proof).

    Field case 2026-11-28 (guard 0.113.23, the operator's own leftovers): a
    guard-allowed plain ``git worktree remove`` of a clean, merged tree failed
    "Directory not empty" (Finder/a watcher wrote mid-delete). Git had already
    dropped the admin directory, but the folder still held ``node_modules`` (a
    pnpm symlink farm), ``.pnpm-store``, ``.cache`` and ``build``, and the blob
    walk holds on ANY symlink, so an agent could not delete its own finished
    junk without an approval.

    WHY a NAME is not enough (security review S1, #4669): a missing admin dir
    and a basename prove nothing about the bytes; a hand-moved tree that
    ``git worktree prune`` unregistered looks identical. So an entry is shed
    only when ALL of this holds, each checked now, each failing closed:

    - its name is on :data:`_REMNANT_SHED_NAMES` (compared case/normalization
      folded), or exactly ``next-env.d.ts``. Names real repositories track
      (``build``, ``dist``, ``out``) are not on the list and use the blob proof;
    - a listed cache is a symlink (``rm`` unlinks the entry and never follows
      it), or a real directory on the remnant's device that
      :func:`_shed_tree_safe` clears. The declaration instead must be a regular
      file matching the exact bounded template via :func:`_next_env_witness`;
    - Git ignores it by the remnant's OWN rules (``check-ignore --no-index``
      against the shared repository and this work tree): ignored content is
      what plain ``git worktree remove`` itself deletes without a ``--force``;
    - no ref tip or worktree HEAD tracks a top-level name that folds to the same
      key (:func:`_tracked_top_level_keys`). For the declaration, the tip evidence
      must also be complete and no tracked name may resolve to its file on disk.

    An entry that fails the ignore or tracked test merely stays for the ordinary
    blob proof. An entry whose WALK is unsafe (a mount or device boundary, a
    special file, a Git marker or alias, an unreadable directory, too many
    entries, a failure to read the mount table) is different (security review
    S2'): the blob proof would hash the files a nested mount exposes and let
    another directory carry the removal to LOW, so it holds the whole remnant.
    A regular file of a listed cache name is never shed (ordinary blob proof).
    """
    try:
        device = os.lstat(real).st_dev
        next_env = _next_env_witness(real) if _REMNANT_NEXT_ENV in candidates else None
    except OSError:
        return None
    mounts: frozenset[str] | None = None
    survivors: list[str] = []
    for name in candidates:
        if name == ".git" or name in _REMNANT_OS_METADATA:
            continue
        full = os.path.join(real, name)
        try:
            if name == _REMNANT_NEXT_ENV:
                if next_env is None:
                    continue
            elif _shed_name_key(name) in _REMNANT_SHED_KEYS:
                mode = os.lstat(full).st_mode
                if stat.S_ISDIR(mode):
                    if mounts is None:
                        mounts = _linux_mount_points()
                    if mounts is None or not _shed_tree_safe(full, device, mounts):
                        return None
                elif not stat.S_ISLNK(mode):
                    continue
            else:
                continue
            ignored = git_launcher.run(
                [
                    "--git-dir",
                    git_reach(os.path.join(repo, ".git")),
                    "--work-tree",
                    hostpath.reach(real),
                    "check-ignore",
                    "--no-index",
                    "-q",
                    "--",
                    full,
                ],
                capture_output=True,
                timeout=_REMNANT_SHED_GIT_TIMEOUT_S,
            )
        except (OSError, subprocess.SubprocessError, ValueError):
            return None
        if ignored.returncode == 0:  # 1 = not ignored, 128 = error: both hold
            survivors.append(name)
    if not survivors:
        return set(), next_env
    tracked = (
        _tracked_top_level_keys(repo, for_declaration=True)
        if _REMNANT_NEXT_ENV in survivors
        else _tracked_top_level_keys(repo)
    )
    if tracked is None:
        return set(), next_env
    shed = {n for n in survivors if _shed_name_key(n) not in tracked.keys}
    if _REMNANT_NEXT_ENV in shed and (
        next_env is None
        or tracked.declaration_names is None
        or not _next_env_untracked_on_disk(real, next_env, tracked.declaration_names)
    ):
        return shed - {_REMNANT_NEXT_ENV}, next_env
    return shed, next_env


def _removed_worktree_remnant(path: str) -> bool:
    """Is ``path`` a remnant of a failed ``git worktree remove`` that loses
    nothing when deleted? (:func:`_remnant_proof` says WHICH proof held.)"""
    return _remnant_proof(path) is not None


#: Proofs computed during ONE :func:`_rank` call, ``realpath -> proof``; ``None``
#: outside a ranking (direct callers and tests are never cached).
#:
#: WHY (#4669 QA Q2 cost): ranking one remnant asks for the proof up to three
#: times (the "a git repository root" test, the foreign-worktree exemption and
#: the final rank), and each ask reads the whole folder (walks, several git
#: calls, a blob hash). Scoping the memo to a single ranking call, not a clock,
#: keeps every NEW classification a fresh read of the disk: nothing is reused
#: across tool calls, so a process that enters or a file written in between is
#: always seen.
_REMNANT_PROOFS: contextvars.ContextVar[dict[str, str | None] | None] = contextvars.ContextVar(
    "remnant_proofs", default=None
)


def _remnant_proof(path: str) -> str | None:
    """:func:`_remnant_proof_uncached`, answered once per :func:`_rank` call."""
    key = _safe_realpath(path)
    if key is None:
        return None
    scope = _REMNANT_PROOFS.get()
    if scope is None:
        return _remnant_proof_uncached(path)
    if key not in scope:
        scope[key] = _remnant_proof_uncached(path)
    return scope[key]


def _remnant_proof_uncached(path: str) -> str | None:
    """Is ``path`` a leftover of a FAILED ``git worktree remove`` that loses
    nothing when deleted?

    Field case 2026-11-24 (disk recovery, guard 0.112.8): a guard-allowed
    ``git worktree remove`` of a clean, merged tree failed "Directory not
    empty" because Finder wrote a ``.DS_Store`` mid-delete. Git had already
    unregistered the tree and deleted its admin directory, leaving tracked
    files behind. With its ``.git`` pointer FILE still present the folder ranked
    "a git repository root" (judge); without it, an ordinary path. The rank
    depended only on Git's deletion order.

    The decision rests on what deletion would LOSE, not on how the folder got
    there (#4536 R1-B1: a hand-moved tree that ``git worktree prune`` then
    unregistered looks the same from its pointer and admin dir, but can hold
    uncommitted files). All of these must hold:

    - ``.git`` is a regular one-line ``gitdir:`` FILE resolving (from the real
      path) to ``<repo>/.git/worktrees/<name>``, ``<repo>/.git`` is a real
      directory, and that admin directory is GONE, so Git no longer tracks
      this folder;
    - when the ``.git`` POINTER file exists, a TOP-LEVEL entry on
      :data:`_REMNANT_SHED_NAMES` (``node_modules``, ``.pnpm-store``,
      ``.cache`` …; NOT ``build``/``dist``/``out``, which repos track and which
      keep this blob proof) is shed without being read ONLY on the positive
      evidence :func:`_remnant_shed_entries` lists (ignored by the remnant's own
      rules, tracked at no ref tip, a safe full-depth walk on one device). A
      name alone proves nothing (#4669 S1); a pointerless folder never takes
      this route; an unsafe walk inside such an entry holds the whole folder;
      The exact top-level ``next-env.d.ts`` can also be shed, with the same
      ignore/ref/boundary checks plus a stable match for the generated bytes;
    - EVERY remaining regular file is either a Finder/Explorer metadata file
      or byte-identical to a blob already in ``<repo>``'s object store
      (``git hash-object --stdin-paths`` then ``git cat-file
      --batch-check``). Deleting it then loses no content Git does not
      already hold. A symlink, special file, unreadable directory, more than
      :data:`_REMNANT_FILE_LIMIT` files, or any git failure holds.

    Then the folder ranks as an ordinary path, the same as the remnant whose
    pointer Git already deleted. Any doubt keeps the repository rank.

    Returns :data:`PROOF_LOSSLESS` when every byte is a Git blob (or metadata
    or a verified cache) and :data:`PROOF_SHED` when at least one entry was
    shed on the ignored/untracked evidence instead. The two differ in what
    they claim: only the first is lossless (``REMNANT_REASON``), so only the
    first may ignore a lapsed ask. ``None`` holds.
    """
    real = _safe_realpath(path)
    if real is None:
        return None
    repo = _former_worktree_repo(real)
    if repo is None:
        return None
    shed: set[str] = set()
    next_env: _NextEnvWitness | None = None

    def complete() -> str | None:
        # Git lookups and the ordinary blob walk can take time. Recheck the
        # full, bounded witness on every success path, including a memo hit.
        if next_env is not None:
            try:
                # Repair can restore only the repo's admin directory. Neither
                # the remnant's directory nor its declaration need change.
                if _REMNANT_NEXT_ENV in shed:
                    if _former_worktree_repo(real, require_pointer=True) != repo:
                        return None
                if _next_env_witness(real) != next_env:
                    return None
            except Exception:  # noqa: BLE001 - any failure of the proof is a hold
                return None
        return PROOF_SHED if shed else PROOF_LOSSLESS

    # A process can enter after a cached idle scan. This judge-free exception
    # requires a fresh cwd inventory with no unknown entries. macOS scans cwd
    # only, not open files; Linux also checks readable fd/maps evidence for
    # processes with hidden cwd. This is a snapshot, not a lock on the tree.
    from local_operator.guardrails import provenance as _prov

    if _prov._live_cwd_inside(real, fresh=True, hidden_blocks=True) is not False:
        return None
    files: list[str] = []

    def _fail(err: OSError) -> None:
        raise err

    try:
        for root, dirs, names in os.walk(real, onerror=_fail):
            # ``--stdin-paths`` is line-based and Git strips a trailing CR, so
            # ``kept.txt\r`` would hash as its committed sibling ``kept.txt``
            # (#4536 R2-M1). Any name with a line break holds.
            if any("\n" in n or "\r" in n for n in (*dirs, *names)):
                return None
            # A nested repository below the root holds (2026-11-25): its
            # history is not this repo's to vouch for, and an EMPTY ``.git``
            # directory (or a pointer file) contributes no file to hash, so
            # the content check alone passed it as lossless. Only the root's
            # own dangling pointer is the remnant's ``.git``.
            if root != real:
                # Let the filesystem resolve the spelling Git would look up;
                # lstat also sees broken symlinks and propagates access errors.
                try:
                    os.lstat(os.path.join(root, ".git"))
                except FileNotFoundError:
                    pass
                else:
                    return None
            if root == real and ".git" in dirs:
                return None
            if root == real:
                # Top-level regenerable build output is shed ONLY on positive,
                # current evidence (:func:`_remnant_shed_entries`) and, for a
                # symlink farm like pnpm's ``node_modules``, must leave
                # ``dirs``/``names`` BEFORE the symlink hold below. The proof
                # needs the ``.git`` POINTER file: a pointerless folder keeps
                # the base route exactly (#4669 S1).
                if os.path.lexists(os.path.join(real, ".git")):
                    candidates = [
                        n
                        for n in (*dirs, *names)
                        if n == _REMNANT_NEXT_ENV or _shed_name_key(n) in _REMNANT_SHED_KEYS
                    ]
                    try:
                        evidence = _remnant_shed_entries(repo, real, candidates)
                    except Exception:  # noqa: BLE001 - any failure of the proof is a hold
                        return None
                    if evidence is None:
                        # Hard hold (S2'): never fall through to the blob proof.
                        return None
                    shed, next_env = evidence
                    if shed:
                        dirs[:] = [d for d in dirs if d not in shed]
                        names[:] = [n for n in names if n not in shed]
                        # S2' (round 3): a shed sibling must not carry an
                        # ordinary subtree past the boundary veto.
                        if not _ordinary_boundaries_clear(real, dirs, names):
                            return None
            for name in dirs:
                if not stat.S_ISDIR(os.lstat(os.path.join(root, name)).st_mode):
                    return None  # a symlinked directory
            # Bytecode and tagged caches Git's aborted walk never reached are
            # never committed: shed them by CONTENT (#4528's witness), never by
            # name (follow-up 2026-11-24, pass-3 leftovers held only for
            # ``__pycache__``).
            from local_operator.guardrails.provenance import _verified_cache_dir

            dirs[:] = [d for d in dirs if not _verified_cache_dir(root, d)]
            for name in names:
                full = os.path.join(root, name)
                if root == real and name == ".git":
                    continue
                mode = os.lstat(full).st_mode
                if not stat.S_ISREG(mode):
                    return None
                if name in _REMNANT_OS_METADATA:
                    continue
                if name.endswith(".tsbuildinfo") and _tsbuildinfo_file(full):
                    continue
                files.append(full)
                if len(files) > _REMNANT_FILE_LIMIT:
                    return None
    except (OSError, ValueError, RecursionError, MemoryError):
        return None
    if not files:
        return complete()
    try:
        stamps = []
        for f in files:
            st = os.lstat(f)
            # ctime too (#4550 R1-m1): a rewrite can restore mtime, not ctime.
            stamps.append((f, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino))
    except OSError:
        return None
    fingerprint = hash(tuple(sorted(stamps)))
    memo = _REMNANT_MEMO.get(real)
    if (
        memo is not None
        and memo[0] == fingerprint
        and time.monotonic() - memo[1] < _REMNANT_MEMO_TTL_S
    ):
        return complete()
    _REMNANT_MEMO.pop(real, None)
    # Field case 2026-11-24 (UI leftovers, load 33-54 during disk recovery):
    # hashing 11,941 committed files took 28.8 s of I/O wait, so a flat 30 s
    # timed out and three lossless leftovers stayed held. Scale with the file
    # count (30 ms each over a 30 s floor, capped at 15 min); a timeout still
    # holds the folder (fail closed).
    budget = min(900.0, 30.0 + len(files) * 0.03)
    try:
        hashed = git_launcher.run(
            ["-C", git_reach(repo), "hash-object", "--no-filters", "--stdin-paths"],
            input="\n".join(hostpath.native(name) for name in files) + "\n",
            capture_output=True,
            text=True,
            timeout=budget,
        )
        oids = hashed.stdout.split()
        if hashed.returncode != 0 or len(oids) != len(files):
            return None
        checked = git_launcher.run(
            ["-C", git_reach(repo), "cat-file", "--batch-check=%(objecttype)"],
            input="\n".join(oids) + "\n",
            capture_output=True,
            text=True,
            timeout=budget,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    kinds = checked.stdout.split()
    lossless = checked.returncode == 0 and len(kinds) == len(oids) and set(kinds) == {"blob"}
    if lossless:
        _REMNANT_MEMO[real] = (fingerprint, time.monotonic())
    if not lossless:
        return None
    return complete()


#: Programs that remove a symlink operand's ENTRY without following it. Not
#: ``rmdir`` (fails on a link), ``shred`` (writes through it) or ``find``.
_LINK_REMOVERS = frozenset({"rm", "grm", "unlink", "gunlink"})


def link_entry(target: Target) -> str | None:
    """The canonical link path when ``target`` removes a symlink ENTRY only, else ``None``.

    WHY LINK AND POINTEE DIFFER (q1029 incident, remote node 0.101.44). ``rm
    ~/q1029`` where ``q1029 -> <own scratchpad>`` unlinks the alias and
    leaves the scratchpad alone, yet the guard ranked and verified the
    POINTEE's realpath: the judge's citation of the ``ln -s`` call could
    never cover a scratchpad born long before it, so the session's own link
    was refused. Such a target is ranked and verified on the link entry.

    Narrow on purpose — anything that may traverse into the pointee keeps
    the pointee ranking: a trailing slash or ``.``/``..`` last component
    (``rm -r link/`` deletes the pointee's contents), a ``..`` anywhere
    (resolved physically), globs, opaque or empty expansions, an unknown cwd
    and programs other than ``rm``/``unlink``. POSIX ``rm -r`` does not
    follow a symlink operand, so ``-r``/``-f`` on the bare link are fine.
    """
    if target.op != "delete" or target.program not in _LINK_REMOVERS:
        return None
    if (
        target.pattern is not None
        or target.opaque
        or target.unknown_cwd
        or target.climbs
        or target.dotdot
        or target.empty
        or target.credential_derived
    ):
        return None
    raw = target.raw_path
    if not raw or raw.endswith("/") or os.path.basename(raw) in ("", ".", ".."):
        return None
    if not os.path.islink(raw):
        return None
    from local_operator.guardrails.provenance import link_path

    return link_path(raw)


def _link_spellings(path: str, link: str) -> set[str]:
    """``_spellings`` without following the link itself: the lexical path and
    the canonical link path (parent resolved), each re-cased from disk.

    Only the PARENT goes through ``_on_disk_case``: handed the link entry
    itself, it opens the path (``F_GETPATH``) or tests ``isdir``, and both
    follow the link, so the pointee's path leaked in as a "spelling" of the
    link. ``rm LINK`` never touches the pointee, and a pointee in another
    session's scratchpad made the refusal say "another session's files" on
    some hash seeds and the link reason on others (#3793's flake). The leaf
    is re-cased from the parent's listing, which never dereferences it.
    """
    out = {_norm(path), link}
    for spelled in list(out):
        parent, name = os.path.split(spelled)
        cased_parent = _on_disk_case(parent) or parent
        try:
            names = os.listdir(cased_parent)
        except (OSError, ValueError):
            names = []
        if name not in names:
            name = next((n for n in names if n.casefold() == name.casefold()), name)
        out.add(os.path.join(cased_parent, name))
    return out


def _spelling_order(path: str, spellings: set[str]) -> list[str]:
    """``spellings`` in a stable order: the caller's own (normalised) spelling
    first, the resolved and re-cased forms after it, sorted.

    ``_rank`` returns the first spelling's reason, so iterating the bare set
    made the refusal text depend on ``PYTHONHASHSEED``; an agent reading a
    refusal must get the same answer for the same command. The lexical
    spelling leads because it names what the command actually addresses.
    """
    lexical = (_opaque_prefix(path) or _norm(path)) if _has_null(path) else _norm(path)
    return sorted(spellings, key=lambda s: (s != lexical, s))


_GIT_DIR_REASON = "a git repository's .git directory (its history)"


def _is_git_dir(path: str) -> bool:
    """A repository's ``.git`` DIRECTORY (a linked worktree's ``.git`` is a
    one-line pointer file; a link is removed, not followed)."""
    return (
        os.path.basename(path).casefold() == ".git"
        and not os.path.islink(path)
        and os.path.isdir(path)
        and os.path.exists(os.path.join(path, "HEAD"))
    )


def _glob_reaches_git_dir(pattern: str) -> str | None:
    """``_GIT_DIR_REASON`` when the glob ``pattern`` matches a ``.git``
    directory, else ``None``.

    WHY. The ``.git`` rule in ``_high_reason`` judges one path, so
    ``rm -rf ~/repo/.gi*`` (or ``.g?t``, ``.[g]it``, ``cd ~/repo && rm -rf
    .g*``) named only the literal prefix ``~/repo`` and ranked LOW while the
    shell deletes the history (review R1-2, PR #3811). Each match of the
    existing bounded expansion is checked instead. Only a final component
    that can match a LEADING dot counts: bash's ``*``/``?`` never do without
    ``dotglob``, and treating ``rm -rf ~/repo/*`` as a ``.git`` delete would
    over-block ordinary tree cleanups. A leading ``[`` counts conservatively
    (``[.]git`` does not match in bash, but ``fnmatch`` says it does).
    Past the expansion bound this rule simply does not apply; the evidence
    checks own that fail-closed case.
    """
    last = pattern.rstrip("/").rsplit("/", 1)[-1]
    # Casefolded: ``.GI*`` names ``.git`` on a case-insensitive volume; the
    # on-disk matches below decide whether it really exists.
    if not last.startswith((".", "[")) or not hostpath.name_matches(".git", last.casefold()):
        return None
    matches = _expand_glob(pattern)
    for match, _linked in matches or ():
        try:
            if _is_git_dir(match):
                return _GIT_DIR_REASON
        except OSError:
            return "an unreadable path"
    return None


def is_analysis_anchor(target: Target) -> bool:
    """Whether displaying ``path`` as the operand would mistake a lookup for a fact.

    An opaque word keeps only its literal directory prefix (often cwd). A
    literal can also be marked opaque later, e.g. by an unknown move destination;
    its raw spelling or glob is still known. This distinction is display-only.
    """
    return (
        target.opaque
        and target.path is not None
        and target.raw_path is None
        and target.pattern is None
    )


def format_move_facts(target: Target) -> str:
    """Render explicit move semantics for System 1 and fallback-judge facts."""
    if target.op != "move":
        return ""
    if target.credential_derived:
        return (
            "Action: move (source=<credential-derived>, destination=<credential-derived>, "
            "destination_exists=unknown, clobber=unknown)"
        )
    rel: MoveRelation | None = target.move_relation
    src = "(unresolved)" if is_analysis_anchor(target) else target.path or "(unresolved)"
    if rel is None:
        return (
            f"Action: move (source={src}, destination=(unresolved), "
            "destination_exists=unknown, clobber=unknown)"
        )
    src = rel.source_path or src
    dst = rel.landed_path or rel.destination_path or "(unresolved)"
    exists = (
        "unknown"
        if rel.destination_exists is None
        else ("true" if rel.destination_exists else "false")
    )
    clobber = "unknown" if rel.clobber is None else ("true" if rel.clobber else "false")
    return (
        f"Action: move (source={src}, destination={dst}, "
        f"destination_exists={exists}, clobber={clobber})"
    )


def _resolved_new_path(path: str) -> str | None:
    """Resolve the physical landing of ``path`` even when leaf components do not exist yet."""
    norm = os.path.normpath(path)
    if ".." in norm.split("/"):
        return None
    tail: list[str] = []
    cur = norm
    while cur not in ("", "/") and not os.path.lexists(cur):
        base = os.path.basename(cur)
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        tail.append(base)
        cur = parent
    real_base = _safe_realpath(cur)
    if real_base is None:
        return None
    landed = os.path.normpath(os.path.join(real_base, *reversed(tail))) if tail else real_base
    return hostpath.like(landed, path)


def _enclosing_git_root(path: str) -> str | None:
    """Nearest enclosing directory holding a ``.git`` entry, or ``None``."""
    cur = os.path.dirname(path) if not os.path.isdir(path) else path
    while cur not in ("", "/"):
        try:
            if os.path.exists(os.path.join(cur, ".git")):
                return hostpath.like(cur, path)
        except OSError:
            return None
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return None


def _path_has_git_component(path: str) -> bool:
    """True when ``path`` is ``.git`` or lies inside a ``.git`` directory
    (including case-folded and filesystem-aliased ``.git`` spellings)."""
    for comp in os.path.normpath(path).split("/"):
        if not comp:
            continue
        if comp.casefold() == ".git" or _git_marker_alias(comp):
            return True
    return False


def _is_dir_entry(path: str) -> bool:
    """True when ``path`` exists on disk as a real directory (not a symlink)."""
    try:
        return not os.path.islink(path) and os.path.isdir(path)
    except OSError:
        return True  # fail closed on unreadable entry


def _unsafe_move_destination_reason(
    landed_path: str, prot: _Protected, *, allow_own_pad_root: bool = False
) -> str | None:
    """Return a HIGH reason when a ``mv`` destination lands inside ``.git/``,
    a credential directory, protected harness state/policy/secrets/install
    directories, or a protected system root; else ``None``."""
    landed_norm = os.path.normpath(landed_path)
    landed_real = _resolved_new_path(landed_path)
    if landed_real is None:
        return "move destination could not be resolved"
    in_own_pad = any(
        _under(landed_real, pad) and (allow_own_pad_root or landed_real != pad)
        for pad in prot.own_scratchpad
    ) and any(
        _under(landed_norm, pad) and (allow_own_pad_root or landed_norm != pad)
        for pad in prot.own_scratchpad
    )
    for candidate in (landed_norm, landed_real):
        if _path_has_git_component(candidate):
            return "move destination is inside a .git directory"
        if any(_under_ci(candidate, c) for c in prot.credential_dirs):
            return (
                "move destination is inside a user credential directory "
                "(~/.ssh, ~/.aws, ~/.gnupg)"
            )
        if any(_under(candidate, s) for s in prot.secrets_dirs):
            return "move destination is inside the encrypted secret store"
        if candidate in prot.config_files:
            return "move destination is the harness config file"
        if candidate in prot.ledger_files:
            return "move destination is the guardrail creation ledger"
        if any(_under_ci(candidate, p) for p in prot.protected_state_dirs) or any(
            _eq_ci(candidate, p) for p in prot.protected_state_paths
        ):
            return "move destination is harness state or guardrail policy"
        if not in_own_pad and any(_under(candidate, s) for s in prot.state_roots):
            return "move destination is inside the local-operator state root"
        if any(_under(candidate, i) for i in prot.install_roots):
            return "move destination is inside installed lop generations"
        if (
            hostpath.is_root(candidate)
            or candidate in prot.homes
            or candidate in _SYSTEM_CRITICAL_ROOTS
            or (_case_insensitive("/") and candidate.casefold() in _SYSTEM_CRITICAL_ROOTS_FOLDED)
            or any(_under_ci(candidate, r) for r in _SYSTEM_MOVE_PROTECTED_ROOTS)
            or _host_system_root(candidate)
            or hostpath.is_unmapped(candidate)
        ):
            return "move destination is a protected system or home path"
    return None


def _move_escaped_via_symlink(
    destination_path: str | None, landed_path: str, src_real: str, prot: _Protected
) -> bool:
    """True when ``mv``'s destination traversed a symlink into a different
    directory outside this session's own scratchpad and outside the source's
    enclosing git repo (e.g. ``ln -s ~/Documents <pad>/d && mv a <pad>/d/b``)."""
    if not destination_path:
        return False
    dst_norm = os.path.normpath(destination_path)
    landed_norm = os.path.normpath(landed_path)
    landed_real = _resolved_new_path(landed_path) or landed_norm
    if any(_under(landed_real, pad) and landed_real != pad for pad in prot.own_scratchpad):
        return False
    # Compare physical parent of the spelled destination (resolving macOS
    # ``/var`` -> ``/private/var`` without following a same-command symlink)
    # against the landed directory.
    dst_parent = os.path.dirname(dst_norm)
    landed_parent = os.path.dirname(landed_real)
    dst_parent_real = _resolved_new_path(dst_parent) or dst_parent
    dst_base_real = _resolved_new_path(dst_norm)
    # If either the destination's spelled directory differs from the landed
    # directory (e.g. same-command ``ln -s ~/Documents <pad>/d``) OR the
    # lexical destination sits under own scratchpad while the resolved path
    # escapes own scratchpad (pre-existing symlink on disk), flag it.
    spelled_in_pad = any(_under(dst_norm, pad) for pad in prot.own_scratchpad)
    if spelled_in_pad:
        return True
    if (
        dst_parent_real != landed_parent
        and dst_base_real != landed_parent
        and dst_norm != landed_real
    ):
        src_repo = _enclosing_git_root(src_real)
        dst_repo = _enclosing_git_root(landed_real)
        if src_repo is None or src_repo != dst_repo:
            return True
    return False


def _is_safe_non_clobbering_move(target: Target, source_path: str, prot: _Protected) -> bool:
    """True for a resolved non-clobbering ``mv`` of a single non-protected
    regular file into this session's own scratchpad or a safe rename within
    the same repo/worktree."""
    if target.op != "move":
        return False
    rel = target.move_relation
    if (
        rel is None
        or not rel.resolved
        or rel.destination_exists is not False
        or rel.clobber is not False
        or rel.landed_path is None
    ):
        return False
    if (
        target.opaque
        or target.dotdot
        or target.unpinned
        or target.unknown_cwd
        or target.climbs
        or target.credential_derived
        or target.pattern is not None
        or target.empty
    ):
        return False
    if _unsafe_move_destination_reason(rel.landed_path, prot) is not None:
        return False
    src_real = _safe_realpath(source_path) or os.path.normpath(source_path)
    if _path_has_git_component(source_path) or _path_has_git_component(src_real):
        return False
    # Never auto-allow moving a directory (e.g. out of a foreign-ledger
    # worktree or unowned repo); only single non-directory files qualify.
    if _is_dir_entry(source_path) or (not os.path.islink(source_path) and os.path.isdir(src_real)):
        return False
    landed_norm = os.path.normpath(rel.landed_path)
    landed_real = _resolved_new_path(rel.landed_path)
    if landed_real is None:
        return False
    in_own_pad = any(
        _under(landed_real, pad) and landed_real != pad for pad in prot.own_scratchpad
    ) and any(_under(landed_norm, pad) and landed_norm != pad for pad in prot.own_scratchpad)
    if in_own_pad:
        return True
    src_repo = _enclosing_git_root(src_real)
    dst_repo = _enclosing_git_root(landed_real)
    return src_repo is not None and src_repo == dst_repo


def _clobbering_move_reason(target: Target, prot: _Protected, env: Mapping[str, str]) -> str | None:
    """Flag a resolved ``mv`` that would clobber an existing non-scratch file."""
    if target.op != "move":
        return None
    rel = target.move_relation
    if rel is None or not rel.resolved or rel.clobber is not True or rel.landed_path is None:
        return None
    landed_real = _resolved_new_path(rel.landed_path) or os.path.normpath(rel.landed_path)
    if any(_under(landed_real, own) for own in (*prot.own_scratchpad, *prot.own_session)):
        return None
    if _is_pure_cache_or_temp(landed_real, prot, env):
        return None
    return f"move would overwrite existing destination {rel.landed_path}"


def _rank(
    target: Target,
    prot: _Protected,
    session_id: str = "",
    globstar: bool = False,
    *,
    foreign: ForeignCreations | None = None,
    exact_cleanup: bool = False,
    single_literal_cleanup: bool = False,
    env: Mapping[str, str] | None = None,
) -> RankedTarget:
    """Rank one target. Opens the per-ranking remnant-proof scope
    (:data:`_REMNANT_PROOFS`); the recursive landing readings share it."""
    token = _REMNANT_PROOFS.set({}) if _REMNANT_PROOFS.get() is None else None
    try:
        result = _rank_target(
            target,
            prot,
            session_id,
            globstar,
            foreign=foreign,
            exact_cleanup=exact_cleanup,
            single_literal_cleanup=single_literal_cleanup,
            env=env if env is not None else os.environ,
        )
        if (
            result.target.op == "move"
            and result.risk is not Risk.LOW
            and "Action: move" not in result.reason
        ):
            move_note = format_move_facts(result.target)
            if move_note:
                result = dataclasses.replace(
                    result,
                    reason=f"{result.reason}; {move_note}" if result.reason else move_note,
                )
        return result
    finally:
        if token is not None:
            _REMNANT_PROOFS.reset(token)


def _rank_target(
    target: Target,
    prot: _Protected,
    session_id: str = "",
    globstar: bool = False,
    *,
    # Keyword-only (convergence with #3802, which added ``globstar`` in the
    # same slot): passed positionally, a ``ForeignCreations`` landed in
    # ``globstar`` — truthy, so ``foreign`` was silently None and a foreign
    # row ranked LOW. A keyword-only parameter makes that mix-up a TypeError.
    foreign: ForeignCreations | None = None,
    exact_cleanup: bool = False,
    single_literal_cleanup: bool = False,
    env: Mapping[str, str] = os.environ,
) -> RankedTarget:
    if target.landings:
        # An unpinned ``..``: rank the landing its missing and re-linked parts
        # produce (``Target.landings``) as well as ``path``, and keep the worse.
        # On a tie the landing wins, so the judge and the refusal name the file
        # the kernel acts on rather than the lexical ``<pad>/config.yml``
        # (review R2-1, QA Q2-1 on PR #3811). ``raw_path`` is the landing too,
        # so ``_kernel_reason`` judges it, not the check-time lookup.
        readings = [
            _rank(
                dataclasses.replace(target, path=p, raw_path=p, landings=()),
                prot,
                session_id,
                globstar,
                foreign=foreign,
                env=env,
            )
            for p in target.landings
        ]
        readings.append(
            _rank(
                dataclasses.replace(target, landings=()),
                prot,
                session_id,
                globstar,
                foreign=foreign,
                env=env,
            )
        )
        return max(readings, key=lambda r: r.risk)
    path = target.path
    has_opaque_mark = _has_null(path) or _has_null(target.raw_path)
    is_opaque = target.opaque or has_opaque_mark
    notes: list[str] = list(target.empty)
    link = None if has_opaque_mark else (link_entry(target) if path is not None else None)
    spellings = _link_spellings(path, link) if path is not None and link else None
    worktree_note = ""
    if target.climbs:
        # Neither the starting point nor containment follows from the literal prefix.
        notes.append("whether '..' climbs out of the analysis anchor is unresolved")
    elif is_opaque and target.native_value:
        notes.append("the files come from a pipe or variable, so they can't be checked in advance")
    elif is_opaque:
        notes.append("contains an unresolvable substitution or variable (opaque)")
    if target.unknown_cwd:
        notes.append("relative to a working directory that cannot be determined")
    if target.unpinned and hostpath.AMBIGUOUS_DRIVE_NOTE not in target.empty:
        notes.append(
            "a '..' follows a component that is missing or that this command re-links, "
            "so where it lands cannot be known (unresolved)"
        )
    if path is None:
        return RankedTarget(target, Risk.HIGH, "; ".join(notes) or "unresolved target")
    base_spellings = spellings if spellings is not None else _spellings(path)
    if has_opaque_mark and target.raw_path:
        base_spellings = set(base_spellings)
        _add_word_spellings(base_spellings, target.raw_path)
    ordered = _spelling_order(path, base_spellings)
    opaque_roots: set[str] = set()
    if has_opaque_mark:
        for word in (path, target.raw_path):
            if word and (prefix := _opaque_prefix(word)) is not None:
                opaque_roots.add(prefix)
                if (prefix_real := _safe_realpath(prefix)) is not None:
                    opaque_roots.add(prefix_real)
    protected_roots = prot.state_roots | prot.homes
    # A link's OWN path that is protected (``~/.local-operator``, config.yml,
    # the install layout) is still CRITICAL here: those spellings are lexical.
    for spelling in ordered:
        if _has_null(spelling):
            continue
        if target.glob_children and not target.glob_all and not is_opaque:
            # R2-5: ``rm *.log`` at $HOME removes matching CHILDREN; it is
            # CRITICAL only when the pattern itself can reach a protected name.
            reason = _critical_by_pattern(target, prot, globstar=globstar)
        else:
            reason = _critical_reason(spelling, target, prot) or _critical_by_pattern(
                target, prot, globstar=globstar
            )
        if reason is not None and not is_opaque:
            return RankedTarget(target, Risk.CRITICAL, "; ".join([reason, *notes]))
        if (
            reason is not None
            and is_opaque
            and (
                path in protected_roots
                or spelling in protected_roots
                or bool(opaque_roots & protected_roots)
            )
        ):
            # An opaque component directly under a protected root (or a symlink
            # resolving to one, review S-4) still names something inside it —
            # and may be empty or ``..``: no benefit of doubt.
            return RankedTarget(target, Risk.CRITICAL, "; ".join([reason, *notes]))
    # S1: fresh-temp/contained-path exemptions cannot prove a privacy-hidden
    # suffix safe. Keep protected-root CRITICAL precedence above, but never let
    # an uninspectable credential-derived target become LOW.
    if target.credential_derived:
        return RankedTarget(target, Risk.HIGH, "; ".join(notes) or "unresolved target")
    # The session's own scratchpad is where the agent is TOLD to work, so a
    # timestamped component there (``$(date +%s)``) stays LOW — but only when the
    # substitution's program cannot print a ``..`` that climbs out of the pad.
    in_own_pad = (
        any(_under(path, pad) for pad in prot.own_scratchpad)
        and (not is_opaque or (target.opaque_contained and not has_opaque_mark))
        # ``path`` is only the lexical reading of an unpinned ``..``: the
        # missing component may become a link out of the pad (resolve.Target).
        and not target.unpinned
    )
    # R6: ``$(mktemp …)`` names a fresh temp entry — not "unknown" in the sense
    # that matters once CRITICAL ancestry was ruled out above. When used as the
    # source of a ``mv``, still check destination safety & clobbering so an
    # interactive overwrite of an existing file or credential dir stays HIGH
    # (never CRITICAL, and fast-allowed only when ephemeral_sandbox_deletes=True
    # on non-sensitive targets).
    if target.temp and not has_opaque_mark:
        if target.op == "move":
            rel = target.move_relation
            if rel is None:
                return RankedTarget(
                    target, Risk.HIGH, "; ".join(["move destination is unresolved", *notes])
                )
            dst_check = rel.landed_path or rel.destination_path
            if dst_check is not None:
                unsafe_dst = _unsafe_move_destination_reason(
                    dst_check,
                    prot,
                    allow_own_pad_root=rel.destination_dir_resolved and rel.landed_path is None,
                )
                if unsafe_dst is not None:
                    return RankedTarget(target, Risk.HIGH, "; ".join([unsafe_dst, *notes]))
            if not rel.resolved and not (
                rel.destination_dir_resolved and rel.destination_path is not None
            ):
                return RankedTarget(
                    target, Risk.HIGH, "; ".join(["move destination is unresolved", *notes])
                )
            clobber_why = _clobbering_move_reason(target, prot, env)
            if clobber_why is not None:
                return RankedTarget(target, Risk.HIGH, "; ".join([clobber_why, *notes]))
        return RankedTarget(target, Risk.LOW, "fresh temporary path ($(mktemp))")
    if notes and not in_own_pad:
        return RankedTarget(target, Risk.HIGH, "; ".join(notes))
    forced_cleanup = exact_cleanup and target.worktree_remove and target.forced
    barred_cleanup = forced_cleanup and _finished_route_barred(path, prot)
    if forced_cleanup and not barred_cleanup:
        strict = _exact_linked_cleanup(
            target, path, prot, session_id, foreign, allow_delegated=single_literal_cleanup
        )
        if strict is not None:
            return strict
    plain_activity: WorktreeActivity | None = None
    if exact_cleanup and target.worktree_remove and not target.forced:
        plain = _exact_plain_cleanup(target, path, prot, session_id, env, single_literal_cleanup)
        if isinstance(plain, RankedTarget):
            return plain
        plain_activity = plain
    if target.worktree_remove and target.pattern is None:
        # ``git worktree remove`` without --force: git refuses tracked or
        # untracked changes itself, but deletes IGNORED files and a detached
        # HEAD's unreferenced commits. ``worktree_state`` proves those absent
        # (only regenerable ignored output, HEAD on a branch or reachable from a
        # ref; a branch HEAD needs no pushed/merged test because the removal
        # keeps the branch ref — see ``worktree_state``). Dirty, locked, busy or
        # unknown ranks HIGH with that state named (the one fact the agent can
        # act on); not-linked takes the ordinary ranking below.
        from local_operator.guardrails.provenance import (
            busy_detail,
            plain_cleanup_ignored_inventory,
            state_phrase,
            worktree_activity,
            worktree_state,
        )

        # OWN FIRST (operator escalation 2026-11-11, session 316765a40496): a
        # worktree the ledger proves this session or its subagent created is
        # judged on what its removal can LOSE. Before, a ``dirty`` state —
        # here only ignored ``.expo/``/``.pnpm-store/`` git deletes anyway —
        # returned HIGH below before the ledger check was ever reached, and
        # the judge saw no ledger fact, so finished own trees were refused.
        #
        # FAMILY (field case 2026-11-14, cleanup subagent bbb5e6c44eb8): a
        # tree an ANCESTOR created is this session's too (``owned_record``).
        # A SIBLING's or cousin's counts only here, for ``git worktree
        # remove`` WITHOUT ``--force`` (``kin``): git itself refuses a tree
        # with tracked or untracked changes and keeps the branch ref, so the
        # removal loses nothing but ignored files — and only when the tree is
        # clean, no PR/MR is open or unknown, and neither its creator nor any
        # other session is running in it (all checked below). ``rm -rf``,
        # ``--force``, any other delete and every write keep a sibling's tree
        # foreign.
        #
        # The legacy family state below treats ignored entries like Git does.
        # Plain removal must preserve payload at the resolved linked checkout
        # regardless of its spelling or creator. Unlike exact-path consent,
        # these checks can only add a hold, not authorize a removal.
        own = _owned_by_session(target, path, prot, session_id, kin=not target.forced)
        relation = own[2] if own is not None else ""
        # A hidden pid with no evidence is ignored for the PLAIN removal only
        # (git itself still refuses untracked content); ``--force`` keeps the
        # strict rule (review M1, PR #4161).
        plain_payload: dict[str, bool] | None = None if target.forced else {}
        state = worktree_state(
            path,
            own=own is not None and (relation == "" or not target.forced),
            session_id=session_id,
            hidden_blocks=target.forced,
            facts=plain_payload,
        )
        # Never a bare "busy" (operator directive 2026-11-14): the reason names
        # each holder (pid, command, session) or why the inventory failed.
        if state == "busy":
            state_text, transient_busy = busy_detail(path, session_id, hidden_blocks=target.forced)
        else:
            transient_busy = False
            state_text = state_phrase(path, state, session_id, hidden_blocks=target.forced)
        if state != "not-linked":
            # Clean is not idle (operator incident 2026-11-09: a clean worktree
            # whose branch had an OPEN PR under QA was removed, deleting 34
            # tracked files from under it). An open PR is an unliftable refusal
            # at ANY state: an earlier answered ask naming the path was given
            # before that fact was on the table, so it cannot cover it. A
            # running owner or an unknown PR state only withholds the LOW, so
            # the judge sees those facts. ``worktree_activity`` explains both.
            activity = plain_activity or worktree_activity(path, session_id)
            # Keep the observed suffix separate so a failed inventory can
            # qualify activity without rereading the scan or creator ledger.
            facts_suffix = _with_scan_note("", path)
            if own is None:
                facts_suffix = _with_recorded_creators(facts_suffix, path)
            facts = activity.facts() + facts_suffix
            if activity.pr_state == "open":
                return RankedTarget(
                    target,
                    Risk.CRITICAL,
                    f"branch {activity.branch} has open {activity.pr_ref}; "
                    f"finish or close it first ({facts})",
                )
            if barred_cleanup:
                return RankedTarget(
                    target,
                    Risk.HIGH,
                    f"a git repository root; linked worktree state: {state_text}; {facts}; "
                    "protected location; cleanup is not permitted",
                    cleanup_hold=True,
                )
            # Plain removal keeps the branch ref and follows the established
            # ownership/status policy. A checkout with tracked deletions needs
            # a separate verified recovery decision; plain Git cannot remove it.
            if plain_payload and plain_payload.get("tracked_deletions"):
                return _plain_tracked_deletions_hold(
                    target, unstaged_only=plain_payload.get("unstaged_deletions_only", False)
                )
            idle = activity.pr_state == "none" and not activity.owners_running
            # OWN + CLEAN does not need the forge (operator escalation
            # 2026-11-11, session 99c51054bdbd): ``git worktree remove --force``
            # of its own clean tree for MERGED #1858 was refused twice, once
            # because "PR state unknown (gh lookup timed out)" sent it to the
            # judge and the judge then timed out (20 s). What the PR lookup
            # protects is OTHER people's work in the tree (the 2026-11-09
            # incident: a tree under QA); for a tree the ledger proves this
            # session created, with nothing uncommitted and no other running
            # owner, removal loses nothing (the branch ref survives) whatever
            # gh says. A KNOWN open PR still refuses above; only an unknown
            # state is waived, and only here. A dirty own tree, a foreign tree
            # and an unproven path keep the judge, and a judge timeout there
            # stays a refusal.
            own_idle = not activity.owners_running and activity.pr_state in ("none", "unknown")
            if relation == "kin":
                # A sibling's tree never gets #3816's unknown-PR waiver: that
                # waiver rests on the caller having made the tree itself.
                own_idle = own_idle and activity.pr_state == "none"
            busy_hold_eligible = (
                not notes
                and not _finished_route_barred(path, prot)
                and (idle or (own is not None and relation != "kin" and own_idle))
            )
            if state == "busy" and transient_busy and busy_hold_eligible:
                # Deterministically hold an otherwise-eligible compound
                # ``git worktree remove`` while a confirmed live process holds
                # a cwd inside (no open PR, no running owner, no unreadable
                # inventory/hidden pid) without spending a judge call — checked
                # before ignored-entry inventory so ``HOLD_BUSY`` is never
                # shadowed by ``_plain_ignored_hold``.
                return RankedTarget(
                    target,
                    Risk.HIGH,
                    f"a git repository root; linked worktree state: {state_text}; {facts}",
                    cleanup_hold=True,
                    hold_conditions=(HOLD_BUSY,),
                )
            if plain_payload is not None:
                # Own trees (this session, its descendants, or an ancestor that
                # delegated the cleanup: ``owned_record``'s family) may shed
                # regenerable build output; a sibling's ``kin`` tree may not.
                inventory = plain_cleanup_ignored_inventory(
                    path, own_regenerable=own is not None and relation != "kin"
                )
                if (
                    inventory is not None
                    and inventory.unverified_ignored
                    and not inventory.changes
                    and (own is None or relation == "kin")
                ):
                    # FINISHED tree, any creator (operator directive and fleet
                    # census 2026-11-24): regenerable-named build output goes
                    # with a tree proven clean, merged on origin, with no open
                    # PR, running owner or live cwd. Anything off the list
                    # (``.env*``, keys, logs) keeps the hold below.
                    from local_operator.guardrails import provenance as prov

                    merged = plain_cleanup_ignored_inventory(path, merged_regenerable=True)
                    if merged is not None and merged.unverified_ignored == 0:
                        finished = prov.finished_foreign_worktree(
                            path, session_id, activity=activity, ignored_verified=True
                        )
                        if finished.safe:
                            inventory = merged
                            # The legacy state above reads an off-list ignored
                            # name (``out/``, ``_shared-*.mjs``) as ``dirty``;
                            # the proof re-read it with the verified payload
                            # allowance and found it clean (no change, lock,
                            # live cwd or nested repo), so its state stands.
                            state = finished.state
                            transient_busy = False
                            state_text = state_phrase(
                                path, state, session_id, hidden_blocks=target.forced
                            )
                if (
                    inventory is not None
                    and inventory.unverified_ignored
                    and not inventory.changes
                    and activity.pr_state != "open"
                    and not activity.owners_running
                    and state in ("clean", "dirty")
                ):
                    # Plain ``git worktree remove`` (no --force) with zero
                    # tracked/untracked changes, no open PR and no live owner
                    # or cwd holder: allow shedding non-sensitive ignored files
                    # (still holding nested .git repos and sensitive patterns
                    # like .env*, *.pem, *.key, *credentials*.json, *secret*).
                    relaxed = plain_cleanup_ignored_inventory(
                        path,
                        own_regenerable=own is not None and relation != "kin",
                        plain_non_sensitive=True,
                    )
                    if relaxed is not None and relaxed.unverified_ignored == 0:
                        inventory = relaxed
                        if state == "dirty":
                            # Re-verify worktree state with ignored payload
                            # cleared so an unreferenced detached HEAD or
                            # nested repo still stays ``dirty`` (HIGH).
                            state = worktree_state(
                                path,
                                own=own is not None and (relation == "" or not target.forced),
                                session_id=session_id,
                                hidden_blocks=target.forced,
                                ignored_payload_verified=True,
                            )
                            if state == "busy":
                                state_text, transient_busy = busy_detail(
                                    path, session_id, hidden_blocks=target.forced
                                )
                            else:
                                transient_busy = False
                                state_text = state_phrase(
                                    path, state, session_id, hidden_blocks=target.forced
                                )
                if inventory is None or inventory.unverified_ignored:
                    # A failed inventory still needs the observed activity for
                    # review, but an earlier clean reading cannot clear the hold.
                    detail_parts: list[str] = []
                    if own is not None:
                        detail_parts.append(own[0])
                    if state not in ("clean", "dirty"):
                        detail_parts.append(state_text)
                    if inventory is None:
                        facts = activity.facts(inconclusive_inventory=True) + facts_suffix
                    if facts:
                        detail_parts.append(facts)
                    detail = "".join(f"; {part}" for part in detail_parts)
                    if inventory is None:
                        return RankedTarget(
                            target,
                            Risk.HIGH,
                            f"linked worktree state: could not verify ignored files{detail}",
                            cleanup_hold=True,
                            hold_conditions=(HOLD_IGNORED_UNREADABLE,),
                        )
                    # Route remaining sensitive/nested-repo ignored entries to
                    # Risk.HIGH (judge) without ``cleanup_hold=True`` so the
                    # judge/operator can review them normally; keep
                    # ``cleanup_hold=True`` for unreadable/barred/tracked-del.
                    return _plain_ignored_hold(
                        target,
                        inventory.unverified_ignored,
                        inventory.changes,
                        detail=detail,
                        sensitive=inventory.sensitive_ignored,
                        nested_repo=inventory.nested_repo_ignored,
                        unreadable=inventory.unreadable_ignored,
                        classified=True,
                    )
            if state == "busy" and transient_busy and busy_hold_eligible:
                # Re-check after ``plain_payload`` in case a live cwd holder
                # entered between the first ``worktree_state`` call and the
                # post-relaxation re-verification above.
                return RankedTarget(
                    target,
                    Risk.HIGH,
                    f"a git repository root; linked worktree state: {state_text}; {facts}",
                    cleanup_hold=True,
                    hold_conditions=(HOLD_BUSY,),
                )
            if own is not None and own_idle and state == "clean":
                # Nothing uncommitted, nobody else in it, no open PR: the
                # creator removing it loses nothing, ``--force`` or not.
                return RankedTarget(
                    target,
                    Risk.LOW,
                    f"{own[0]}; linked worktree with no uncommitted change ({facts})",
                )
            if own is not None and relation == "" and own_idle and state == "dirty":
                # OWN + DETACHED + DIRTY (operator directive 2026-11-14, field
                # case attr3880-ci on lop-remote-node-2; see
                # ``provenance.own_detached_scratch``): no branch to lose and
                # HEAD kept by a ref, so the uncommitted changes are the
                # creator's own scratch — LOW for ``remove`` with or without
                # ``--force``. A branch, a dangling HEAD or a nested repo
                # returns ``None`` and falls to the judge below.
                from local_operator.guardrails.provenance import own_detached_scratch

                scratch = own_detached_scratch(path) if _scratch_location(path) else None
                if scratch is not None:
                    return RankedTarget(
                        target,
                        Risk.LOW,
                        f"{own[0]}; {scratch}; {_changes_phrase(path)}; {facts}",
                    )
            if own is not None and state == "dirty":
                # A forced removal of an own worktree whose only changes are
                # tracked deletions can be the interrupted cleanup itself. Give
                # it the same narrow proof as the exact route even when the
                # command also deletes finished branches (so the literal-only
                # fast path is unavailable). Ordinary tracked/untracked work
                # still falls through to the judge below.
                if (
                    target.forced
                    and relation != "kin"
                    and not notes
                    and not _finished_route_barred(path, prot)
                ):
                    from local_operator.guardrails import provenance as prov

                    interrupted = prov.worktree_state(
                        path,
                        own=True,
                        session_id=session_id,
                        hidden_blocks=target.forced,
                        interrupted_cleanup=True,
                    )
                    if interrupted == "deletions-only":
                        strict = _exact_linked_cleanup(target, path, prot, session_id, foreign)
                        if strict is not None and strict.risk is Risk.LOW:
                            return strict
                # Real tracked/untracked work in an OWN tree: the judge decides
                # with the ledger row and the exact entries (``build_delete_case``
                # lists both); the reason names them for the agent too.
                return RankedTarget(
                    target,
                    Risk.HIGH,
                    f"{own[0]}; linked worktree state: dirty; {_changes_phrase(path)}"
                    f"{_dangling_phrase(path)}; {facts}",
                )
            if idle and state == "clean" and not target.forced:
                return RankedTarget(target, Risk.LOW, f"a clean linked git worktree ({facts})")
            if (
                own is None
                and idle
                and state == "clean"
                and target.forced
                and not _finished_route_barred(path, prot)
            ):
                # ``--force`` on ANOTHER session's clean tree: LOW only when the
                # finished-worktree predicate proves it merged and unused
                # (operator decision a-891c); otherwise the ordinary ranking
                # below and its foreign-ledger HIGH apply as before.
                finished = _no_ledger_inside(
                    foreign, path, _finished(path, session_id, foreign, activity)
                )
                if finished.safe:
                    _clear_finished(foreign, path, finished)
                    return RankedTarget(
                        target, Risk.LOW, f"a finished, merged linked git worktree ({facts})"
                    )
            if idle and state == "stale-initializing" and target.force_count == 2:
                return RankedTarget(
                    target,
                    Risk.LOW,
                    f"a clean linked git worktree with a stale initializing lock ({facts})",
                )
            if not idle:
                # Straight to the judge, past the ledger-ownership LOW below:
                # someone else is in the tree, or nobody could say whether a
                # PR/MR is open (no GitHub/GitLab remote, gh/glab failed or timed out).
                return RankedTarget(
                    target,
                    Risk.HIGH,
                    f"a git repository root; linked worktree state: {state_text}; {facts}",
                )
            if state not in ("clean", "stale-initializing"):
                # QA round 3 (Q3-OBS): dirty, locked, busy, unknown or timeout
                # with no open PR and no owner used to append a note here and
                # fall through to the ordinary-path LOW below, which drops the
                # notes, so a sibling worktree outside any protected root
                # holding uncommitted work ranked LOW even with ``--force``,
                # which deletes that work. Only a clean tree (or a verified
                # stale initializing lock) can lose nothing; every other state
                # goes to the judge with the state named.
                return RankedTarget(
                    target,
                    Risk.HIGH,
                    "; ".join(
                        [
                            f"a git repository root; linked worktree state: {state_text}; {facts}",
                            *notes,
                        ]
                    ),
                )
            # Clean but forced, or stale-initializing without ``-f -f`` (git
            # refuses that itself): nothing uncommitted to lose, so the ordinary
            # ranking applies, but the state stays in whatever reason it gives.
            worktree_note = f"linked worktree state: {state_text}; {facts}"
            notes.append(worktree_note)
    if barred_cleanup:
        return RankedTarget(
            target, Risk.HIGH, "protected location; cleanup is not permitted", cleanup_hold=True
        )
    scratch_facts: list[str] = []
    if not target.worktree_remove and target.op in ("delete", "move") and not target.selected:
        reached = _reached_worktrees(
            target,
            path,
            prot,
            session_id,
            globstar=globstar,
            through_link=link is None,
            foreign_rows=foreign,
            scratch=scratch_facts,
        )
        if reached is not None:
            return reached
    # Deterministic LOW for regenerable caches, build artifacts and temp children.
    # Runs AFTER CRITICAL, credential_derived and _reached_worktrees (so
    # dirty/open-PR/active linked worktrees are still caught), and BEFORE
    # _high_reason and _foreign_reason so caches/build-output/temp inside foreign
    # worktrees or /tmp always rank LOW.
    if target.op == "delete" and _pattern_matches_regenerable_cache(
        target, ordered, prot, env, globstar=globstar, pure_only=True
    ):
        return RankedTarget(target, Risk.LOW, "regenerable cache or build artifact")
    # Every spelling is ranked, not just the first with a reason: the verdict
    # must not hinge on which spelling is looked at first. The most severe
    # outcome wins (the selecting-find exemption applies only when EVERY
    # spelling that has a reason qualifies for it); the reason text is the
    # first in ``ordered``, i.e. the lexical spelling's when it has one.
    reasons = [
        (spelling, reason)
        for spelling in ordered
        if (reason := _high_reason(spelling, target, prot, link=link is not None)) is not None
    ]
    if reasons:
        reason = reasons[0][1]
        if target.selected and all(
            not any(_under(spelling, st) for st in prot.state_roots) and _is_work_tree(spelling)
            for spelling, _ in reasons
        ):
            # S2-3: a find with a selecting predicate (``-name '*.pyc'``)
            # removes a SUBSET of a working tree — the R6 cleanup shape. It
            # overrides ONLY the working-tree reasons: a repo root, even one
            # at $HOME's top level (``~/<project>``). State-root children,
            # other sessions and non-repo home dirs (``~/Documents``) stay
            # HIGH, because their contents are the data a confused
            # predicate would destroy.
            return RankedTarget(target, Risk.LOW, "find with a selecting predicate")
        owned = _owned_by_session(target, path, prot, session_id)
        # An own linked worktree reached here, literally, by glob, by an
        # ancestor or through a link (``link/``, resolved in
        # ``_reached_worktrees``), already passed its bar (clean, idle, no
        # open PR); a bare ``rm link`` removes only the entry.
        if owned is not None:
            reason, matches, _relation = owned
            if scratch_facts:
                reason = "; ".join([reason, *scratch_facts])
            shown = ""
            if target.pattern is not None:
                shown = ", ".join(matches[:4]) + (
                    f" … and {len(matches) - 4} more" if len(matches) > 4 else ""
                )
            return RankedTarget(target, Risk.LOW, reason, shown)
        rig, rig_why = _finished_rig_reason(
            target, path, reasons, notes, link is not None, session_id
        )
        if rig is not None:
            if foreign is not None:
                # Carried to the agent and journaled (``check``) like the
                # finished-foreign-worktree notice: a LOW resting on facts says so.
                note = (
                    f"Guardrail dangerous-delete: {_safe_realpath(path) or path} removed without "
                    f"review — {rig}."
                )
                if note not in foreign.notices:
                    foreign.notices.append(note)
            return RankedTarget(target, Risk.LOW, rig)
        if rig_why and rig_why not in _RIG_SILENT_WHY:
            # Say why the finished-rig route did not apply, so the judge and
            # the agent see the one fact that kept it (e.g. creator running).
            notes = [*notes, f"not finished work: {rig_why}"]
        # Explicit non-git scratch roots (~/qa-*, ~/workspace/<child>,
        # ~/worktrees/<child>, /Users/Shared/lopqa-*): exempt from
        # _HOME_CHILD_REASON after _owned_by_session and _finished_rig_reason
        # have had first pick, and only when no foreign session owns the dir.
        if (
            target.op == "delete"
            and _pattern_matches_regenerable_cache(
                target, ordered, prot, env, globstar=globstar, pure_only=False
            )
            and _foreign_reason(target, path, foreign, link=link) is None
        ):
            return RankedTarget(target, Risk.LOW, "regenerable cache or build artifact")
        if reason == _HOME_CHILD_REASON:
            # The risk rule excludes regular files, but that doesn't prove a directory.
            # Qualify only the displayed reason, after all decisions using the rule.
            path_reason = "a top-level path in the home directory"
            # A bare move acts on the link even if its referent is missing.
            # Normalization strips the trailing / or /. that implies traversal.
            leaf = os.path.basename(target.raw_path or "")
            move_entry = target.op == "move" and leaf not in ("", ".", "..")
            try:
                mode = os.stat(reasons[0][0], follow_symlinks=not move_entry).st_mode
            except FileNotFoundError:
                reason = f"{path_reason}; target not found at inspection time"
            except (OSError, ValueError):
                reason = path_reason
            else:
                if not stat.S_ISDIR(mode):
                    reason = path_reason
        return RankedTarget(target, Risk.HIGH, "; ".join([reason, *notes]))
    if target.selected:
        return RankedTarget(target, Risk.LOW, "find with a selecting predicate")
    # Distinguish ``mv`` from ``rm``: unresolved, unsafe-destination, symlink-
    # escaping, or clobbering moves outside own scratch/temp are flagged HIGH
    # for System 1 review, while a resolved non-clobbering move of a single
    # non-protected regular file into this session's own scratchpad or within
    # the same repo/worktree ranks LOW (0 model calls).
    if target.op == "move":
        rel = target.move_relation
        if rel is not None and not rel.resolved:
            return RankedTarget(
                target,
                Risk.HIGH,
                "; ".join(["move destination could not be safely resolved", *notes]),
            )
        if rel is not None and rel.landed_path is not None:
            unsafe_dst = _unsafe_move_destination_reason(rel.landed_path, prot)
            if unsafe_dst is not None:
                return RankedTarget(target, Risk.HIGH, "; ".join([unsafe_dst, *notes]))
        clobber_why = _clobbering_move_reason(target, prot, env)
        if clobber_why is not None:
            return RankedTarget(target, Risk.HIGH, "; ".join([clobber_why, *notes]))
        src_real = _safe_realpath(path) or os.path.normpath(path)
        if (
            rel is not None
            and rel.landed_path is not None
            and _move_escaped_via_symlink(rel.destination_path, rel.landed_path, src_real, prot)
        ):
            return RankedTarget(
                target,
                Risk.HIGH,
                "; ".join(
                    ["move destination resolves through a symlink outside scratchpad/repo", *notes]
                ),
            )
        if _is_safe_non_clobbering_move(target, path, prot):
            return RankedTarget(target, Risk.LOW, "non-clobbering move preserving data")
        if _is_dir_entry(path) or (not os.path.islink(path) and os.path.isdir(src_real)):
            src_repo = _enclosing_git_root(src_real)
            landed_real = (
                _resolved_new_path(rel.landed_path)
                if rel is not None and rel.landed_path is not None
                else None
            )
            dst_repo = _enclosing_git_root(landed_real) if landed_real is not None else None
            if (
                src_repo is not None
                and dst_repo != src_repo
                and _owned_by_session(target, path, prot, session_id) is None
            ):
                return RankedTarget(
                    target,
                    Risk.HIGH,
                    "; ".join(
                        [
                            "moving a directory out of a git repository/worktree "
                            "not owned by this session",
                            *notes,
                        ]
                    ),
                )
    foreign_reason = _foreign_reason(target, path, foreign, link=link)
    if (
        foreign_reason is not None
        and link is None
        and foreign_reason.startswith("created by another session (")
        and ", worktree, " in foreign_reason
        and _removed_worktree_remnant(path)
    ):
        # The other session's row records a WORKTREE at exactly this path
        # (no "inside"/"holds" prefix), and Git has already dropped it with
        # every leftover byte in the object store (follow-up 2026-11-24):
        # deleting the folder loses none of that session's work.
        foreign_reason = None
    if foreign_reason is not None:
        # Every LOW below is "nothing here is known to matter"; another
        # session's ledger row says otherwise (``ForeignCreations``). Placed
        # after the selecting-find LOW, which removes a regenerable subset
        # (``-name '*.pyc'``) wherever it runs, and never above any CRITICAL
        # or HIGH return, so this rule only ever raises a rank.
        return RankedTarget(target, Risk.HIGH, "; ".join([foreign_reason, *notes]))
    if worktree_note:
        # Never discard the worktree state the branch above recorded.
        return RankedTarget(target, Risk.LOW, f"ordinary path; {worktree_note}")
    proof = (
        _remnant_proof(path)
        if link is None and target.op in _DESTROYING_OPS and os.path.isdir(path)
        else None
    )
    if proof == PROOF_LOSSLESS:
        # Named, so ``check`` can tell a LOSSLESS LOW from an ordinary one:
        # an unanswered ask about this path protects nothing (see
        # ``REMNANT_REASON``).
        return RankedTarget(target, Risk.LOW, REMNANT_REASON)
    if proof == PROOF_SHED:
        # LOW so an agent clears its own finished junk with no approval, but
        # NOT the lossless reason: ignored bytes were skipped, so a lapsed ask
        # still refuses (see ``REMNANT_SHED_REASON``).
        return RankedTarget(target, Risk.LOW, REMNANT_SHED_REASON)
    return RankedTarget(target, Risk.LOW, "ordinary path")


def _dangling_phrase(path: str) -> str:
    """``; HEAD: … reachable from NO ref …`` for a detached tree no ref keeps, else "".

    WHY (QA Q4, PR #3987): the refusal guidance tells the agent to act on
    "HEAD reachable from no ref" by tagging or branching first, but only the
    judge's brief carried that fact; the deterministic reason the agent sees
    said just ``dirty … (detached HEAD)``. Same wording as the judge's line
    (``check.py``), so both name one fact.
    """
    from local_operator.guardrails.provenance import detached_head

    detached = detached_head(path)
    if detached is None or detached[1] is not None:
        return ""
    return (
        f"; HEAD: detached at {detached[0]}, reachable from NO ref (removal risks losing "
        "local commits kept only by this HEAD: keep them with git tag or git branch first)"
    )


def _with_scan_note(facts: str, path: str) -> str:
    """``facts`` plus the cwd-unreadable processes the scan ignored for ``path``.

    WHY (operator directive 2026-11-14): a process whose cwd this uid may not
    read no longer fails the whole holder scan closed
    (``provenance._unreadable_cwd_evidence``); the judge, the agent and the
    operator still see that it was there and why it did not count.
    """
    from local_operator.guardrails.provenance import cwd_scan_note

    note = cwd_scan_note(path)
    return f"{facts}; {note}" if note else facts


def _scratch_location(path: str) -> bool:
    """May an own detached tree at ``path`` rank as disposable scratch, by WHERE it is?

    WHY (QA Q2, PR #3987): the operator's waiver covers the place agents put
    throwaway trees — under the repository's own ``.worktrees/`` directory
    (``<main checkout>/.worktrees/...``). An own detached tree anywhere else
    (``~/outside-wt``) keeps the ordinary ranking: its location says nothing
    about it being scratch, so its uncommitted changes go to the judge.

    A session scratchpad is the brief's other location, but no tree there
    reaches this check: ``_owned_by_session`` refuses every path under a
    state root (another session's files), so the ledger never vouches for a
    scratchpad tree and it stays HIGH (unchanged from base). Widening that
    bar is a separate, security-relevant change, not this waiver's.

    Lexical on the realpath; an unreadable ``.git`` answers ``False`` (fail
    closed to the base rank).
    """
    from local_operator.guardrails import provenance as prov

    real = _safe_realpath(path)
    if real is None:
        return False
    common = prov._common_dir(real)
    if not common or os.path.basename(common.rstrip(os.sep)) != ".git":
        return False  # a bare common dir has no main checkout to hold ``.worktrees/``
    parent_real = _safe_realpath(os.path.dirname(common.rstrip(os.sep)))
    if parent_real is None:
        return False
    holder = os.path.join(parent_real, ".worktrees")
    return real.startswith(holder + os.sep)


def _changes_phrase(path: str) -> str:
    from local_operator.guardrails.provenance import describe_changes

    return describe_changes(path)


#: Foreign worktrees whose state, PR and owner a reason spells out in full
#: (one PR lookup each, ~1.3–1.8 s measured for ``worktree_activity``); the
#: rest are counted. States are read for up to ``_MAX_FOREIGN_STATES`` (one
#: ``git status`` each) so trees holding work are the ones shown, not
#: whichever sort first. Both bounds only shape the brief: the rank is HIGH
#: for any foreign tree regardless.
_MAX_FOREIGN_SHOWN = 4
_MAX_FOREIGN_STATES = 16
#: Bounds on the per-tree lookups (``git status`` plus one ``gh``/``glab``
#: PR lookup each) of one reaching delete (MINOR-5, PR #3802: own trees ran
#: them serially and uncapped, ~2 s each). CHOICE: a small thread pool —
#: the lookups are subprocess waits, not CPU — plus a count cap and ONE
#: deadline for the whole set, all failing closed:
#:
#: - more than ``_MAX_OWN_CHECKED`` own trees: the rest are "not checked",
#:   HIGH (the judge decides; one delete of 16+ of your own trees is rare);
#: - a lookup unfinished at the deadline: "not checked in time", HIGH.
#:
#: The deadline is one tree's own worst case (``_WORKTREE_STATUS_TIMEOUT_S``
#: + ``_GH_TIMEOUT_S``, both measured bounds in provenance), and it is ONE
#: deadline per classification, shared by the own-tree/foreign-state round
#: and the later foreign-activity round (R2-MINOR-2, PR #3802: each had its
#: own, so a delete reaching both waited up to ~2×), so a glob over N trees
#: never waits longer than a literal delete of ONE may. Workers: 4
#: keeps 16 trees at ~4 lookup rounds (~8 s at the measured 1.3–1.8 s per
#: ``gh``) without fanning out more ``gh`` processes than a laptop shrugs off.
_MAX_OWN_CHECKED = 16
_REACH_LOOKUP_WORKERS = 4
_REACH_LOOKUP_BUDGET_S = 68.0
#: A reach scan past its entry budget (``provenance._REACH_MAX_ENTRIES``).
REACH_TOO_WIDE = "too many entries to rule out a linked worktree under it"


def _bounded_lookups(jobs: dict[str, Any], deadline: float) -> dict[str, Any]:
    """Run ``jobs`` (key → zero-arg callable) on the pool under one deadline.

    ``deadline`` is a ``time.monotonic()`` instant, shared by every round of
    one classification. Keys whose call raised or did not finish by it are
    ABSENT from the result: every caller treats absent as unknown → HIGH. An
    unfinished thread is abandoned, not joined — each lookup carries its own
    subprocess timeout, so it ends on its own.
    """
    import concurrent.futures as cf

    if not jobs:
        return {}
    pool = cf.ThreadPoolExecutor(
        max_workers=min(_REACH_LOOKUP_WORKERS, len(jobs)), thread_name_prefix="lop-reach"
    )
    try:
        # The forge auth of this guard call reaches the pool threads (field
        # report 2026-11-17: ``worktree_activity``'s ``gh`` must see the
        # session's GH_TOKEN, and a pool does not copy context variables).
        from local_operator.guardrails.provenance import bind_forge_auth

        futures = {pool.submit(bind_forge_auth(fn)): key for key, fn in jobs.items()}
        done, _ = cf.wait(futures, timeout=max(0.0, deadline - time.monotonic()))
        results: dict[str, Any] = {}
        for fut in done:
            try:
                results[futures[fut]] = fut.result()
            except Exception:  # noqa: BLE001 — a failed lookup is unknown → HIGH
                continue
        return results
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _reached_worktrees(
    target: Target,
    path: str,
    prot: _Protected,
    session_id: str,
    *,
    globstar: bool = False,
    through_link: bool = False,
    foreign_rows: ForeignCreations | None = None,
    scratch: list[str] | None = None,
) -> RankedTarget | None:
    """Rank a delete by the linked worktrees it reaches, or ``None`` if it reaches none.

    ``scratch`` collects the fact phrase of each own detached scratch tree
    let through (``provenance.own_detached_scratch``), for the LOW reason.

    WHY (security review of PR #3800): a linked worktree is ranked as one
    however the delete reaches it — its literal path, a glob match
    (``rm -rf <repo>/.worktrees/*``, or a loop over one) or an ancestor
    (``rm -rf <repo>/.worktrees``). Before, only a literal path met the
    repo-root test, so an unrelated session's glob ranked LOW and deleted
    another session's uncommitted work unjudged.

    - A tree this session's ledger does NOT record (``_owned_by_session``'s
      bar) is HIGH: only the judge can weigh history evidence or an operator
      answer, and it sees the tree's state, branch, PR, running owner and
      recorded creator in the reason (``build_delete_case`` passes it on).
    - An OWN tree is held to ``git worktree remove``'s bar (review M1): an
      open PR/MR is CRITICAL; any state but clean (dirty, locked, busy,
      unknown) or another running session in it is HIGH. An unknown PR
      state alone does not hold a clean own tree (#3816's waiver). Only own,
      clean and idle trees fall through to the ordinary ranking — the ledger
      LOW for a literal path, ``ordinary path`` for a container.

    Cost (MINOR-4/5, PR #3802): a glob is expanded with the SAME bounded walk
    the evidence check uses (``_expand_glob``; past it, HIGH
    ``GLOB_TOO_WIDE``), the reach scan has one entry budget per call (past
    it, HIGH ``REACH_TOO_WIDE``), and the per-tree lookups run under
    ``_bounded_lookups``.
    """
    from local_operator.guardrails import provenance as prov

    candidates: list[str] = []
    scan = path
    if target.pattern is not None:
        matches = _expand_glob(target.pattern, globstar=globstar)
        if matches is None:
            # Fail closed here, not by trusting the evidence check to say the
            # same (it does, over the same walk; the (path, risk) dedup keeps one row).
            return RankedTarget(target, Risk.HIGH, GLOB_TOO_WIDE)
        # Only a match with a link on the way needs ``realpath`` (~8 lstats
        # each; it dominated a 1258-match ``.pnpm/*``): the rest are real
        # already, as ``_glob_matches_evidence`` relies on too.
        # A match that IS a symlink is dropped, as ``linked_worktrees_reached``
        # drops one: ``rm -rf`` removes the link, not what it points at.
        candidates = [
            (_safe_realpath(m) or m) if linked else m
            for m, linked in matches
            if not (linked and os.path.islink(m))
        ]
        roots = prov.linked_worktrees_reached(candidates, resolved=True)
    else:
        if through_link and os.path.islink(path):
            # MAJOR-1 (restack of #3802): ``path`` is slash-stripped, so for
            # ``rm -rf link/`` it names the LINK, which
            # ``linked_worktrees_reached`` skips ("removes the link, not what
            # it points at") — yet ``link_entry`` returned None precisely
            # because this delete goes THROUGH the link (on macOS ``rm -rf
            # l/`` deletes the pointee). Scan the pointee, or an own dirty
            # or unrecorded tree behind the link fell to the ledger LOW
            # where #3800 ranks it HIGH. A bare ``rm link`` has a
            # ``link_entry`` and never gets here (only the entry goes).
            scan = _safe_realpath(path) or path
        roots = prov.linked_worktrees_reached([scan])
    if roots is None:
        return RankedTarget(target, Risk.HIGH, REACH_TOO_WIDE)
    if not roots:
        return None
    if target.op == "delete" and not (target.credential_derived or target.credential_value):
        from local_operator.guardrails.removals import reached_worktrees

        reached_worktrees(roots)
    foreign: list[str] = []
    own: list[str] = []
    # Roots only an ANCESTOR's row vouches for: still own (``owned_record``),
    # but ``rm -rf`` deletes their ignored files too, and an ignored ``.env``
    # the caller never made is not known to be reproducible, so their state
    # is read with the non-own ignored rule. A sibling's row never applies
    # here (``kin`` is for non-forced ``git worktree remove`` only).
    inherited: set[str] = set()
    for root in roots:
        record = (
            prov.owned_record(root, session_id)
            if session_id and not any(_under(root, st) for st in prot.state_roots)
            else None
        )
        (own if record is not None else foreign).append(root)
        if record is not None and record.relation:
            inherited.add(root)
    checked, unchecked = own[:_MAX_OWN_CHECKED], own[_MAX_OWN_CHECKED:]
    jobs: dict[str, Any] = {}
    for root in checked:
        # A reached tree is deleted by ``rm -rf``-style targets: strict on
        # hidden pids for the not-own (inherited) case (review M1, PR #4161).
        jobs[f"state:{root}"] = lambda r=root: prov.worktree_state(
            r, own=r not in inherited, session_id=session_id, hidden_blocks=True
        )
        jobs[f"activity:{root}"] = lambda r=root: prov.worktree_activity(r, session_id)
    for root in foreign[:_MAX_FOREIGN_STATES]:
        # The finished-worktree predicate (item A) reads the same state plus
        # the facts that can clear a foreign tree; one lookup, memoised.
        jobs[f"fstate:{root}"] = lambda r=root: _finished(r, session_id, foreign_rows)
    deadline = time.monotonic() + _REACH_LOOKUP_BUDGET_S
    looked = _bounded_lookups(jobs, deadline)
    held: list[str] = []
    for root in checked:
        state = looked.get(f"state:{root}")
        activity = looked.get(f"activity:{root}")
        if state is None or activity is None:
            held.append(f"{root}: created by this session; not checked in time (state unknown)")
            continue
        facts = _with_scan_note(activity.facts(), root)
        if activity.pr_state == "open":
            return RankedTarget(
                target,
                Risk.CRITICAL,
                f"{root}: branch {activity.branch} has open {activity.pr_ref}; "
                f"finish or close it first ({facts})",
            )
        # An unknown PR state does not hold an OWN clean tree (#3816, operator
        # escalation 2026-11-11): removal keeps the branch, so nothing is lost
        # whatever the forge says — the same waiver ``git worktree remove``
        # gets in ``_rank``. Only own trees reach this loop; a foreign tree
        # stays HIGH below, and a dirty/locked/busy own tree stays held.
        idle = activity.pr_state in ("none", "unknown") and not activity.owners_running
        # Strictly ``clean``: a stale ``initializing`` lock is LOW only for
        # ``git worktree remove -f -f``, which says so; ``rm -rf`` goes to the judge.
        if (
            state == "dirty"
            and root not in inherited
            and idle
            and _scratch_location(root)
            and (phrase := prov.own_detached_scratch(root)) is not None
        ):
            # ``rm -rf`` of an own detached dirty tree: the same waiver ``git
            # worktree remove`` gets in ``_rank`` (operator directive
            # 2026-11-14, field case attr3880-ci). Not held, so the ordinary
            # ranking below gives the ledger LOW — for a literal path, or a
            # glob reaching only own trees (review n1, PR #3987: consistent
            # with ledger LOW elsewhere; a foreign match still holds). The
            # detached/kept-by fact rides into that reason (review n2).
            if scratch is not None:
                scratch.append(f"{root}: {phrase}")
            continue
        if state != "clean" or not idle:
            changes = (
                f"; {prov.describe_changes(root)}{_dangling_phrase(root)}"
                if state == "dirty"
                else ""
            )
            state_text = prov.state_phrase(root, state, session_id, hidden_blocks=True)
            held.append(
                f"{root}: created by this session; linked worktree state: "
                f"{state_text}{changes}; {facts}"
            )
    if unchecked:
        held.append(
            f"… and {len(unchecked)} more linked worktrees created by this session, "
            f"not checked (over {_MAX_OWN_CHECKED})"
        )
    if not foreign and not held:
        return None
    finished = {
        root: (_no_ledger_inside(foreign_rows, root, f) if f is not None else None)
        for root in foreign[:_MAX_FOREIGN_STATES]
        for f in [looked.get(f"fstate:{root}")]
    }
    proven = {root: f for root, f in finished.items() if f is not None and f.safe}
    if (
        not held
        and len(foreign) <= _MAX_FOREIGN_STATES
        and len(proven) == len(foreign)
        and not any(_finished_route_barred(root, prot) for root in foreign)
    ):
        # Every foreign tree reached is a finished, merged, idle one (item A):
        # that objection is settled, and ONLY that one. A delete of exactly
        # those roots (the tree itself, or a glob matching only proven roots)
        # is LOW; an enclosing delete continues to the ordinary ranking, so
        # parent data, other sessions' rows and protected names still count.
        for root in foreign:
            _clear_finished(foreign_rows, root, proven[root])
        exact = set(candidates) if target.pattern is not None else {_safe_realpath(scan) or scan}
        if exact and exact <= set(roots):
            return RankedTarget(target, Risk.LOW, "finished, merged linked git worktrees")
        return None
    parts = list(held)
    states = {
        root: (f.state if (f := finished.get(root)) is not None else "unknown")
        for root in foreign[:_MAX_FOREIGN_STATES]
    }
    # Work at risk first: a dirty/locked/busy tree is what the judge must see.
    foreign.sort(key=lambda r: states.get(r, "not read") == "clean")
    shown = foreign[:_MAX_FOREIGN_SHOWN]
    known = {
        root: f.activity for root in shown if (f := finished.get(root)) and f.activity is not None
    }
    activities = known | _bounded_lookups(
        {
            root: (lambda r=root: prov.worktree_activity(r, session_id))
            for root in shown
            if root not in known
        },
        deadline,
    )
    for root in shown:
        state = states.get(root, "not read")
        changes = f"; {prov.describe_changes(root)}" if state == "dirty" else ""
        creators = prov.recorded_creators(root)
        if session_id and session_id in creators:
            # Its own row, refused by ``owned_record``'s stricter bar (a
            # nested repository, another session's row inside): never "not
            # created by this session" (QA Q1, PR #3802).
            who = "recorded as created by this session, but not provably its own"
        elif creators:
            who = "not created by this session (recorded creator: " + ", ".join(creators) + ")"
        else:
            who = "not created by this session (not in the ledger)"
        activity = activities.get(root)
        facts = activity.facts() if activity is not None else "PR state unknown (lookup timed out)"
        state_text = prov.state_phrase(root, state, session_id, hidden_blocks=True)
        parts.append(f"{root}: {who}; linked worktree state: {state_text}{changes}; {facts}")
    if len(foreign) > _MAX_FOREIGN_SHOWN:
        parts.append(f"… and {len(foreign) - _MAX_FOREIGN_SHOWN} more foreign linked worktrees")
    head = f"deletes {len(roots)} linked worktree{'s' if len(roots) != 1 else ''}"
    return RankedTarget(target, Risk.HIGH, f"{head}: " + " | ".join(parts))


#: Finished-rig refusals not worth a note: the route never applied (no ledger
#: row is the ordinary case for the operator's own ``$HOME`` directories).
_RIG_SILENT_WHY = frozenset({"no creation ledger row for this directory", "not a directory"})
#: The one ``_high_reason`` the finished-rig route may settle.
_HOME_CHILD_REASON = "a top-level directory of the home directory"


def _finished_rig_reason(
    target: Target,
    path: str,
    reasons: list[tuple[str, str]],
    notes: list[str],
    through_link: bool,
    session_id: str,
) -> tuple[str | None, str]:
    """``(LOW reason, "")`` for deleting a finished ``$HOME`` rig, else ``(None, why)``.

    ``why`` is "" when the route does not apply at all (wrong shape).

    WHY (node-2 census 2026-11-15; operator, ask a-798d): see
    ``provenance.finished_rig``. Narrow by construction: only a literal
    ``rm``-style delete (no glob, no selecting ``find``, no link entry, no
    unresolved notes) whose EVERY spelling's only objection is "a top-level
    directory of the home directory". Anything CRITICAL (``$HOME`` itself,
    the state root, secrets, the install layout, credential-derived or opaque
    targets) returned earlier in ``_rank``; a repository root ranks on its own
    reason and never reaches here; linked worktrees inside were ranked by
    ``_reached_worktrees`` before this, so an unfinished one already held.
    """
    if (
        target.op != "delete"
        or target.pattern is not None
        or target.selected
        or target.worktree_remove
        or through_link
        or notes
        or target.credential_derived
        or target.opaque
        or not session_id
    ):
        return None, ""
    if any(r != _HOME_CHILD_REASON for _, r in reasons):
        return None, ""
    from local_operator.guardrails import provenance as prov

    return prov.finished_rig(path, session_id)


#: A bare word the literal-cleanup parser accepts without quoting: nothing in
#: it can expand, split or glob.
_LITERAL_BARE = re.compile(r"[a-zA-Z0-9_./-]+")
#: The shared scanner is a resolver, not a proof of shell syntax: it accepts
#: more quoting forms and can skip redirections. Require the raw segment to
#: consist only of ordinary shell words before reading their decoded parts.
#: Horizontal ASCII whitespace alone separates words; quoted spaces stay data.
_LITERAL_RAW_WORD = r"""(?:[A-Za-z0-9_./-]|'[^'\r\n]*'|"(?:[^"\\\r\n]|\\[^\r\n])*"|\\[ -~])+"""
_LITERAL_WORDS = re.compile(rf"{_LITERAL_RAW_WORD}(?:[ \t]+{_LITERAL_RAW_WORD})*")
#: Separators between literal ``git worktree remove`` invocations. A pipe, a
#: background ``&`` or ``||`` is not a plain sequence of the same command.
_LITERAL_SEPARATORS = ("&&", ";", "\n", "")
#: Only ordinary lowercase loop identifiers: Bash-maintained variables such
#: as RANDOM do not necessarily expand to the literal assigned by the loop.
_LITERAL_FOR = re.compile(r"for[ \t]+([a-z][a-z0-9_]*)[ \t]+in[ \t]++(.+)")
_LITERAL_LOOP_SEPARATORS = (";", "\n")


def _literal_remove_path(
    segment: str, var: tuple[str, str] | None = None, *, cwd: str | None = None
) -> str | None:
    """The one exact path a literal ``git [-C <abs>] worktree remove [-f] [--] <path>``
    segment names, or ``None`` for any other shape.

    ``var`` is a loop variable and its value for one iteration: only that exact
    double-quoted ``$name``/``${name}`` reference is substituted, nothing else
    bash expands. An unquoted reference does not prove one operand: even a
    literal list value can undergo field splitting and pathname expansion.
    """
    segment = hostpath.prose(segment)
    if not _LITERAL_WORDS.fullmatch(segment):
        return None
    words, redirects = scan(segment)
    if redirects:
        return None
    refs = ("$" + var[0], "${" + var[0] + "}") if var is not None else ()
    argv = []
    for word in words:
        if word.broken:
            return None
        pieces = []
        for part in word.parts:
            if part.kind in ("sq", "dq") or (
                part.kind == "bare" and _LITERAL_BARE.fullmatch(part.text)
            ):
                pieces.append(part.text)
            elif var is not None and part.kind == "pdq" and part.text in refs:
                pieces.append(var[1])
            else:
                return None
        arg = "".join(pieces)
        if not arg or any(ord(ch) < 32 or ch == "\x7f" for ch in arg):
            return None
        argv.append(arg)
    if not argv or argv.pop(0) != "git":
        return None
    if argv[:1] == ["-C"]:
        if len(argv) < 2 or not os.path.isabs(argv[1]):
            return None
        cwd = argv[1] if cwd is not None else None
        del argv[:2]
    if argv[:2] != ["worktree", "remove"]:
        return None
    del argv[:2]
    forced = bool(argv and argv[0] in ("-f", "--force"))
    if forced:
        del argv[0]
    if argv[:1] == ["--"]:
        del argv[0]
    # ``git worktree remove`` takes exactly one worktree per invocation.
    if len(argv) != 1:
        return None
    raw = hostpath.internal(argv[0])
    if not os.path.isabs(raw):
        # Only the plain proof admits a repo-relative operand. Preserve the
        # existing absolute-only meaning of exact forced cleanup.
        if forced or not cwd or not os.path.isabs(cwd):
            return None
        if not raw.startswith(".worktrees/") or raw.count("/") != 1:
            return None
        raw = os.path.join(cwd, raw)
    return raw if raw == os.path.normpath(raw) == _safe_realpath(raw) else None


def _literal_remove_paths(command: str, *, cwd: str | None = None) -> list[str] | None:
    """Every path of a call made ONLY of literal ``git worktree remove`` invocations.

    Three shapes: one invocation; a ``&&``/``;``/newline chain of them; one
    ``for n in <literal words>; do <one invocation using "$n">; done`` loop. Any
    other program in the call (a ``cd``, an ``echo >``, a pipe) returns
    ``None``: something else running in the same call could change a tree
    between the check and the removal, which is why the allowance was for one
    literal command in the first place.
    """
    text = hostpath.prose(command.strip(" \t\n"))
    parsed = lex(text)
    if parsed.open or not parsed.segments:
        return None
    segments = parsed.segments
    if segments[-1][2] == "&&" or any(
        piped or op not in _LITERAL_SEPARATORS for _, piped, op in segments
    ):
        return None
    # lex drops comments and some operators. Account for every raw segment
    # byte and each separator, allowing only shell whitespace in the gaps.
    # Normalizing whitespace inside the segment would also normalize operands.
    offset = 0
    for segment, _, op in segments:
        while offset < len(text) and text[offset] in " \t\n":
            offset += 1
        if not text.startswith(segment, offset):
            return None
        offset += len(segment)
        while offset < len(text) and text[offset] in " \t":
            offset += 1
        if not text.startswith(op, offset):
            return None
        offset += len(op)
    if offset != len(text):
        return None
    head = _LITERAL_FOR.fullmatch(segments[0][0])
    if head is None:
        paths = [_literal_remove_path(seg, cwd=cwd) for seg, _, _ in segments]
        return None if any(p is None for p in paths) else [p for p in paths if p]
    # A loop is not a chain: its header, optional standalone ``do`` and
    # single body must have shell loop delimiters, not conditional operators.
    if any(op not in _LITERAL_LOOP_SEPARATORS for _, _, op in segments[:-1]):
        return None
    rest = [seg for seg, _, _ in segments[1:]]
    if rest[:1] == ["do"] and segments[1][2] == "\n":
        rest = rest[1:]
    elif rest and rest[0].startswith(("do ", "do\t")):
        rest = [rest[0][3:].lstrip(" \t"), *rest[1:]]
    else:
        return None
    if len(rest) != 2 or rest[1] != "done":
        return None
    name, listed = head.group(1), head.group(2)
    if not _LITERAL_WORDS.fullmatch(listed):
        return None
    values = []
    words, redirects = scan(listed)
    if redirects or not words:
        return None
    for word in words:
        # Only words that cannot glob, split or expand: a ``*``, ``~`` or
        # ``$VAR`` in the list keeps the ordinary ranking for the whole call.
        if word.broken or not all(
            p.kind in ("sq", "dq") or (p.kind == "bare" and _LITERAL_BARE.fullmatch(p.text))
            for p in word.parts
        ):
            return None
        value = "".join(p.text for p in word.parts)
        if not value or any(ord(ch) < 32 or ch == "\x7f" for ch in value):
            return None
        values.append(value)
    paths = [_literal_remove_path(rest[0], (name, v), cwd=cwd) for v in values]
    return None if any(p is None for p in paths) else [p for p in paths if p]


def _literal_worktree_remove(
    command: str, targets: Sequence[Target], cwd: str | None = None
) -> frozenset[str]:
    """Targets of a literal ``git worktree remove`` call that may take the exact route.

    The allowance is for literal invocations, not a shell program. Field case
    (guard 0.113.3): it used to require exactly ONE target, so a loop or chain
    removing nine finished worktrees sent every forced target to the ordinary
    ranking (HIGH for a deletions-only tree) and the judge saw an empty
    eligibility list — one ineligible tree sank all nine. Now each path a
    literal invocation names is judged on its own by ``_exact_linked_cleanup``,
    exactly as it is alone; per-path rules are unchanged. Anything the
    resolver cannot pin (glob, ``$VAR`` from outside, ``..``) returns empty
    for the whole call, and CRITICAL ranking runs before this route anyway.
    """
    paths = _literal_remove_paths(command, cwd=cwd)
    if not paths or not targets:
        return frozenset()
    for target in targets:
        if (
            not target.worktree_remove
            or not target.path
            or target.landings
            or target.empty
            or target.pattern
            or target.opaque
            or target.climbs
            or target.unpinned
        ):
            return frozenset()
    # The resolver's targets and the literal reading must name the same set:
    # a disagreement means one of the two misread the call.
    if {t.path for t in targets} != set(paths):
        return frozenset()
    return frozenset(paths)


def _with_recorded_creators(facts: str, path: str) -> str:
    from local_operator.guardrails.provenance import recorded_creators

    # Display only: show whom to hand an unfamiliar checkout back to. This
    # lookup is not the strict owner/registry proof.
    creators = recorded_creators(path)
    return facts + "; recorded creator: " + ", ".join(creators) if creators else facts


def _sensitive_name_fact(path: str | None, roots: int | None = None) -> str:
    from local_operator.guardrails import provenance as prov

    # Inventory counts Git status roots, not individual files. The exact walk
    # stops on a hit and has no count unless the advisory covers the whole tree.
    helm = prov.helm_template_name_roots(path) if path else 0
    if roots is None:
        if not helm:
            return "a sensitive ignored payload name match (contents not verified)"
        roots = helm
    fact = f"{roots} ignored {'root' if roots == 1 else 'roots'} with sensitive-name matches"
    if helm == roots:
        fact += (
            " (*secret* YAML names only; likely Helm chart templates or values; "
            "empty auxiliary directories beside the charts)"
        )
    return fact + "; contents not verified"


def _plain_ignored_hold(
    target: Target,
    ignored: int,
    changes: int,
    *,
    detail: str = "",
    sensitive: int = 0,
    nested_repo: int = 0,
    unreadable: int = 0,
    classified: bool = False,
) -> RankedTarget:
    reason = (
        f"{ignored} ignored {'entry' if ignored == 1 else 'entries'} the guard "
        "cannot prove regenerable"
    )
    # Surface structural risk counts (without leaking filenames or contents) so
    # System 1 and operators can distinguish harmless non-sensitive build/cache
    # entries from sensitive files, nested repositories, or unverified walks.
    flags: list[str] = []
    if sensitive:
        path = None if changes or nested_repo or unreadable else target.path
        flags.append(_sensitive_name_fact(path, sensitive))
    if nested_repo:
        flags.append(
            f"includes {nested_repo} nested git "
            f"{'repository' if nested_repo == 1 else 'repositories'}"
        )
    if unreadable:
        flags.append(
            f"includes {unreadable} unreadable or oversized "
            f"{'entry' if unreadable == 1 else 'entries'} that could not be verified"
        )
    if flags:
        reason += f" ({'; '.join(flags)})"
    elif classified:
        reason += " (non-sensitive ignored entries; no sensitive files or nested repos detected)"
    conditions: tuple[str, ...] = (HOLD_IGNORED_UNVERIFIED,)
    if changes:
        reason += f"; {changes} tracked or untracked {'change' if changes == 1 else 'changes'}"
        conditions += (HOLD_CHANGES,)
    return RankedTarget(
        target, Risk.HIGH, f"linked worktree state: {reason}{detail}", hold_conditions=conditions
    )


def _plain_tracked_deletions_hold(target: Target, *, unstaged_only: bool) -> RankedTarget:
    return RankedTarget(
        target,
        Risk.HIGH,
        "linked worktree state: tracked deletions remain; plain Git refuses a dirty checkout",
        cleanup_hold=True,
        hold_conditions=(HOLD_TRACKED_DELETIONS,) if unstaged_only else (HOLD_CHANGES,),
    )


def _cleanup_git_env_known(env: Mapping[str, str]) -> bool:
    # The probes don't inherit Git routing/config overrides. Their results
    # cannot vouch for an invocation that can use another repo, index or config.
    return not any(
        key.startswith("GIT_")
        and key
        not in {
            "GIT_TERMINAL_PROMPT",
            "GIT_ASKPASS",
            "GIT_OPTIONAL_LOCKS",
            "GIT_PAGER",
            "GIT_EDITOR",
        }
        for key in env
    )


def _exact_plain_cleanup(
    target: Target,
    path: str,
    prot: _Protected,
    session_id: str,
    env: Mapping[str, str],
    single_literal_cleanup: bool,
) -> RankedTarget | WorktreeActivity | None:
    """Rank exact plain cleanup, or pass its forge observation to legacy ranking."""
    from local_operator.guardrails import provenance as prov

    container = os.path.dirname(path)
    root = os.path.dirname(container)
    if (
        os.path.basename(container) != ".worktrees"
        # This shortcut pins an invocation from the primary checkout. A
        # subdirectory or another linked checkout keeps the legacy policy.
        or target.worktree_cwd != root
        or _finished_route_barred(path, prot)
        or not _cleanup_git_env_known(env)
    ):
        return None
    from functools import cache

    @cache
    def owned() -> tuple[str, list[str], str] | None:
        # No ledger row is required. Only the creator's own family, not kin,
        # can supply the existing ignored-payload / unknown-forge exception.
        return _owned_by_session(target, path, prot, session_id)

    state, activity = prov.registered_plain_worktree(
        path, root, session_id, own=lambda: owned() is not None
    )
    facts_suffix = _with_scan_note("", path) if activity is not None else ""
    if activity is not None and activity.pr_state == "open":
        return RankedTarget(
            target,
            Risk.CRITICAL,
            f"branch {activity.branch} has open {activity.pr_ref}; "
            f"finish or close it first ({activity.facts()}{facts_suffix})",
            registered_open_worktree=path if single_literal_cleanup else None,
        )
    if state == "open PR/MR could not be ruled out":
        # A durable ref alone does not establish that a PR is closed. Keep
        # legacy merge-proof ranking without repeating the same forge lookup.
        return activity
    if state in ("tracked deletions remain", "unstaged tracked deletions only"):
        return _plain_tracked_deletions_hold(
            target, unstaged_only=state == "unstaged tracked deletions only"
        )
    ownership = owned() or _owned_by_session(target, path, prot, session_id, kin=True)
    if ownership is None and activity is not None:
        facts_suffix = _with_recorded_creators(facts_suffix, path)
    facts = activity.facts() + facts_suffix if activity is not None else ""
    if state == "clean":
        lineage = f"; {ownership[0]}" if ownership is not None else ""
        return RankedTarget(target, Risk.LOW, f"a clean linked git worktree ({facts}{lineage})")
    owner_note = f"{ownership[0]}; " if ownership is not None else ""
    detail = f"; {facts}" if facts else ""
    if state == "dirty":
        # Plain Git refuses tracked/untracked changes, but an ordinary delete
        # approval must not erase a separate ignored-payload hold. Inventory
        # only the already-rejected dirty path, never the direct clean LOW.
        inventory = prov.plain_cleanup_ignored_inventory(path, own_regenerable=owned() is not None)
        if activity is not None and (inventory is None or not inventory.changes):
            detail = f"; {activity.facts(inconclusive_inventory=True)}{facts_suffix}"
        hold_detail = (f"; {ownership[0]}" if ownership is not None else "") + detail
        if inventory is None:
            return RankedTarget(
                target,
                Risk.HIGH,
                f"linked worktree state: could not verify ignored files{hold_detail}",
                cleanup_hold=True,
                hold_conditions=(HOLD_IGNORED_UNREADABLE,),
            )
        if not inventory.changes:
            return RankedTarget(
                target,
                Risk.HIGH,
                f"linked worktree state: Git cleanliness changed during verification{hold_detail}",
                cleanup_hold=True,
            )
        if inventory.unverified_ignored:
            return _plain_ignored_hold(
                target,
                inventory.unverified_ignored,
                inventory.changes,
                detail=hold_detail,
                sensitive=inventory.sensitive_ignored,
                nested_repo=inventory.nested_repo_ignored,
                unreadable=inventory.unreadable_ignored,
                classified=True,
            )
    if state in ("sensitive ignored payload", prov.PYTHON_CACHE_NAME_FACT):
        # A cache-shaped name explains the match, not the file contents.
        # Keep the same ignored-entry review regardless of that distinction.
        fact = _sensitive_name_fact(path) if state == "sensitive ignored payload" else state
        return RankedTarget(
            target,
            Risk.HIGH,
            f"{owner_note}linked worktree state: ignored entries include {fact}{detail}",
            hold_conditions=(HOLD_IGNORED_UNVERIFIED,),
        )
    review = state.startswith("dirty") or state == "unverified local payload"
    hold_conditions: tuple[str, ...] = ()
    if state == "busy":
        if activity is not None and activity.owners_running:
            # ``registered_plain_worktree`` returns ``"busy"`` for running
            # owners even when no cwd sits inside; keep this hold FINAL and
            # avoid claiming "the holder exited before it could be named".
            phrase, _ = prov.busy_detail(path, session_id)
            state = (
                "another session still holds it"
                if phrase == "busy: the holder exited before it could be named"
                else phrase
            )
        else:
            phrase, transient_busy = prov.busy_detail(path, session_id)
            state = phrase
            if transient_busy:
                hold_conditions = (HOLD_BUSY,)
    changes = f"; {_changes_phrase(path)}" if state == "dirty" and ownership is not None else ""
    return RankedTarget(
        target,
        Risk.HIGH,
        f"{owner_note}linked worktree state: {state}{changes}{detail}",
        cleanup_hold=not review,
        hold_conditions=hold_conditions,
    )


#: Appended to the dirty ``--force`` hold when no ledger row records the tree.
UNRECORDED_ADD_HINT = (
    " No `git worktree add` by this session is on record for this tree (was it run by "
    "a script, `make` or another program?). Plain `git -C <repo> worktree remove "
    "<exact path>` is checked separately; write future `git worktree add <path>` calls "
    "in your own command text."
)


def _unrecorded_add_hint(path: str) -> str:
    """The dirty ``--force`` hold's hint when nothing records this tree's creation.

    WHY (2026-12-16, guard 0.126.5): a ``git worktree add`` run by a child
    process (a script, a ``make`` target) is never recorded (one written in
    the call text is, even after ``cd x &&`` or in ``bash -c``), and the architect
    ruled out attributing it later: nothing tells this session's registration
    from a concurrent peer's. So the agent cannot learn why its "own" tree is
    held; say so, and point at the literal-call rule (guardrails guide).
    Display only: it changes no rank or hold. Any row at this exact path, by
    anyone, suppresses it; an unreadable ledger reads as no row (a hint only).
    """
    from local_operator.guardrails import provenance as prov

    if prov.worktree_creators(path, strict=False) or prov.recorded_creators(path):
        return ""
    return UNRECORDED_ADD_HINT


def _exact_linked_cleanup(
    target: Target,
    path: str,
    prot: _Protected,
    session_id: str,
    foreign: ForeignCreations | None,
    *,
    allow_delegated: bool = False,
) -> RankedTarget | None:
    from local_operator.guardrails import provenance as prov

    own = _owned_by_session(target, path, prot, session_id)
    if own is not None and own[2] == "kin":
        own = None
    delegated = None
    if own is not None and _scratch_location(path) and prov.own_detached_scratch(path):
        # Preserve the creator/ended-descendant scratch policy. A child cannot
        # treat the delegator's edits as its own scratch; only an exact creation
        # row for this checkout can enter the stricter deletions-only proof.
        container = os.path.dirname(path)
        if (
            not allow_delegated
            or target.force_count != 1
            or own[2] != "ancestor"
            or os.path.basename(container) != ".worktrees"
            or target.worktree_cwd != os.path.dirname(container)
        ):
            return None
        delegated = prov.owned_record(path, session_id)
        if delegated is None or (delegated.path, delegated.kind, delegated.relation) != (
            path,
            "worktree",
            "ancestor",
        ):
            return None
    identity = prov.cleanup_identity(path)
    payload: dict[str, bool] = {}

    def read_state(facts: dict[str, bool]) -> str:
        return prov.worktree_state(
            path,
            own=own is not None,
            session_id=session_id,
            hidden_blocks=True,
            interrupted_cleanup=True,
            delegated_deletions=delegated is not None,
            facts=facts,
        )

    state = read_state(payload)
    if delegated is not None and state == "not-deletions":
        return None  # leave clean or ordinary dirty work to its existing policy
    # Leave the prior consent/ranking paths for foreign work that is outside
    # this narrow recovery route, but never fall back with unknown ignored data.
    if own is None and state in ("clean", "dirty", "locked", "busy") and not payload.get("ignored"):
        return None

    def hold(reason: str) -> RankedTarget:
        return RankedTarget(
            target, Risk.HIGH, f"linked worktree state: {reason}", cleanup_hold=True
        )

    def check_open(activity: WorktreeActivity) -> RankedTarget | None:
        if activity.pr_state == "open":
            return RankedTarget(
                target,
                Risk.CRITICAL,
                f"branch {activity.branch} has open {activity.pr_ref}; finish it first",
            )
        return None

    if state == "not-linked":
        return hold(
            "not a registered linked checkout; verify the exact path and Git registration. "
            "This route excludes unregistered residue: it cannot verify durable prior "
            "registration, a reachable preserved commit, and preservation of current work"
        )
    if state == "busy":
        # Check open-PR (CRITICAL) and running owning sessions (FINAL) before
        # emitting a transient busy hold so neither can ever be downgraded.
        activity = prov.worktree_activity(path, session_id)
        if opened := check_open(activity):
            return opened
        if activity.owners_running:
            return hold("another session still holds it; wait for that session to finish")
        phrase, transient_busy = prov.busy_detail(path, session_id, hidden_blocks=True)
        return RankedTarget(
            target,
            Risk.HIGH,
            f"linked worktree state: {phrase}",
            cleanup_hold=True,
            hold_conditions=(HOLD_BUSY,) if transient_busy else (),
        )
    if state == "locked":
        return hold("locked; have the holder finish and unlock it")
    if state == "Git operation pending":
        return hold("a Git operation is pending; preserve or finish it before cleanup")
    if state not in ("clean", "deletions-only", "dirty"):
        return hold("could not verify the checkout; inspect the exact path and Git registration")

    activity = prov.worktree_activity(path, session_id)
    if opened := check_open(activity):
        return opened
    if activity.owners_running:
        return hold(f"another session still holds it; {activity.facts()}")
    if state == "dirty":
        if delegated is None and (
            merged := _merged_force_payload(target, path, session_id, foreign, activity, identity)
        ):
            return merged
        return hold(
            "preservation check failed; stash or commit changes and preserve unverified "
            "files separately, including ignored output" + _unrecorded_add_hint(path)
        )
    if identity is None or (delegated is not None and identity.ref is not None):
        return hold("checkout, Git registration, branch, HEAD or origin could not be verified")
    if delegated is not None and state != "deletions-only":
        return hold("only absent unstaged tracked deletions qualify for delegated recovery")
    try:
        creators = prov.worktree_creators(path)
        if delegated is not None and creators != {delegated.creator}:
            return hold("exact worktree creator could not be verified")
        if prov._running_owners(path, session_id, strict=True):
            return hold("another session still holds it; wait for that session to finish")
    except (OSError, ValueError, sqlite3.Error):
        return hold("ownership could not be verified")
    if not prov.cleanup_activity_known(identity, activity):
        return hold("branch activity could not be verified; check for an open PR or MR")
    if own is None:
        proof = _no_ledger_inside(
            foreign,
            path,
            prov.finished_foreign_worktree(
                path, session_id, activity=activity, interrupted_cleanup=True, identity=identity
            ),
        )
        if not proof.safe:
            return hold(
                f"finished work not proven ({', '.join(proof.reasons)}); "
                "check the origin branch and wait for any owning session to finish"
            )
        reason = "a finished, merged linked git worktree"
    else:
        if not (
            prov.pushed_worktree_head(path, identity.head, identity.ref)
            or prov.merged_pr_head_on_origin(path, identity.head, activity)
        ):
            return hold("HEAD is not confirmed on origin; verify the remote or push your commits")
        reason = f"{own[0]}; HEAD preserved on origin"

    # Remote/forge I/O creates a window in which the same path or commit can
    # represent a different checkout. Recheck from the pinned registration,
    # then check the new payload and local activity before granting LOW.
    changed = "checkout changed during verification; inspect its registration, branch and status"
    if prov.cleanup_identity(path) != identity:
        return hold(changed)
    again_activity = prov.worktree_activity(path, session_id)
    if opened := check_open(again_activity):
        return opened
    if again_activity.owners_running or not prov.cleanup_activity_known(identity, again_activity):
        return hold("activity changed or could not be verified; check for an open PR, MR or owner")
    again: dict[str, bool] = {}
    if read_state(again) != state or again != payload:
        return hold(changed)
    try:
        if prov.worktree_creators(path) != creators or prov._running_owners(
            path, session_id, strict=True
        ):
            return hold(changed)
        # Ledger reads cached for ordinary ranking do not prove what is
        # present after the network wait (and a failed read is not empty).
        fresh = prov.ForeignCreations(session_id)
        try:
            if fresh.foreign_under(path, strict=True) is not None:
                return hold("another session has recorded work inside the checkout")
        finally:
            fresh.close()
    except (OSError, ValueError, sqlite3.Error):
        return hold("ownership could not be verified")
    if (
        _owned_by_session(target, path, prot, session_id) != own
        or (delegated is not None and prov.owned_record(path, session_id) != delegated)
        or prov.cleanup_identity(path) != identity
    ):
        return hold(changed)
    return RankedTarget(target, Risk.LOW, f"{reason}; verified removal payload ({state})")


def _merged_force_payload(
    target: Target,
    path: str,
    session_id: str,
    foreign: ForeignCreations | None,
    activity: WorktreeActivity,
    identity: object,
) -> RankedTarget | None:
    """LOW for an exact ``git worktree remove --force`` of a MERGED tree whose
    only "dirt" is ignored payload (#4565); ``None`` keeps the hold.

    Why (Aida's live matrix, 2026-11-25): eight finished ``.worktrees/*``
    checkouts, git-clean with HEAD an ancestor of origin/main, ranked LOW for
    plain removal but HIGH ("preservation check failed") for the ``--force``
    spelling agents actually type, because the interrupted-cleanup inventory
    counts every ignored ``__pycache__``/``.DS_Store``/``node_modules`` as
    unpreserved data. A merged tree's ignored payload is outside the work
    the merge shipped, exactly as for plain removal.

    Constraints — every condition the plain route needs, nothing less:
    ``--force`` also deletes tracked and untracked changes, so the strict
    inventory must report ZERO of them (``changes == 0``); every ignored
    entry must pass :func:`provenance._merged_tree_sheds` (a nested
    repository, an unwalkable entry, a non-regular ``next-env.d.ts`` hold);
    and :func:`provenance.finished_foreign_worktree` (merged on origin, no
    open PR, no running owner, no live cwd, not locked) must hold with the
    verified-payload allowance, downgraded by any third-party ledger row
    inside. The registration identity and the inventory are re-read after
    the forge I/O so a tree changed in between is held. ``-f -f`` and locks
    are not widened here.
    """
    from local_operator.guardrails import provenance as prov

    inventory = prov.plain_cleanup_ignored_inventory(
        path, merged_regenerable=True, tool_shaped=True
    )
    if inventory is None or inventory.changes or inventory.unverified_ignored:
        return None
    ref = getattr(identity, "ref", None)
    head = getattr(identity, "head", None)
    if ref is None and head:
        # Detached HEAD (five of Aida's nine: ``git worktree add --detach``
        # review/QA trees). ``finished_foreign_worktree`` is branch-based and
        # says "detached"; for no branch there is no PR to be open, so the
        # proof is: HEAD is contained in origin's advertised default tip (live
        # ``ls-remote``, never a stale local ref), no strictly-read running
        # owner, and no third session's ledger row inside. Busy and locked
        # were already excluded: ``worktree_state`` checks both before it
        # reads the payload that made this tree "dirty".
        try:
            # Same Q-R2-1 waiver the branch route takes with
            # ``ignored_verified`` (see ``finished_foreign_worktree``): a
            # drifted ctime leaves no creator row, so the owner left to find
            # is a live session, which the strict registry scan still finds.
            # HEAD is on origin, so an absent creator loses at most a rebuild.
            if prov._running_owners(path, session_id, strict=True, allow_unattributed=True):
                return None
            fresh = prov.ForeignCreations(session_id)
            try:
                if fresh.foreign_under(path, strict=True) is not None:
                    return None
            finally:
                fresh.close()
        except Exception:  # noqa: BLE001 — unknown owner facts hold, never pass
            return None
        if activity.pr_state != "none" or not prov.pushed_worktree_head(path, head, None):
            return None
    else:
        proof = _no_ledger_inside(
            foreign,
            path,
            prov.finished_foreign_worktree(
                path, session_id, activity=activity, ignored_verified=True
            ),
        )
        if not proof.safe:
            return None
    again = prov.plain_cleanup_ignored_inventory(path, merged_regenerable=True, tool_shaped=True)
    if again != inventory or prov.cleanup_identity(path) != identity:
        return None
    return RankedTarget(
        target,
        Risk.LOW,
        "a finished, merged linked git worktree; verified removal payload "
        "(ignored build output only)",
    )


def _finished_route_barred(root: str, prot: _Protected) -> bool:
    """True when a foreign tree sits where a plain directory already ranks HIGH.

    WHY (QA Q1 on PR #3992). The finished-foreign-worktree route settles ONE
    objection, "another session's worktree"; it must never outrank where the
    tree lives. A tree under a local-operator state root (``<state>/worktrees``,
    another session's scratchpad) or at the top level of a home ranked HIGH on
    main for that place alone ("inside the local-operator state root"), and
    the two early LOW returns of the route skipped those checks. Barring the
    route there keeps main's rank: the ordinary/foreign ranking runs as before.
    Both the lexical and physical spellings count, as in ``_high_reason``.
    """
    if _has_null(root):
        return True
    check_spellings = {root.rstrip("/") or "/"}
    if (real := _safe_realpath(root)) is not None:
        check_spellings.add(real)
    for spelling in check_spellings:
        if any(_under(spelling, state) for state in prot.state_roots):
            return True
        if spelling in prot.homes or os.path.dirname(spelling) in prot.homes:
            return True
        if any(_under(spelling, r) for r in (*prot.install_roots, *prot.secrets_dirs)):
            return True
    return False


def _finished(
    root: str,
    session_id: str,
    rows: ForeignCreations | None,
    activity: WorktreeActivity | None = None,
) -> FinishedForeign:
    """``provenance.finished_foreign_worktree`` for ``root``, memoised per classification.

    The memo lives on the call's ``ForeignCreations`` (see its ``finished``),
    so a tree reached by two targets of one command is checked once, and
    never across calls (an owner may start in between).

    Runs on the lookup pool (``_reached_worktrees``), so it never touches
    the ledger connection: SQLite objects are bound to their creating thread.
    Callers pass a ``safe`` answer through :func:`_no_ledger_inside` on the
    classifying thread before acting on it.
    """
    from local_operator.guardrails import provenance as prov

    real = _safe_realpath(root) or root
    memo = rows.finished if rows is not None else {}
    if real not in memo:
        memo[real] = prov.finished_foreign_worktree(real, session_id, activity=activity)
    return memo[real]


def _no_ledger_inside(
    rows: ForeignCreations | None, root: str, finished: FinishedForeign
) -> FinishedForeign:
    """``finished``, downgraded when a third session's ledger row lies INSIDE ``root``.

    WHY (review R2 on PR #3992): the predicate proves the tree's own work is
    finished, not a directory another session recorded inside it (an empty
    ``mkdir`` passes ``clean``), so such a row makes the tree not safe
    (``foreign-ledger-inside``). The downgrade is memoised like the answer.
    With no ``rows`` the predicate's answer stands, as before.
    """
    from local_operator.guardrails import provenance as prov

    if not finished.safe or rows is None or rows.foreign_under(root) is None:
        return finished
    downgraded = prov.FinishedForeign(
        "not-safe", ("foreign-ledger-inside",), finished.state, finished.activity
    )
    rows.finished[_safe_realpath(root) or root] = downgraded
    return downgraded


def _clear_finished(rows: ForeignCreations | None, root: str, finished: FinishedForeign) -> None:
    """Record a proven finished tree: its ledger row stops objecting, and the
    LOW result carries the facts as a warning (``Verdict.warnings``)."""
    if rows is None:
        return
    real = _safe_realpath(root) or root
    rows.cleared.add(real)
    note = finished.warning(real)
    if note not in rows.notices:
        rows.notices.append(note)


#: Glob matches ``_foreign_reason`` compares one by one; past it the glob's
#: literal directory stands in for them (an over-approximation: HIGH, judged).
_FOREIGN_GLOB_MATCHES = 256


def _foreign_reason(
    target: Target,
    path: str,
    foreign: ForeignCreations | None,
    *,
    link: str | None = None,
) -> str | None:
    """Name the other session whose created directory ``target`` destroys, if any.

    At, under or above: deleting the recorded directory, something inside it,
    or a directory that holds it all destroy that session's work. ``None``
    when nothing foreign relates or the ledger is unreadable.
    """
    if foreign is None:
        return None
    if link is not None:
        # ``link_entry`` proved only the symlink entry is removed, never its
        # pointee: match the link entry's own location (parent resolved and
        # re-cased on disk, leaf kept) against foreign-created directories so a
        # symlink inside another session's directory stays HIGH while a symlink
        # elsewhere pointing into a foreign directory is not misattributed.
        parent, name = os.path.split(link)
        cased_parent = _on_disk_case(parent)
        link_candidates = [link]
        if cased_parent is not None:
            link_candidates.append(os.path.join(cased_parent, name))
        hit = foreign.match(link_candidates, follow_symlinks=False)
    else:
        candidates = [path]
        if target.pattern is not None:
            try:
                matches = hostpath.glob(target.pattern)
            except (OSError, ValueError):
                matches = []
            if 0 < len(matches) <= _FOREIGN_GLOB_MATCHES:
                candidates = matches
        # m2 (review of PR #3835): on case-insensitive APFS ``~/WORKTREES/x`` IS
        # ``~/worktrees/x``, but ``realpath`` keeps the caller's case; ledger rows
        # hold the on-disk spelling, so match that too.
        reals = [r for c in candidates if (r := _safe_realpath(c)) is not None]
        if not reals:
            return None
        cased = [c for c in map(_on_disk_case, reals) if c is not None]
        hit = foreign.match([*reals, *cased])
    if hit is None:
        return None
    rec = hit.record
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(rec.created_at))
    where = {"at": "", "inside": f"inside {rec.path}, ", "holds": f"holds {rec.path}, "}
    return f"{where[hit.relation]}created by another session ({hit.owner}, {rec.kind}, {when})"


def _owned_by_session(
    target: Target,
    path: str,
    prot: _Protected,
    session_id: str,
    *,
    kin: bool = False,
    family: bool = True,
) -> tuple[str, list[str], str] | None:
    """A LOW reason when this session created what ``target`` destroys, else ``None``.

    "This session" is its family (``provenance.owned_record``): its own and
    its descendants' creations, and its ancestors'. ``kin`` admits a
    sibling's or cousin's ``git worktree add`` too; only the non-forced
    ``git worktree remove`` branch of ``_rank`` passes it. The third item
    is the matched ``CreationRecord.relation`` (``""`` when several targets
    mix relations, the strictest one seen otherwise). ``family=False`` counts
    only this session's own rows (``provenance.owned_record``); the
    unanswered-ask escalation passes it so a family member's row never lifts
    an ask that binds the whole family (QA Q1, PR #3964).

    Only reached for a target already ranked HIGH by ``_high_reason`` and
    already cleared of CRITICAL ancestry, credential derivation and opaque or
    empty parts (those returned earlier in ``_rank``). The ledger
    (``provenance.owned_record``) must cover the target by realpath AND inode.
    Still HIGH: anything in the state root (another session's files), a
    primary checkout this session did not clone, and a glob with any on-disk
    match the session does not own (or no match at all — then it destroys
    nothing the ledger can vouch for).
    """
    if (
        not session_id
        or target.credential_derived
        or target.opaque
        or target.unknown_cwd
        or _has_null(path)
        or _has_null(target.raw_path)
    ):
        return None
    from local_operator.guardrails import provenance

    link = link_entry(target)
    if link is not None:
        if any(_under(link, st) for st in prot.state_roots):
            return None
        record = provenance.owned_link(link, session_id)
        if record is None:
            return None
        return f"a symlink {record.describe()}; only the link is removed", [path], ""

    if target.pattern is not None:
        try:
            matches = hostpath.glob(target.pattern)
        except (OSError, ValueError):
            return None
        if not matches:
            return None
        paths = matches
    else:
        paths = [path]
    first: str | None = None
    relation = ""
    for candidate in paths:
        real = _safe_realpath(candidate)
        if real is None:
            return None
        if any(_under(real, st) for st in prot.state_roots):
            return None
        record = provenance.owned_record(real, session_id, kin=kin and family, family=family)
        if record is None:
            return None
        if record.relation == "kin" and not (record.kind == "worktree" and record.path == real):
            # A sibling vouches only for the exact linked worktree it added,
            # never for a container or a directory it made inside one.
            return None
        if provenance.is_primary_checkout(real) and not (
            record.kind == "clone" and record.path == real
        ):
            return None
        first = first or record.describe()
        if record.relation == "kin" or (record.relation == "ancestor" and relation == ""):
            relation = record.relation
    if first is None:
        return None
    reason = first if len(paths) == 1 else f"{len(paths)} matches, all {first}"
    return reason, sorted(paths), relation


#: ``*.log``, ``build-*.tmp``: a last component that ends in a literal
#: extension. Such a glob matches files by type, not the user's directories.
_FILE_SHAPED_RE = re.compile(r"\.[A-Za-z0-9]{1,8}$")


def _file_shaped(pattern: str | None) -> bool:
    if not pattern:
        return False
    last = pattern.rstrip("/").rsplit("/", 1)[-1]
    # The extension itself must be literal (``*.log``); ``*.[ch]``/``*.*`` are
    # not file-shaped. ``_FILE_SHAPED_RE`` already admits only alphanumerics.
    return bool(_FILE_SHAPED_RE.search(last))


def _is_work_tree(path: str) -> bool:
    try:
        return os.path.isdir(path) and os.path.exists(os.path.join(path, ".git"))
    except (OSError, ValueError):
        return False


@_glob_memo_scope
def classify_targets(
    targets: Sequence[Target],
    opaque_reasons: Sequence[str],
    *,
    env: Mapping[str, str],
    scratchpad: str | None,
    session_id: str = "",
    touched: Sequence[Target] = (),
    created: Sequence[Creation] = (),
    blind: Sequence[str] = (),
    globstar: bool = False,
    exact_cleanup: frozenset[str] = frozenset(),
    single_literal_cleanup: bool = False,
    python_removals: Sequence[str] = (),
) -> Verdict:
    from local_operator.guardrails.removals import capture_targets

    # Reuse the ranked command's bounded glob cache and physical path operands.
    capture_targets(targets, python_removals, globstar=globstar)
    prot = _protected(env, scratchpad, session_id) if (targets or touched or created) else None
    evidence_hits: list[RankedTarget] = []
    if prot is not None:
        # Write-shaped: redirections and known writers' destinations
        # (``touched`` op ``write``), plus everything the resolver itself
        # destroys or creates. Those plant or forge evidence → CRITICAL. A
        # path merely handed to an unknown program (op ``touch``) is HIGH so
        # the judge or the operator can lift it (review R3-MAJOR-2).
        writes = (
            [t for t in touched if t.op != "touch"]
            + list(targets)
            + [Target(path=c.path, op="write", program=c.kind) for c in created]
        )
        pad_hits: set[str | None] = set()
        for t in writes:
            bulk = _bulk_reason(t, prot)
            if bulk is not None:
                evidence_hits.append(RankedTarget(t, bulk[1], bulk[0]))
                continue
            if t.op == "bulk":
                # A git work tree recorded only for the rule above: the rest of
                # its ranking is the backstop's ordinary cwd touch.
                continue
            reason = _touch_reason(t, prot, globstar=globstar)
            if reason == OTHER_SCRATCHPAD:
                # Not evidence, but another session's files: every write there
                # — an append included, which ``_rank`` leaves LOW because it
                # destroys nothing — is HIGH, liftable by the judge or a
                # verified ask (review R1-MINOR-2). A delete/overwrite also
                # gets ``_rank``'s HIGH row; the (path, risk) dedup keeps one.
                # A redirection is both a target and a touched write: one row.
                if t.path not in pad_hits:
                    pad_hits.add(t.path)
                    evidence_hits.append(RankedTarget(t, Risk.HIGH, OTHER_SCRATCHPAD))
                continue
            if reason is not None:
                risk = Risk.HIGH if reason == GLOB_TOO_WIDE else Risk.CRITICAL
                evidence_hits.append(RankedTarget(t, risk, reason))
                continue
            if (
                t.op == "write"
                and t.path is not None
                and (
                    (t.opaque and not t.opaque_contained)
                    or t.climbs
                    or _has_null(t.path)
                    or _has_null(t.raw_path)
                )
                and any(_in_own_pad(s, prot) for s in _spellings(t.path))
            ):
                # ``op="write"`` targets (from ``touched``) never pass through
                # ``_rank_target``; an uncontained opaque writer inside own
                # scratchpad (``$PAD/$EVIL``) could climb into session state and
                # must stay at least HIGH like own-pad opaque deletes/overwrites
                # rather than falling through to LOW (review S-1).
                evidence_hits.append(
                    RankedTarget(
                        t,
                        Risk.HIGH,
                        "uncontained opaque write inside the session scratchpad "
                        "(contains an unresolvable substitution or variable)",
                    )
                )
        critical = {h.target.path for h in evidence_hits}
        for t in touched:
            # A path already refused as a write needs no second, HIGH row.
            if t.op != "touch" or t.path in critical:
                continue
            reason = _touch_reason(t, prot, globstar=globstar)
            if reason is None:
                continue
            shown = f"{reason}, handed to {t.program or 'a program'}"
            if reason == RESPONDER_POLICY_REASON:
                # An unknown program (an interpreter's ``-c``/``-e``) handed the
                # policy or its directory may write it, and nothing here can
                # tell; the policy authorizes the agent asking, so no judge or
                # ask may lift it (review M1/S-1). Reads go through ``cat`` or
                # the read tool, which stay LOW.
                evidence_hits.append(RankedTarget(t, Risk.CRITICAL, shown))
                continue
            if reason == OTHER_SCRATCHPAD:
                tree = _tree_read(
                    t,
                    prot,
                    session_id,
                    only_assigned=all(u.assigned for u in touched if u.path == t.path),
                )
                if tree is None:
                    # LOW: a tracked script reading a teammate's file, or any
                    # read of a lineage member's scratch (``_tree_read``).
                    continue
                shown += tree
            elif t.read_only_code and not t.as_output and not t.executes:
                # Read-only inline interpreter (e.g. ``python3 -c`` inspecting
                # ``asks.jsonl``/``transcript.jsonl``): proven by AST to write
                # nothing, so treat like ``cat``/``jq`` (LOW) while keeping
                # stranger-scratchpad reads gated by ``_tree_read`` above.
                continue
            evidence_hits.append(RankedTarget(t, Risk.HIGH, shown))
    for name in dict.fromkeys(blind):
        evidence_hits.append(
            RankedTarget(
                Target(path=None, op="touch", program=name, unknown_cwd=True),
                Risk.HIGH,
                f"names {name} while the working directory cannot be determined",
                shown=name,
            )
        )
    if not targets and not opaque_reasons and not evidence_hits:
        return Verdict(Risk.LOW)
    prot = prot or _protected(env, scratchpad, session_id)
    from local_operator.guardrails.provenance import ForeignCreations

    # One lazy ledger connection shared by every target of this call (opened
    # only if some target reaches the LOW fallbacks in ``_rank``).
    foreign = ForeignCreations(session_id)
    try:
        ranked = [
            _rank(
                t,
                prot,
                session_id,
                globstar,
                foreign=foreign,
                # Per target (0.113.3 field case): one path's ineligibility
                # must not take the exact route away from the others.
                exact_cleanup=t.path in exact_cleanup,
                single_literal_cleanup=single_literal_cleanup,
                env=env,
            )
            for t in targets
        ]
    finally:
        foreign.close()
    # An alternate parse's word (GNU sed's reading of ``-i ''``) counts only
    # as CRITICAL: under the other reading it is the script, so a HIGH or LOW
    # row for it would invent a target (review M1 on PR #3816).
    ranked = [r for r in ranked if not (r.target.critical_only and r.risk is not Risk.CRITICAL)]
    for r in ranked:
        if r.target.credential_value:
            _hide_credential_path(r, prot)
    evidence_hits = [
        h for h in evidence_hits if not (h.target.critical_only and h.risk is not Risk.CRITICAL)
    ]
    # An append that is not forging evidence is not a destructive target at all:
    # drop it so it adds no "destructive" annotation and no target text.
    ranked = [r for r in ranked if not (r.target.op == "append" and r.risk is Risk.LOW)]
    # One row per path: a redirection is both a destroyed target and a
    # touched path, and the refusal should not name it twice.
    seen = {(r.target.path, r.risk) for r in ranked}
    ranked.extend(h for h in evidence_hits if (h.target.path, h.risk) not in seen)
    risk = max((r.risk for r in ranked), default=Risk.LOW)
    if opaque_reasons:
        risk = max(risk, Risk.HIGH)
    reasons = [r.reason for r in ranked if r.risk is not Risk.LOW] + list(opaque_reasons)
    # The "removed without review" notices describe a LOW outcome (R3, PR
    # #3992): a verdict that ends HIGH or CRITICAL for another target removed
    # nothing without review, so it must not carry them.
    warnings = list(foreign.notices) if risk is Risk.LOW else []
    return Verdict(risk=risk, targets=ranked, reasons=reasons, warnings=warnings)


#: Characters that end a path inside a reason (same set ``check`` masks with).
_PATH_END = r"\s;,()'\"|"


def _hide_credential_path(ranked: RankedTarget, prot: _Protected) -> None:
    """Scrub a credential path value AND its ancestor directories from ``ranked``.

    WHY (review R1 / QA Q2 on PR #3992). A target inside a path-valued
    credential variable ranks like a literal, and its reason can name an
    ENCLOSING directory: "inside <ledger dir>, created by another session",
    a worktree root, a protected parent. ``check.credential_path_masks`` hides
    only the value and what lies under it, so such an ancestor reached the
    refusal, the judge brief, the journal and the preview. This runs at the
    source, for this target only, so unrelated targets keep their paths:
    the value (each lexical/physical spelling) becomes ``$NAME <credential
    path>``, and every ancestor below ``$HOME`` (or below ``/`` outside it)
    becomes "a directory holding $NAME <credential path>". ``$HOME`` itself and
    its ancestors stay: they say nothing about where the key lives.
    """
    from local_operator.guardrails.resolve import _credential_spellings

    name = ranked.target.credential_name or "credential"
    label = f"${name} <credential path>"
    masks: dict[str, str] = {}
    for spelling in _credential_spellings(ranked.target.credential_value or ""):
        masks[spelling] = label
        parent = os.path.dirname(spelling)
        while (parts := _split_below_root(parent)) is not None:
            if parent in prot.homes or any(h.startswith(parent + os.sep) for h in prot.homes):
                break
            masks.setdefault(parent, f"a directory holding {label}")
            parent = parts[0]
    # A native separator starts a descendant suffix, not a field boundary:
    # consume the suffix too, without treating POSIX backslashes as separators.
    separators = re.escape(os.sep + (os.altsep or ""))
    for spelling in sorted(masks, key=len, reverse=True):
        pattern = re.compile(
            re.escape(spelling) + f"(?=$|[{separators}{_PATH_END}])[^{_PATH_END}]*"
        )
        ranked.reason = pattern.sub(lambda _m, lab=masks[spelling]: lab, ranked.reason)
        ranked.shown = pattern.sub(lambda _m, lab=masks[spelling]: lab, ranked.shown)


def classify_bash(
    command: str,
    *,
    cwd: str | None,
    env: Mapping[str, str],
    scratchpad: str | None,
    session_id: str = "",
) -> Verdict:
    """Rank a bash command. Pure parse: the command is never executed."""
    verdict = _classify_as_given(
        command, cwd=cwd, env=env, scratchpad=scratchpad, session_id=session_id
    )
    run = hostpath.received(command)
    if run != command and verdict.risk is not Risk.CRITICAL:
        # Windows only. Keep the worse reading: which one bash gets depends on
        # how the shell is started, and that is not this module's to know.
        as_run = _classify_as_given(
            run, cwd=cwd, env=env, scratchpad=scratchpad, session_id=session_id
        )
        verdict = as_run if as_run.risk > verdict.risk else verdict
    return verdict


def _classify_as_given(
    command: str,
    *,
    cwd: str | None,
    env: Mapping[str, str],
    scratchpad: str | None,
    session_id: str,
) -> Verdict:
    verdict = _classify_bash_text(
        command, cwd=cwd, env=env, scratchpad=scratchpad, session_id=session_id
    )
    # Final, separate pass (stopgap ahead of the general expansion-body walk,
    # docs/design/guard-expansion-walk.md): it only ever RAISES a tier, so it
    # cannot weaken anything the resolver above already ranked.
    if verdict.risk is Risk.LOW:
        scan = expansion_tripwire.scan(command)
        if scan.fires:
            # No path to name: the delete sits in text the walker never
            # examined, so a judge reviews the whole command (as for an opaque
            # reason). ``check.build_delete_case`` carries this reason into the
            # judge's facts and the preview (review R1-m2).
            verdict = dataclasses.replace(
                verdict,
                risk=Risk.HIGH,
                reasons=[*verdict.reasons, scan.reason],
                warnings=[],
            )
    return verdict


def _classify_bash_text(
    command: str,
    *,
    cwd: str | None,
    env: Mapping[str, str],
    scratchpad: str | None,
    session_id: str,
) -> Verdict:
    """The resolver's ranking of ``command`` (``classify_bash`` minus its final checks)."""
    env = hostpath.environment(env)
    cwd = hostpath.settled(cwd) if cwd else cwd
    scratchpad = hostpath.settled(scratchpad) if scratchpad else scratchpad
    home = env.get("HOME") or os.path.expanduser("~")
    # The process chdir()s to ``cwd`` as given, so a ``..`` in it lands
    # physically (``abspath`` would collapse it lexically, hence the plain
    # join); unpinnable means the cwd is unknown (relative words HIGH).
    physical_cwd = (
        physical_path(os.path.join(os.getcwd(), os.path.expanduser(cwd))) if cwd else None
    )
    resolution = resolve_command(
        command,
        cwd=physical_cwd,
        env=env,
        home=home,
        scratchpad=scratchpad,
    )
    if uncheckable := git_secrets.uncheckable_repository(command, cwd=cwd, env=env):
        resolution.opaque_reasons.append(uncheckable)
    # ``or``: a test that stubs the helper with ``lambda *_: False`` means none.
    exact_cleanup = _literal_worktree_remove(command, resolution.targets, cwd) or frozenset()
    # The new delegation rule takes just one direct literal invocation. Do
    # not inherit the other exact routes' loop and multi-command allowance.
    literal = (
        _literal_remove_path(command.strip(" \t\n"), cwd=cwd)
        if exact_cleanup and len(resolution.targets) == 1 and _cleanup_git_env_known(env)
        else None
    )
    verdict = classify_targets(
        resolution.targets,
        resolution.opaque_reasons,
        env=env,
        scratchpad=scratchpad,
        session_id=session_id,
        touched=resolution.touched,
        created=resolution.created,
        blind=resolution.blind,
        globstar=resolution.globstar,
        python_removals=resolution.python_removals,
        exact_cleanup=exact_cleanup,
        single_literal_cleanup=(
            literal is not None
            and literal in exact_cleanup
            and not (physical_cwd and _under(physical_cwd, literal))
        ),
    )
    if not resolution.vanished_delete_operands:
        return verdict
    # Rank all real paths first: a critical target elsewhere in the shell
    # call still wins. No path or LOW cleanup notice should be invented here.
    return dataclasses.replace(
        verdict,
        risk=max(verdict.risk, Risk.HIGH),
        reasons=[*verdict.reasons, "all deletion operands of an rm/grm invocation expanded away"],
        warnings=[],
        vanished_delete_operands=True,
    )
