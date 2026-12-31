"""The ONE session-cleanup policy, and the only code allowed to remove a
session directory.

WHY THIS MODULE EXISTS, AND WHY IT IS OFF
=========================================

Every earlier automatic cleanup under ``sessions/`` is gone. The first
generation (age/count/byte ceilings) evicted a running session's transcript
out from under it. The second (an "empty directory" reaper) grew, in #576,
into a backfill that removed any directory whose transcript held no
``"role": "user"`` row — behind an opt-out toggle that ``/settings`` wrote
under a nested key and the reaper read under a flat one, so it never
worked. The runtime exit path carried a fourth (#622, an ``rmdir`` on
lease-only directories). On the night the incident was noticed, 225 of an
operator's 244 named sessions — 296,617 model calls of history — were gone.

The forensics could not pin every deletion on one of those reapers: none of
the logged reaps had a model call, and no reaper could remove a directory
holding a transcript. That is why this module is built around the
assumption that **something outside its own judgement may try to delete
the real store**, and refuses on the actor's behalf:

- **Nothing runs unless** ``session.cleanup.enabled`` **is true.** The
  default is false. Every limit below is inert while it is false, whatever
  value it holds — :func:`cleanup_from_config` returns before it lists the
  store.
- **The store must be marked.** :func:`remove_session_dir` refuses any
  target that is not directly under a ``sessions/`` directory carrying the
  :data:`STORE_MARKER_NAME` file, and refuses any target not under the
  config dir the process was given. A store under ``/tmp`` or a test's
  ``tmp_path`` has the marker only if its creator wrote it — the deliberate
  opt-in — and the operator's real store gets it once, from
  :func:`mark_store` on first use and from the config migration.
- **Every removal is logged at WARNING with the session id, the policy
  that chose it and the reason**, and appended to ``sessions/.cleanup-log.
  jsonl`` — an always-on, per-store record, because the earlier reaps were
  only discoverable by hunting through per-process log files.
- **Hard guards apply even when enabled.** A session with a live claim,
  lease or pid; one with an armed wake (DORMANT entries — the ``stopped_at``
  marker ``/stop`` writes, which the supervisor skips — do not guard, see
  :func:`_has_armed_wake`); one with unread spooled mail; the
  session being built right now; and the :data:`RECENT_KEEP` most recently
  active sessions are never candidates. The guards are checked per
  directory at decision time, not from a cached listing.
- **Fail closed.** Any guard that cannot be evaluated (unreadable file,
  stat error, import failure) keeps the directory.

The enforcement is ``tests/unit/session/test_no_session_deletion.py``: it
walks ``local_operator/`` and fails, naming file:line, on any call named
``rmtree``/``rmdir``/``removedirs``/``rename``/``renames``/``replace``/
``move``/``unlink``/``remove`` outside this module — through any import
alias and on any receiver — unless allow-listed with a reason; and it
asserts this module removes nothing when disabled, with every limit set to
1 over a 50-session store.

The policy is also runnable by hand: ``lop sessions cleanup --dry-run``
lists what the limits WOULD remove (it may do so with the switch off, and
says so), and ``lop sessions cleanup`` runs it — only with ``enabled:
true``, or with ``--force`` after listing and a typed confirmation. Both
honour every hard guard.

TWO CLASSES (this module is the PARENT class; ``delegated_retention`` is the
other). Everything below — the five limits, the recent-N guard, ``_dir_bytes`` —
sees ONLY directories the sidebar lists. Hidden-origin directories belong to
``session.cleanup.delegated.*``, which is on by default with a bounded age; the
class split is ``_is_delegated_dir``, i.e. ``resume.is_user_session_origin``.
That is a LISTING question, and it is deliberately NOT the deletion rule: what
the delegated class may reap is the narrower :func:`deletable_origins`
allow-list (:func:`_is_deletable_dir`). The two were once one predicate, and reusing the
visibility answer as the disposition answer made every origin minted later
deletable by default. The hard guards, ``remove_session_dir`` and the log below
are shared by both classes.

The store marker is a guard against foreign and unmarked targets and the
CLI on a store nothing has booted; it is NOT a second gate on the harness's
own startup pass, which marks its store in ``_prepare`` before maintenance
runs. That pass is gated by ``enabled`` alone (QA round 1, Q4).
"""

from __future__ import annotations

import errno
import json
import logging
import os
import shutil
import stat
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, NamedTuple

from local_operator.session import compression
from local_operator.session.retention import (
    _SIDECAR_NAMES,
    LIVE_MARKER_NAME,
    SESSIONS_DIRNAME,
    _is_claimed,
    _process_alive,
    session_activity,
)

logger = logging.getLogger(__name__)

#: The path of the cleanup block under ``values``, spelled ONCE. The
#: ``settings_io`` rows use ``CLEANUP_PATH + (leaf,)`` and the consumer reads
#: ``ConfigManager.get_nested_value(CLEANUP_PATH + (leaf,))``; both sides share
#: this tuple so the flat-vs-nested mismatch that silenced the #576 opt-out
#: cannot be reintroduced by a typo on one side.
CLEANUP_PATH: tuple[str, ...] = ("session", "cleanup")

#: Defaults, one per leaf. These are the consumer's defaults — the registry
#: (``settings_io``) is checked against them by
#: ``test_every_default_matches_its_consumer``. ``enabled`` is False and every
#: limit is "unlimited": a config that says nothing gets no cleanup.
DEFAULT_ENABLED = False
DEFAULT_MAX_SESSIONS = 0
DEFAULT_MAX_INACTIVE_DAYS = 0
DEFAULT_MAX_TOTAL_BYTES = 0
DEFAULT_REMOVE_EMPTY = False

#: The DELEGATED class (hidden-origin sessions: subagents, agent-shell runs,
#: agent-config runs and any future non-user origin — the class split is
#: ``resume.is_user_session_origin``, while what it may DELETE is the narrower
#: :func:`deletable_origins` allow-list below) has its OWN switch and its OWN clock,
#: nested one level deeper so it can never be confused with the parent-class
#: keys above. Unlike ``enabled`` it defaults to TRUE: a delegated transcript is
#: machine bookkeeping nobody opens (measured on the operator's store, 2026-10-09:
#: 90% of 71 GB), and the safety rules in ``session/delegated_retention.py`` —
#: not a default-off switch — are what keep a run that matters.
DELEGATED_PATH: tuple[str, ...] = CLEANUP_PATH + ("delegated",)
DEFAULT_DELEGATED_ENABLED = True

#: The reap allow-list, cached after its first build (see
#: :func:`deletable_origins`). ``None`` means "not built yet".
#:
#: WHY IT IS DERIVED FROM ``resume``'S CONSTANTS, NOT WRITTEN AS LITERALS. The
#: literals used to be spelled out here, so renaming ``resume.ORIGIN_SUBAGENT``
#: or ``resume.ORIGIN_AGENT_SHELL`` would have left a stale spelling behind: the
#: set would silently stop matching the origin actually written to disk, which
#: stops reaping entirely, and the stale literal is exactly what a later editor
#: would "fix" in the wrong direction. Reading the constants makes a rename a
#: type/import failure at the one place that must be updated.
#:
#: WHY IT IS LAZY. ``resume`` is heavyweight and this module must stay light for
#: the runtime child — the same constraint ``_is_delegated_dir`` honours by
#: importing at the point of use. The scan asks once per over-age directory, so
#: the built frozenset is cached in this slot.
_DELETABLE_ORIGINS: frozenset[str] | None = None


def _is_link(path):
    from local_operator.atomic_files import is_link

    return is_link(path)


def deletable_origins() -> frozenset[str]:
    """The origins the DELEGATED pass may REAP — retention's own answer.

    WHY IT IS SEPARATE FROM ``resume.USER_ORIGINS``. That constant answers a
    LISTING question ("should a human see this session?"), and this answers a
    DESTRUCTION question ("may the harness delete it?"). They used to be one:
    the class predicate's negation was the deletion rule, so any origin value
    minted by a later code path was deletable by DEFAULT until somebody
    registered it as user-visible, and a hidden-but-operator-initiated origin
    was reaped with no one having decided that. Naming the reapable origins
    here makes deletability an explicit, deliberate edit like listing is,
    rather than a side effect of leaving a name out of the other set.

    AN ALLOW-LIST, and the fallback is KEEP. That is the safe direction: a value
    this build does not know (an origin minted by a newer build, a typo, a
    future feature) costs disk instead of a session nobody can recover. A
    missing, truncated or non-object ``origin.json`` reads as ``""`` through
    ``resume.session_origin``, is not named here, and so is kept — the same
    settlement the parent class has always had for it.

    ``resume.ORIGIN_AGENT_CONFIG`` is DELIBERATELY ABSENT — a stated disposition
    decision, not an omission inherited from the old inversion. The operator
    starts those runs from the Agents page to author agents and teams; reaping
    one destroys the operator's own chore irreversibly, while keeping it costs a
    little disk. Its LISTING answer (hidden) and its DELETION answer (keep) are
    therefore different on purpose. What would change it: the operator asking
    for finished config runs to be reaped, or the Agents page growing its own
    deletion that makes this one redundant. ``fork`` / ``agent-workstream`` are
    absent for the older reason — they are in ``resume.USER_ORIGINS``, and a
    listed conversation is never this pass's to remove.
    """
    global _DELETABLE_ORIGINS
    if _DELETABLE_ORIGINS is None:
        from local_operator.resume import ORIGIN_AGENT_SHELL, ORIGIN_SUBAGENT

        _DELETABLE_ORIGINS = frozenset({ORIGIN_SUBAGENT, ORIGIN_AGENT_SHELL})
    return _DELETABLE_ORIGINS


#: The delegated class's SECOND switch, for the scratchpad-CONTENT layer
#: (``delegated_retention``'s "THE CONTENT LAYER"): with it on, the pads of
#: delegated sessions the record pass KEEPS still release stale output, build
#: shapes and merged-clean git trees. ON by default, like the record pass: the
#: content it releases is machine scratch (measured on this machine 2026-09-22:
#: 34.6 GB of finished sessions' pads were build output nobody could reach),
#: while the content rules — merged+clean+fully-pushed trees only, a 12-hour
#: grace on stale output, ``.git`` never by shape — are what keep a pad that
#: still matters. Gated BY the record switch, in addition to its own (the
#: content phase is part of the same delegated class).
DEFAULT_DELEGATED_SCRATCHPAD_ENABLED = True

#: The content layer's FOURTH arm — plain non-git directory copies — is OFF by
#: default, unlike the two above. WHY: the other two arms match a shape the
#: WRITE policy itself refuses (a write could not have put a ``node_modules``
#: or a ``.pytest_cache`` there) or a tree git can PROVE is merged; a non-git
#: directory has neither property, so this arm earns its trust per file
#: (path+blob proof against a merged tree, see ``delegated_retention``). That
#: proof needs a reference repository, which fresh installs do not have — and
#: an arm whose proof depends on machine-local configuration must not be armed
#: by a default. An operator previews it with
#: ``lop sessions cleanup --dry-run --report-non-git-copies`` before turning it on;
#: the ``reference_repos`` key below names the trees it proves against.
DEFAULT_DELEGATED_NON_GIT_COPIES_ENABLED = False
#: Hours since the session's last activity (``retention.session_activity``)
#: before a delegated session is reapable. Backed by ``analytics.db`` (n=7,057
#: runs: p99 lifetime 5.53 h, >24 h = 0.085%, >48 h = 0.000%): 24 h gives a
#: full day's margin for parents resuming children while bounding disk growth.
DEFAULT_DELEGATED_MAX_AGE_HOURS = 24
#: The accepted range, enforced at WRITE time by ``settings_io`` and re-enforced
#: by the reader below for a hand-edited file. The floor is the safety property:
#: nothing can configure this to reap a session that moved less than two hours
#: ago (a slow turn, a lunch break, a wake that is about to be re-armed). The
#: ceiling is one month — beyond it the knob would just be "off", which has its
#: own switch.
MIN_DELEGATED_MAX_AGE_HOURS = 2
MAX_DELEGATED_MAX_AGE_HOURS = 720

#: Marker file that a ``sessions/`` directory must carry before
#: :func:`remove_session_dir` will remove anything inside it. Written by
#: :func:`mark_store` when the harness creates or migrates its own store.
#: A directory without it is either not a local-operator store, or a store
#: from before the marker existed — both mean "refuse". Dotted so it never
#: reads as a session id to a listing.
STORE_MARKER_NAME = ".local-operator-store"

#: Append-only record of every REAL removal, inside the store it describes.
#: One JSON object per line: ``{"at", "session", "title", "policy", "reason",
#: "actor", "pid"}``. Dry runs are NOT recorded — a rehearsal in the same file
#: as the losses made the log unreadable (13 of 22 rows in one QA store were
#: rehearsals). ``actor`` is ``"startup"`` (the maintenance pass, gated on
#: ``enabled``) or ``"cli"`` (``lop sessions cleanup``), which is the first
#: question after "why": who did it.
CLEANUP_LOG_NAME = ".cleanup-log.jsonl"

#: Env var that lets a TEST PROCESS delete from the operator's own store.
#:
#: WHY A VARIABLE AND NOT A CONFIG KEY: the run this guard refuses is not a
#: user asking for something, it is a test rig that reached the wrong store.
#: The exception therefore has to be visible in the command that grants it
#: (``env LOCAL_OPERATOR_ALLOW_TEST_STORE_DELETIONS=1 pytest …``) rather than
#: buried in a settings file the operator cannot see. Values accepted are
#: :data:`_TRUTHY` and nothing else — ``"0"``, ``"false"`` and the empty
#: string are NOT an opt-in, because the guard reads this variable only to
#: find an ENABLED override, never to find a disabled one.
ALLOW_TEST_STORE_DELETIONS_ENV = "LOCAL_OPERATOR_ALLOW_TEST_STORE_DELETIONS"

#: The only spellings that opt a test process in (case-insensitive).
_TRUTHY = frozenset({"1", "true", "yes", "on"})

#: Modules whose PRESENCE means this interpreter is a test run. ``PYTEST_
#: CURRENT_TEST`` covers the per-test phase and is the primary signal; these
#: two cover collection, session fixtures and teardown, where that variable is
#: already unset but the process is still pytest.
_TEST_RUN_MODULES = ("pytest", "_pytest")

#: The ``policy`` of the row :func:`_annotate_failed_removal` appends when a
#: receipt was written and the removal then failed. It is deliberately NOT the
#: policy of the receipt it corrects: the census reads a row naming a session
#: as PROOF the directory left, so a failure row carrying the original policy
#: would have explained away a later, genuinely unrecorded disappearance.
#: ``census._NON_REMOVAL_POLICIES`` carries this value for that reason.
REMOVAL_FAILED_POLICY = "removal-failed"

#: Where a committed mesh handoff parks the source directory until it is deleted
#: (``<config>/network/handed-away/``), and how long an entry may sit there before
#: :func:`sweep_handed_away` removes it.
#:
#: OUTSIDE ``sessions/`` ON PURPOSE: the rename out of the store is the commit point
#: of a move (``docs/design/mesh-move-outcome.md`` clause 1), so the tree it leaves
#: behind must be invisible to every scanner, listing and resume — while still being
#: recoverable by hand for a day if the deletion itself failed.
HANDED_AWAY_DIRNAME = "handed-away"
HANDED_AWAY_MAX_AGE_S = 24 * 3600.0

#: The operator's VALUE HOLDS, beside the log: ``{"schema": 1, "holds": {id:
#: {"reason", "by", "at", "kind"}}}``. A hold is the one statement a removal
#: cannot argue with — not an age, not a size, not a policy switch — so it is
#: read by every remover (``remove_session_dir``, ``_guard`` and the content
#: pass's ``_content_guard``) and cleared only by :func:`release_hold`, which
#: writes its own ``hold-release`` row. Deliberately a separate FILE from the
#: cleanup log: the log is append-only history, this is current intent, and a
#: reader that has to fold history to answer "is this held?" can be wrong at
#: exactly the wrong moment. Read FAIL CLOSED: an unreadable or corrupt file
#: keeps every candidate (see :class:`HoldsUnreadable`).
HOLDS_NAME = ".session-holds.json"
HOLDS_SCHEMA = 1
HOLD_KINDS = ("evidence", "source-of-truth", "operator")

#: The directory inside a session that the content pass may reclaim from.
#: Spelled once: ``_scratchpad_refusal`` and the contents measurement must
#: agree on which subtree is "the pad", or a receipt describes one tree and
#: the removal targets another.
PAD_DIRNAME = "scratchpad"

#: How many directory entries :func:`measure_session_dir` will stat before it
#: stops and marks the measurement incomplete. The bound is the point: this
#: runs on the removal path (one session) and on the census's store walk
#: (thousands), so an unbounded rglob over a clone tree is not an option. A
#: capped measurement is still a LOWER BOUND and still an honest receipt —
#: ``contents_complete`` says so rather than letting a reader assume the walk
#: finished.
CONTENTS_MAX_ENTRIES = 20_000

#: The LAST startup removal, as one JSON object beside the log: ``{"at",
#: "actor", "pid", "removed": N, "scanned": N, "policies": {name: count},
#: "record": path, "acknowledged": bool}``. Written only by a pass that
#: removed ≥1 session; overwritten by the next such pass. This is how a boot
#: that removed sessions gets to SAY SO on screen: the maintenance pass runs
#: in the runtime process, after the first frame, and the TUI may be a
#: viewer attached over a socket — so the fact is put on disk where every
#: viewer of that store can read it, and the first one to report it flips
#: ``acknowledged`` so the same removal is announced once, not on every
#: ``/resume``. Deliberately a file, not a notification bus: one fact, one
#: reader shape, durable across the process that produced it (UX round 1,
#: U1; the incident's launches painted an identical splash after 225
#: removals).
LAST_CLEANUP_NAME = "last-cleanup.json"

#: The N most recently active sessions are never candidates, whatever the
#: policy says. 10 matches the resume picker's first page: a session the user
#: can see at the top of ``/resume`` must not vanish between two launches.
RECENT_KEEP = 10


@dataclass(frozen=True)
class CleanupPolicy:
    """The five knobs, as read from config or the CLI. ``enabled`` gates
    everything; a limit of 0 means "no limit of that kind"."""

    enabled: bool = DEFAULT_ENABLED
    max_sessions: int = DEFAULT_MAX_SESSIONS
    max_inactive_days: int = DEFAULT_MAX_INACTIVE_DAYS
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES
    remove_empty: bool = DEFAULT_REMOVE_EMPTY
    #: The DELEGATED class (see :data:`DELEGATED_PATH`). Deliberately NOT part of
    #: :attr:`has_any_limit`: the five knobs above govern the PARENT class
    #: (everything the sidebar lists) and nothing else, so "no parent limits" and
    #: "delegated cleanup is on" are independent facts.
    delegated_enabled: bool = DEFAULT_DELEGATED_ENABLED
    delegated_max_age_hours: int = DEFAULT_DELEGATED_MAX_AGE_HOURS
    #: The delegated class's CONTENT layer's own switch (see
    #: :data:`DEFAULT_DELEGATED_SCRATCHPAD_ENABLED`). Separate from
    #: :attr:`delegated_enabled` so the record pass and the content phase can
    #: be turned off independently.
    delegated_scratchpad_enabled: bool = DEFAULT_DELEGATED_SCRATCHPAD_ENABLED
    #: The content layer's FOURTH arm, the plain non-git copy collector (see
    #: :data:`DEFAULT_DELEGATED_NON_GIT_COPIES_ENABLED`). Off by default: its
    #: per-file proof needs a reference repository the operator names.
    delegated_non_git_copies_enabled: bool = DEFAULT_DELEGATED_NON_GIT_COPIES_ENABLED
    #: Where the copy arm looks for the MERGED trees its per-file proof checks
    #: against, besides the repositories it finds inside the same pad. Absolute
    #: paths, ``user`` already expanded here; empty means "none configured".
    delegated_non_git_copy_references: tuple[str, ...] = ()
    #: Session ids the operator has RESERVED from this arm — "this one is
    #: mine". A held session's copy candidates are refused even when the proof
    #: passes; it is the only per-session hold the harness has, and it exists
    #: because a hold stated in conversation does not bind an automated pass.
    delegated_non_git_copy_holds: tuple[str, ...] = ()
    #: The hold list was PRESENT but unreadable (a number, a dict, a raising
    #: read). The arm must then not run at all: an empty parsed list is
    #: indistinguishable from "nothing held", and guessing that direction would
    #: delete the very session the operator reserved.
    delegated_non_git_copy_holds_unreadable: bool = False
    #: The TEMPORARY-CHAT pass (:func:`run_temporary_pass`). Like ``delegated_*``
    #: it is not part of :attr:`has_any_limit`, and ``enabled`` does not gate it:
    #: the per-session mark is the opt-in. ``temporary_enabled`` exists only so a
    #: manager that cannot be read (a stub) runs nothing at all.
    temporary_enabled: bool = True
    temporary_idle_minutes: int = 30

    @property
    def has_any_limit(self) -> bool:
        return bool(
            self.max_sessions or self.max_inactive_days or self.max_total_bytes or self.remove_empty
        )


@dataclass(frozen=True)
class Candidate:
    """One directory the policy chose, and why. Returned so the CLI's dry run
    and the tests can assert on decisions rather than scrape log lines.

    Carries what a user needs to JUDGE the decision, not only the id: a
    12-hex id says nothing, "Research thread 7 · 29d · 28 kB" does (UX round
    1, U4). ``title`` is resolved the way the resume picker resolves it.
    """

    session: str
    policy: str
    reason: str
    title: str = ""
    idle_days: float = 0.0
    size_bytes: int = 0
    #: ``"user"`` for the user's own conversation (no origin marker),
    #: otherwise the recorded origin (``"subagent"``, ``"fork"``). Shown on
    #: every dry-run row and counted in the launch notice because a store
    #: that is 85% subagent-origin reads as "159 removed" without it, and
    #: the user cannot tell whether those were theirs (UX round 3, U15).
    origin: str = "user"
    #: False for a directory that was never worked in (no transcript, no
    #: spool — an idle open-and-quit launch). The launch notice is silent
    #: when EVERY removal was one of these: a "removed 1 session" on every
    #: open-and-quit would train the user to ignore the one notice that
    #: matters (design round 3, N6). The record and the jsonl still say.
    active: bool = True


@dataclass
class CleanupResult:
    scanned: int = 0
    #: Directories the policy chose. In a dry run these were NOT removed.
    chosen: list[Candidate] = field(default_factory=list)
    removed: list[Candidate] = field(default_factory=list)
    #: ``(session, guard)`` for every directory a hard guard kept that a limit
    #: would otherwise have taken. Reported so a dry run shows what is
    #: protected, not only what is doomed.
    protected: list[tuple[str, str]] = field(default_factory=list)
    errors: int = 0
    dry_run: bool = False
    #: Why nothing ran, when nothing ran ("disabled", "no limits", "no store").
    skipped: str | None = None


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def _coerce_int(value: Any, default: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return number if number >= 0 else default


def _coerce_bool(value: Any, default: bool) -> bool:
    """The settings registry's strict parser, so the page and the policy read
    the master switch identically (R1-6, R2-4). Imported lazily: this module
    must stay light for the runtime child, and ``settings_io`` is the page's
    module — but the PARSER is one function and there must be one of it."""
    from local_operator.settings_io import strict_bool

    return strict_bool(value, default)


#: Raw values already complained about, so a hand-edited ``max_age_hours`` is
#: logged once per process rather than once per hourly sweep.
_WARNED_HOURS: set[Any] = set()


def clamp_delegated_hours(value: Any) -> int:
    """The age window a (possibly hand-edited) config value means, always in range.

    Total: never raises, never returns less than
    :data:`MIN_DELEGATED_MAX_AGE_HOURS`. A bool, a non-integral number, text
    that is not a whole number, ``None`` or a non-positive number is not a
    duration at all and reads as the DEFAULT (0 in particular must not become
    "reap after two hours" for someone who typed it meaning "never"); an integer
    outside the range is CLAMPED to the nearest bound and logged once.
    """
    default = DEFAULT_DELEGATED_MAX_AGE_HOURS
    number: int | None = None
    if isinstance(value, bool):
        number = None
    elif isinstance(value, int):
        number = value
    elif isinstance(value, float):
        number = int(value) if value.is_integer() else None
    elif isinstance(value, str):
        try:
            number = int(value.strip())
        except ValueError:
            number = None
    if number is None or number <= 0:
        if value is not None and repr(value) not in _WARNED_HOURS:
            _WARNED_HOURS.add(repr(value))
            logger.warning(
                "session cleanup: session.cleanup.delegated.max_age_hours=%r is not a "
                "duration; using the default of %d hours",
                value,
                default,
            )
        return default
    bounded = max(MIN_DELEGATED_MAX_AGE_HOURS, min(MAX_DELEGATED_MAX_AGE_HOURS, number))
    if bounded != number and repr(value) not in _WARNED_HOURS:
        _WARNED_HOURS.add(repr(value))
        logger.warning(
            "session cleanup: delegated.max_age_hours=%d is outside %d..%d; using %d",
            number,
            MIN_DELEGATED_MAX_AGE_HOURS,
            MAX_DELEGATED_MAX_AGE_HOURS,
            bounded,
        )
    return bounded


def policy_from_config(config_manager: Any) -> CleanupPolicy:
    """Read the policy through :meth:`ConfigManager.get_nested_value` on
    :data:`CLEANUP_PATH` — the exact path ``settings_io`` writes.

    Duck-typed so a test can hand in any object with the method. A manager
    without ``get_nested_value`` (a stub predating it) yields the disabled
    default rather than guessing from ``get_config_value``: a reader that
    silently used the flat accessor is the bug this module replaces.
    """
    getter: Callable[..., Any] | None = getattr(config_manager, "get_nested_value", None)
    if getter is None:
        # A manager that cannot be read is not a reason to run ANYTHING — and
        # the delegated switch defaults to ON, so the bare default would be a
        # reaper armed by a stub.
        # The temporary pass is disabled by the same rule: it deletes.
        return CleanupPolicy(delegated_enabled=False, temporary_enabled=False)

    def leaf(name: str, default: Any) -> Any:
        try:
            return getter(CLEANUP_PATH + (name,), default)
        except Exception:  # noqa: BLE001 — a broken config is not a reason to run
            return default

    # ``None`` means PRESENT-but-unreadable, not empty: the arm is skipped so a
    # broken list can never be read as "nothing is held".
    copy_holds = _delegated_copy_holds(getter)
    return CleanupPolicy(
        delegated_enabled=_delegated_enabled(getter),
        delegated_scratchpad_enabled=_delegated_scratchpad_enabled(getter),
        delegated_non_git_copies_enabled=_delegated_non_git_copies_enabled(getter),
        delegated_non_git_copy_references=_delegated_copy_references(getter),
        delegated_non_git_copy_holds=copy_holds or (),
        delegated_non_git_copy_holds_unreadable=copy_holds is None,
        delegated_max_age_hours=clamp_delegated_hours(
            _delegated_leaf(getter, "max_age_hours", DEFAULT_DELEGATED_MAX_AGE_HOURS)
        ),
        enabled=_coerce_bool(leaf("enabled", DEFAULT_ENABLED), DEFAULT_ENABLED),
        max_sessions=_coerce_int(leaf("max_sessions", DEFAULT_MAX_SESSIONS), DEFAULT_MAX_SESSIONS),
        max_inactive_days=_coerce_int(
            leaf("max_inactive_days", DEFAULT_MAX_INACTIVE_DAYS), DEFAULT_MAX_INACTIVE_DAYS
        ),
        max_total_bytes=_coerce_int(
            leaf("max_total_bytes", DEFAULT_MAX_TOTAL_BYTES), DEFAULT_MAX_TOTAL_BYTES
        ),
        remove_empty=_coerce_bool(leaf("remove_empty", DEFAULT_REMOVE_EMPTY), DEFAULT_REMOVE_EMPTY),
        temporary_idle_minutes=_temporary_idle_minutes(getter),
    )


def _temporary_idle_minutes(getter: Callable[..., Any]) -> int:
    """``session.cleanup.temporary.idle_minutes``, clamped UP to a preset."""
    from local_operator.session.temporary import (
        DEFAULT_IDLE_MINUTES,
        clamp_idle_minutes,
    )

    try:
        value = getter(CLEANUP_PATH + ("temporary", "idle_minutes"), DEFAULT_IDLE_MINUTES)
    except Exception:  # noqa: BLE001 — unreadable config keeps the default window
        value = DEFAULT_IDLE_MINUTES
    return clamp_idle_minutes(value)


def _delegated_leaf(getter: Callable[..., Any], name: str, default: Any) -> Any:
    try:
        return getter(DELEGATED_PATH + (name,), default)
    except Exception:  # noqa: BLE001 — a broken config yields the default; see callers
        return default


_ABSENT = object()


def _delegated_enabled(getter: Callable[..., Any]) -> bool:
    """The delegated class's RECORD switch (see :data:`DEFAULT_DELEGATED_ENABLED`)."""
    return _delegated_switch(getter, DEFAULT_DELEGATED_ENABLED, "enabled")


def _delegated_scratchpad_enabled(getter: Callable[..., Any]) -> bool:
    """The delegated class's CONTENT switch (see the ``DEFAULT_..._SCRATCHPAD_...`` doc)."""
    return _delegated_switch(getter, DEFAULT_DELEGATED_SCRATCHPAD_ENABLED, "scratchpad", "enabled")


def _delegated_non_git_copies_enabled(getter: Callable[..., Any]) -> bool:
    """The content layer's COPY arm (see ``DEFAULT_..._NON_GIT_COPIES_...``).

    Deliberately read through the same fail-closed switch helper even though
    its default is OFF: absent reads ``False`` (the helper's ``default``), a
    real switch reads as written, and garbage reads ``False`` — the same
    direction as the two ON-by-default switches, for a different reason: this
    arm's proof is machine-local, so an unreadable value must not arm it.
    """
    return _delegated_switch(
        getter, DEFAULT_DELEGATED_NON_GIT_COPIES_ENABLED, "non_git_copies", "enabled"
    )


def _delegated_copy_references(getter: Callable[..., Any]) -> tuple[str, ...]:
    """The copy arm's configured reference repositories, ``~`` expanded.

    Reads ``session.cleanup.delegated.non_git_copies.reference_repos``. A
    STRING is a path list split on ``os.pathsep`` (so an operator can write
    one env-style line); a list/tuple of strings is taken as-is. Blank parts
    are dropped, each path is ``expanduser``-ed, and ANYTHING ELSE — a number,
    a dict, a read that raises — yields ``()``: this feeds a proof, and a
    malformed value must read as "nothing configured", never as a guess.
    """
    try:
        raw = getter(DELEGATED_PATH + ("non_git_copies", "reference_repos"), "")
    except Exception:  # noqa: BLE001 — a broken config is not a reason to guess
        return ()
    if isinstance(raw, str):
        parts: list[Any] = raw.split(os.pathsep)
    elif isinstance(raw, (list, tuple)):
        parts = list(raw)
    else:
        return ()
    references: list[str] = []
    for part in parts:
        if not isinstance(part, str):
            continue
        stripped = part.strip()
        if not stripped:
            continue
        try:
            references.append(os.path.expanduser(stripped))
        except Exception:  # noqa: BLE001 — expanduser is pure, but never raise here
            continue
    return tuple(references)


_HOLDS_ABSENT = object()


def _delegated_copy_holds(getter: Callable[..., Any]) -> tuple[str, ...] | None:
    """The copy arm's operator HOLDS, or ``None`` when the list is unreadable.

    Reads ``session.cleanup.delegated.non_git_copies.hold_sessions``. A string
    is split on ``os.pathsep`` and commas (an operator can write one line); a
    list/tuple of strings is taken as-is. Blank parts are dropped.

    THE THREE-WAY ANSWER IS THE SAFETY PROPERTY. Absent is legitimately ``()``.
    A valid value is parsed. A PRESENT but malformed value — a number, a dict,
    a list with a non-string, or a read that raises — is ``None``, and every
    caller turns that into "the arm does not run". Reading it as ``()`` would
    be the one wrong direction: "I cannot tell what is held" would become
    "nothing is held", and the held session would be exactly the one reaped.
    """
    try:
        raw = getter(DELEGATED_PATH + ("non_git_copies", "hold_sessions"), _HOLDS_ABSENT)
    except Exception:  # noqa: BLE001 — an unreadable hold list is not "no holds"
        return None
    if raw is _HOLDS_ABSENT:
        return ()
    if isinstance(raw, str):
        parts: list[Any] = raw.replace(os.pathsep, ",").split(",")
    elif isinstance(raw, (list, tuple)):
        parts = list(raw)
    else:
        return None
    holds: list[str] = []
    for part in parts:
        if not isinstance(part, str):
            return None  # a list of numbers/dicts is not a hold list
        stripped = part.strip()
        if stripped:
            holds.append(stripped)
    return tuple(holds)


def _delegated_switch(getter: Callable[..., Any], default: bool, *names: str) -> bool:
    """One delegated-class switch: absent reads ``default``, garbage reads OFF.

    The record and scratchpad switches default to ON; the non-git-copy arm
    defaults to OFF. A value that is present but is not a switch
    (``"banana"``) or a read that raises reads as OFF: the parent switch can
    afford to read garbage as its default because its default is off, the
    ON-defaulting switches cannot — the cost of a kept delegated session
    (record) or of kept pad content is bytes, the cost of a reaped one is the
    incident. The OFF-defaulting copy arm reads garbage as OFF for the
    symmetric reason: its proof is machine-local and a broken value must not
    arm it.
    """
    try:
        raw = getter(DELEGATED_PATH + names, _ABSENT)
    except Exception:  # noqa: BLE001
        return False
    if raw is _ABSENT:
        return default
    from local_operator.settings_io import strict_bool

    # Parse twice with opposite fallbacks: the two agree only when the value
    # really IS a switch, and disagree exactly when it is garbage — which here
    # means OFF, not "the default".
    as_on = strict_bool(raw, True)
    return as_on if as_on == strict_bool(raw, False) else False


# ---------------------------------------------------------------------------
# The store marker
# ---------------------------------------------------------------------------


class HoldsUnreadable(Exception):
    """The holds file exists but cannot be trusted; every caller FAILS CLOSED.

    Raised for an unreadable file, invalid JSON, an unknown schema or a
    malformed entry. Absence is NOT an error — the common store has no holds
    file — but a file that is there and cannot be read must keep every
    candidate rather than let a removal proceed as if nothing were held.
    """


def holds_path(sessions_dir: Path) -> Path:
    return sessions_dir / HOLDS_NAME


def read_holds(sessions_dir: Path) -> dict[str, dict[str, Any]]:
    """The store's holds by session id; ``{}`` when no file exists.

    Raises :class:`HoldsUnreadable` for anything that is not a clean schema-1
    document. Deliberately strict on entries too: a holds file a newer build
    wrote with a shape this one does not understand must refuse removals, not
    be silently filtered down to the entries this one happens to parse.
    """
    path = holds_path(sessions_dir)
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise HoldsUnreadable(f"cannot read {path}: {exc}") from exc
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, ValueError) as exc:
        raise HoldsUnreadable(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema") != HOLDS_SCHEMA:
        raise HoldsUnreadable(f"{path} has no schema-{HOLDS_SCHEMA} document")
    holds = payload.get("holds")
    if not isinstance(holds, dict):
        raise HoldsUnreadable(f"{path} carries no holds object")
    clean: dict[str, dict[str, Any]] = {}
    for session_id, entry in holds.items():
        if not isinstance(session_id, str) or not isinstance(entry, dict):
            raise HoldsUnreadable(f"{path} carries a malformed hold entry")
        clean[session_id] = entry
    return clean


def _write_holds(sessions_dir: Path, holds: dict[str, dict[str, Any]]) -> bool:
    """Publish the holds map atomically; False (and ERROR) on any failure."""
    path = holds_path(sessions_dir)
    tmp = path.with_name(path.name + ".tmp")
    try:
        sessions_dir.mkdir(parents=True, exist_ok=True)
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump({"schema": HOLDS_SCHEMA, "holds": holds}, handle, indent=1, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except OSError as exc:
        logger.error("session cleanup: cannot write %s: %s", path, exc)
        try:
            tmp.unlink()
        except OSError:
            pass
        return False
    return True


def hold_for(sessions_dir: Path, session_id: str) -> dict[str, Any] | None:
    """This session's hold, or ``None``; raises :class:`HoldsUnreadable`."""
    return read_holds(sessions_dir).get(session_id)


def set_hold(
    sessions_dir: Path,
    session_id: str,
    *,
    reason: str,
    by: str,
    kind: str = "operator",
) -> bool:
    """Record a hold on ``session_id``: True only when it is durably written.

    A hold without a reason is refused: the file is read by a person deciding
    whether a preserved session still matters, and "held" with no why is a
    tombstone nobody can release responsibly. ``kind`` is one of
    :data:`HOLD_KINDS`; it exists so a reader can tell evidence a case depends
    on from a session that is itself the source of truth.
    """
    if kind not in HOLD_KINDS:
        logger.error("session cleanup: unknown hold kind %r", kind)
        return False
    if not reason.strip():
        logger.error("session cleanup: refusing a hold with no reason (%s)", session_id)
        return False
    try:
        holds = read_holds(sessions_dir)
    except HoldsUnreadable as exc:
        logger.error("session cleanup: cannot hold %s: %s", session_id, exc)
        return False
    holds[session_id] = {
        "reason": reason.strip(),
        "by": by,
        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "kind": kind,
    }
    return _write_holds(sessions_dir, holds)


def release_hold(sessions_dir: Path, session_id: str, *, reason: str, actor: str) -> bool:
    """Clear a hold, recording the decision as a ``hold-release`` log row.

    True only when a recorded hold was cleared. THE RECEIPT IS WRITTEN FIRST:
    if the log append fails nothing is cleared, so the failure mode is a hold
    that stays in force (removals keep refusing) rather than a hold that
    vanished without the operator's stated decision in the log. If the log
    append succeeds and the holds rewrite then fails, the session remains held
    and the row records the intent — retry the release; removals stay closed
    until the file says otherwise, which is the safe side either way.

    Releasing an id that is not held is a no-op returning False: the CLI says
    "no hold was recorded" rather than pretending to have cleared one.
    """
    # THE DECISION NEEDS A WHY, SYMMETRIC WITH set_hold (UX round 1, U1). A
    # blank release reason is not a decision a later reader can evaluate, and a
    # hold is the operator's safety statement: releasing one is itself a
    # consequential act (retention may now reap the conversation), so an empty
    # string is refused here as well as at the CLI. The API check matters most
    # for non-CLI callers, which have no argparse layer to lean on.
    if not reason.strip():
        logger.error("session cleanup: refusing to release a hold with no reason (%s)", session_id)
        return False
    try:
        holds = read_holds(sessions_dir)
    except HoldsUnreadable as exc:
        logger.error("session cleanup: cannot release %s: %s", session_id, exc)
        return False
    previous = holds.get(session_id)
    if previous is None:
        return False
    record = {
        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "session": session_id,
        "policy": "hold-release",
        "reason": reason,
        "actor": actor,
        "pid": os.getpid(),
        "previous": previous,
    }
    if not _append_cleanup_log(sessions_dir, record):
        return False
    del holds[session_id]
    return _write_holds(sessions_dir, holds)


def resolve_session_reference(sessions_dir: Path, requested: str) -> tuple[str | None, list[str]]:
    """Map a typed session reference to one store id; ``(id, candidates)``.

    Same contract as the CLI's other session references: the EXACT id wins,
    and a prefix resolves only when exactly one stored directory starts with
    it. Ambiguity returns NO id and the matching ids (sorted), never a guess —
    a hold is a safety statement about one conversation, so picking one of two
    matches silently is the failure mode that matters here.

    The reference must be one path component (no separators, no ``..``), or it
    could name a directory outside this store. That check is local rather than
    imported from ``resume.is_session_id_shape``: ``resume`` is heavy (it pulls
    the transcript reader and the picker machinery), and this function is
    called on the CLI path only, but the policy module is imported by the
    daemon at boot and must stay light.
    """
    if not requested or requested in (".", "..") or Path(requested).name != requested:
        return None, []
    try:
        if (sessions_dir / requested).is_dir():
            return requested, []
    except OSError:
        return None, []
    matches: list[str] = []
    try:
        with os.scandir(sessions_dir) as scanned:
            for entry in scanned:
                if entry.name.startswith(".") or not entry.name.startswith(requested):
                    continue
                try:
                    if entry.is_dir(follow_symlinks=False):
                        matches.append(entry.name)
                except OSError:
                    continue
    except OSError:
        return None, []
    matches.sort()
    if len(matches) == 1:
        return matches[0], []
    return None, matches


def store_marker_path(sessions_dir: Path) -> Path:
    return sessions_dir / STORE_MARKER_NAME


def mark_store(sessions_dir: Path) -> None:
    """Stamp ``sessions_dir`` as a local-operator store.

    Idempotent and best-effort: a store that cannot be marked simply stays
    outside cleanup's reach, which is the safe side. Called when the harness
    creates its own store (session construction) and by the config migration,
    never by cleanup itself — the policy must not be able to authorise its
    own target.
    """
    try:
        sessions_dir.mkdir(parents=True, exist_ok=True)
        marker = store_marker_path(sessions_dir)
        if not marker.exists():
            marker.write_text(
                "This directory is a local-operator session store. "
                "Its presence lets `lop sessions cleanup` remove sessions here "
                "when the user has enabled the policy.\n",
                encoding="utf-8",
            )
    except OSError as exc:
        logger.debug("session cleanup: cannot mark store %s: %s", sessions_dir, exc)


def _truthy_opt_in(value: str | None) -> bool:
    """Whether ``value`` is an explicit opt-in (:data:`_TRUTHY`), not merely set."""
    return value is not None and value.strip().lower() in _TRUTHY


def _real_home() -> Path | None:
    """The operator's home directory taken from PASSWD, not from ``$HOME``.

    The isolation recipe every rig on this machine uses is ``env -i HOME=<tmp>``,
    so ``$HOME`` is precisely the thing a redirected run has already pointed
    somewhere else — trusting it here would make the guard agree with the run it
    is meant to refuse. The passwd entry names the home the OPERATOR's store is
    actually under. ``None`` on a platform without ``pwd`` (Windows), where
    :func:`_live_session_stores` falls back to the expanduser form.
    """
    try:
        import pwd

        home = pwd.getpwuid(os.getuid()).pw_dir
    except (ImportError, KeyError, OSError, AttributeError):
        return None
    return Path(home) if home else None


def _live_session_stores() -> tuple[Path, ...]:
    """Every resolved ``sessions/`` path that IS the operator's real store.

    ONE SOURCE ON PURPOSE, and it is the passwd home rather than ``$HOME``.
    Every rig on this machine isolates by pointing ``HOME`` at a scratch
    directory (``env -i HOME=<tmp>``), and under that recipe ``$HOME`` names a
    TEMPORARY store that the guard must clear — folding ``Path.home()`` in here
    would refuse exactly the runs the isolation exists to make safe, which is how
    a guard gets switched off instead of trusted. The passwd entry is the home
    the operator's real store lives under whatever this process was told. Where
    ``pwd`` does not exist (Windows) the expanduser form is the only answer
    available, and it is used only there.

    Resolved, and tolerant: a home that cannot be resolved is dropped rather than
    raising, since a guard that crashes on a missing path refuses nothing at all.

    WHY ``local_operator.paths`` IS IMPORTED HERE AND NOT AT MODULE SCOPE. This
    module is on ``delegated_retention``'s import path, and that pass runs on the
    store-maintenance thread of EVERY runtime process, so
    ``tests/unit/test_import_graph.py::test_delegated_retention_import_is_light``
    pins the exact ``local_operator.*`` set importing it may load. A
    module-scope ``from local_operator.paths import DEFAULT_CONFIG_DIRNAME`` —
    the obvious spelling of the two lines below, and the first thing this guard
    had — landed ``local_operator.paths`` in that set and broke the guarantee on
    a path the guard does not run on (measured: the pinned test fails with that
    import, passes with this one). DO NOT HOIST IT: the name belongs to
    :mod:`local_operator.paths` on purpose (one definition of the config-dir
    name), but this module may only read it at CALL time, which costs one
    ``sys.modules`` lookup on a removal and nothing at import.
    """
    from local_operator.paths import DEFAULT_CONFIG_DIRNAME

    home = _real_home()
    if home is None:
        home = Path(os.path.expanduser("~"))
    try:
        return ((home / DEFAULT_CONFIG_DIRNAME / SESSIONS_DIRNAME).resolve(),)
    except OSError:
        return ()


def _test_run_reason() -> str | None:
    """Why THIS process is a test run; ``None`` when it is not one.

    Three independent signals, each cheap, because the two directions cost very
    different things: a false positive refuses a deletion that a one-word
    environment variable lets through, while a false negative lets a test suite
    delete from the operator's live store — which is exactly what happened on
    2026-08-24 (a rig's suite ran against the real ``$HOME`` and a real session
    directory was gone afterwards, with no record of which process removed it).

    ``PYTEST_CURRENT_TEST`` is set by pytest for the duration of each test and is
    the documented signal; the module check covers the phases around it (import
    time, session fixtures, teardown) where a test process is still a test
    process but that variable is unset; the argv check catches ``python -m
    pytest`` launched before any import has happened.
    """
    current = os.environ.get("PYTEST_CURRENT_TEST")
    if current:
        return f"pytest is running a test (PYTEST_CURRENT_TEST={current.split(' ')[0]})"
    for name in _TEST_RUN_MODULES:
        if name in sys.modules:
            return f"the pytest module is imported in this interpreter ({name})"
    entry = os.path.basename(sys.argv[0] or "")
    if entry.startswith(("pytest", "py.test")):
        return f"the entry point is {entry}"
    return None


def _live_store_refusal(store: Path) -> str | None:
    """Why a TEST RUN must not remove anything from ``store``; ``None`` if it may.

    THE GAP THIS CLOSES (measured 2026-08-24, then again on 2026-10-29). Every
    other guard in this module asks whether the TARGET is a legitimate store:
    marked, directly under ``sessions/``, inside the config dir the process was
    given. A test process handed the operator's own config dir passes all four,
    because on paper it is doing something legal — the question nobody asked was
    "should THIS PROCESS be touching the live store at all". A lane's pytest run
    executed against the real ``$HOME`` that night and a real session directory
    was gone afterwards; a receipt names the removal now (``remove_session_dir``
    writes one before it deletes), but nothing had refused the process, so the
    receipt recorded the loss instead of preventing it.

    ``store`` is the ALREADY-RESOLVED ``sessions/`` directory: :func:`_refusal`
    has resolved it before calling, so a symlink into the real store cannot
    launder itself past this comparison either.

    FAIL CLOSED, and the refusal names the escape hatch: an unmarked path that
    merely LOOKS live is not this guard's problem (the marker check precedes it),
    but a marked live store under a test run is refused with the variable that
    grants the exception spelled out, because a refusal an operator cannot act on
    is how a guard gets deleted instead of understood.
    """
    if _truthy_opt_in(os.environ.get(ALLOW_TEST_STORE_DELETIONS_ENV)):
        return None
    test_run = _test_run_reason()
    if test_run is None:
        return None
    if store in _live_session_stores():
        return (
            f"this is the operator's LIVE store {store} and this process is a test run "
            f"({test_run}); point the run at a temporary store, or set "
            f"{ALLOW_TEST_STORE_DELETIONS_ENV}=1 to allow this one deliberately"
        )
    return None


def _live_config_refusal(config_dir: Path | str) -> str | None:
    """The live-store refusal for a remover whose target is NOT under ``sessions/``.

    :func:`_live_store_refusal` compares a resolved ``sessions/`` directory with
    the operator's own. :func:`sweep_handed_away` deletes quarantine trees under
    ``<config>/network/handed-away/`` — store data, but OUTSIDE ``sessions/`` —
    so it has to ask that question about the CONFIG DIR. Building the store path
    from the config dir and reusing the one comparison keeps a single definition
    of "the live store" and a single refusal sentence. (A pad's content is inside
    ``sessions/`` and calls :func:`_live_store_refusal` with the resolved store
    directly.)
    """
    try:
        store = (Path(config_dir) / SESSIONS_DIRNAME).resolve()
    except OSError:
        return None
    return _live_store_refusal(store)


def _refusal(target: Path, config_dir: Path | None) -> str | None:
    """Why :func:`remove_session_dir` must not touch ``target``; ``None`` if it may.

    Four independent checks, each sufficient to refuse: the target itself must
    not be a symlink — refused BEFORE any resolve, because a resolve would
    follow it and everything downstream (the record, the widen phases) would
    treat the pointed-at tree as the directory selected for deletion; it must
    be directly under a ``sessions/`` directory; that directory must carry the
    store marker; and, when a ``config_dir`` is given, it must be THAT config
    dir's store. Paths are resolved so a symlink into the real store cannot
    launder itself through a marked scratch store. (The pre-resolve check is
    the one that can fire: once resolved, a link has already been followed, so
    no post-resolve ``is_symlink`` test could ever be true — review F1, QA Q1.)
    """
    try:
        if _is_link(target):
            return "target is a symlink"
    except OSError:
        # An unreadable target lands here; ``resolve`` below refuses it with
        # its own reason, exactly as it did before this check existed.
        pass
    try:
        resolved = target.resolve(strict=True)
    except OSError:
        return "target does not exist or cannot be resolved"
    parent = resolved.parent
    if parent.name != SESSIONS_DIRNAME:
        return f"not directly under a '{SESSIONS_DIRNAME}/' directory"
    if not store_marker_path(parent).is_file():
        return f"store carries no {STORE_MARKER_NAME} marker"
    # BEFORE the config-dir comparison, deliberately: a test process handed the
    # operator's real config dir passes that comparison, and "this is the live
    # store and you are a test run" is the more actionable sentence of the two
    # once both are true.
    live_test_run = _live_store_refusal(parent)
    if live_test_run is not None:
        return live_test_run
    if config_dir is not None:
        try:
            expected = (config_dir / SESSIONS_DIRNAME).resolve()
        except OSError:
            return "config dir cannot be resolved"
        if parent != expected:
            return f"store {parent} is not this process's store {expected}"
    if not resolved.is_dir():
        return "not a directory"
    return None


def remove_session_dir(
    target: Path,
    *,
    config_dir: Path | None,
    policy: str,
    reason: str,
    actor: str,
    title: str = "",
    dry_run: bool = False,
) -> bool:
    """THE ONLY ``rmtree`` OF A SESSION DIRECTORY IN THIS CODEBASE.

    Refuses unless :func:`_refusal` clears the target; logs the refusal at
    WARNING so an attempt against an unmarked or foreign store is visible.
    Logs every real removal at WARNING (naming the record file) and appends
    it to the store's :data:`CLEANUP_LOG_NAME` BEFORE the ``rmtree``, so a
    crash mid-removal still leaves the record. Read-only or no-permission
    leftovers inside the session (rig-created 0555/0444 trees and 0000 dirs —
    the measured husk causes) are handled by :func:`_bounded_rmtree`'s two
    bounded phases — the ONE ``rmtree`` call site, shared with the
    scratchpad-content pass: the ``onexc`` hook widens and retries each single
    removal once, and a still-failing removal gets one pre-widen walk plus one
    further attempt; anything neither phase can clear still raises to the
    caller, exactly as the plain removal did. A dry run refuses and decides exactly as
    a real run would but writes nothing and logs at DEBUG — the
    CLI prints the decisions itself, and a WARNING per rehearsal doubled
    every line in a terminal (UX round 1, U3). Returns whether the directory
    was (or, in a dry run, would have been) removed.
    """
    why_not = _refusal(target, config_dir)
    if why_not is not None:
        logger.warning(
            "session cleanup: REFUSED to remove %s (%s); policy=%s reason=%s",
            target,
            why_not,
            policy,
            reason,
        )
        return False
    try:
        held = hold_for(target.resolve().parent, target.name)
    except HoldsUnreadable as exc:
        # Fail closed: a holds file that cannot be read is not proof that
        # nothing is held. Refusing here is the whole point of the file.
        logger.error(
            "session cleanup: REFUSED to remove %s (operator holds unreadable: %s); "
            "policy=%s reason=%s",
            target,
            exc,
            policy,
            reason,
        )
        return False
    if held is not None:
        logger.warning(
            "session cleanup: REFUSED to remove %s (held by the operator: %s); policy=%s reason=%s",
            target,
            held.get("reason") or "no reason recorded",
            policy,
            reason,
        )
        return False
    if dry_run:
        logger.debug(
            "session cleanup (dry run): would remove %s; policy=%s reason=%s",
            target.name,
            policy,
            reason,
        )
        return True
    # MEASURE BEFORE THE RECORD AND BEFORE THE REMOVAL: the receipt has to say
    # what was lost, and once `_bounded_rmtree` returns there is nothing left to
    # measure. A measurement failure is recorded rather than raised — an
    # unreadable corner must not turn a policy removal into a crash — but it is
    # named in the row so a reader knows the figures are missing, not zero.
    try:
        contents: dict[str, Any] = measure_session_dir(target)
    except Exception as exc:  # noqa: BLE001 — the removal decision is the guards'
        contents = {"contents_error": f"{type(exc).__name__}: {exc}"}
    record = {
        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "session": target.name,
        "title": title,
        "policy": policy,
        "reason": reason,
        "actor": actor,
        "pid": os.getpid(),
        "path": os.fspath(target.absolute()),
        # WHICH guards cleared it, named rather than implied. Before this the row
        # recorded the DECISION (policy/reason/actor) but not the gate that
        # allowed it, so a reader could not tell an ordinary removal from one
        # that had also passed the operator-hold check or survived the store
        # identity proof. Both gates run on every removal here, so both are
        # named; a future gate must add itself to this list.
        "guards": ["refusal", "holds"],
        **contents,
    }
    if not _append_cleanup_log(target.parent, record):
        # A directory whose receipt cannot be written SURVIVES. The WARNING
        # below is a process log line, not a durable record, and a removal
        # nobody can describe afterwards is the incident shape this module
        # exists to prevent.
        logger.error(
            "session cleanup: REFUSED to remove %s: its receipt could not be written to %s",
            target,
            target.parent / CLEANUP_LOG_NAME,
        )
        return False
    logger.warning(
        "session cleanup: removing %s%s; policy=%s reason=%s actor=%s "
        "bytes=%s entries=%s transcript_bytes=%s pad_bytes=%s pad_entries=%s (record: %s)",
        target.name,
        f" ({title})" if title else "",
        policy,
        reason,
        actor,
        contents.get("bytes", "?"),
        contents.get("entries", "?"),
        contents.get("transcript_bytes", "?"),
        contents.get("pad_bytes", "?"),
        contents.get("pad_entries", "?"),
        target.parent / CLEANUP_LOG_NAME,
    )
    # The bounded widen-and-retry removal — the ``onexc`` hook, the pre-widen
    # fallback walk and the module's single ``rmtree`` call site — lives in
    # ``_bounded_rmtree``, shared with the scratchpad-content pass.
    try:
        _audited_rmtree(target, config_dir or target.parent.parent)
    except BaseException as exc:
        # THE RECEIPT ABOVE ALREADY EXISTS, and a removal that did not happen must
        # not be described by it as one that did. The log is append-only, so the
        # correction is a FOLLOWING row rather than a withdrawal — rewriting the
        # previous line would lose it if this process died mid-rewrite, which is
        # the same reason the receipt is written first. ``BaseException`` on
        # purpose: a KeyboardInterrupt inside the walk leaves the directory on
        # disk, and a receipt claiming otherwise is wrong whichever signal caused
        # it. The row is re-raised through unchanged so callers still see the
        # failure they always did.
        _annotate_failed_removal(target.parent, record, exc)
        raise
    if config_dir is not None:
        # The two DERIVED sidecars keyed by this session id live OUTSIDE the
        # directory (they are written outside it on purpose — see
        # ``session_files/ledger.py`` on reordering the recency-ranked list), so
        # nothing under ``target`` ever contained them and no removal ever took
        # them. Measured on the reference host 2026-10-29: 6,767
        # ``cache/session_files/*.json`` against 3,442 session directories, and
        # 4,261 ``wakes/spooled/.*.lock`` files with ZERO spooled rows — pure
        # accumulation of files keyed to conversations that are gone.
        _drop_session_sidecars(config_dir, target.name)
        # The ask INDEX lives OUTSIDE the session directory (see
        # ``asks/store.py`` on why the cross-session view cannot be a scan of
        # 4,000 session dirs), so the guards above — and this removal — are the
        # only things that can keep it in step. The reader sweeps an entry whose
        # session directory is gone, so this is belt-and-braces; doing it at the
        # one place a directory is destroyed is what keeps the aggregate view
        # from briefly listing a conversation nobody can open.
        # (One ``config_dir`` guard around all three: they are the same closure
        # over the store's outside indexes, and two adjacent identical guards
        # invited a later edit that dropped one of them — review N-1.)
        try:
            from local_operator.asks import store as ask_store

            ask_store.remove_entry(config_dir, target.name)
        except Exception:  # noqa: BLE001 — the sweep is the backstop
            logger.debug("session cleanup: could not drop the ask index entry", exc_info=True)
        # The inbox's items for this conversation go with it
        # (docs/design/notifications-inbox.md §1.4): an item whose conversation
        # cannot be opened is a link to nowhere. Same site and same reason as
        # the ask index above — this is the one place a directory is destroyed.
        # Best-effort: an absent store is a no-op, and a contended one leaves
        # rows the retention pass ages out.
        try:
            from local_operator.notifications.store import NotificationStore

            NotificationStore(config_dir).delete_session(target.name)
        except Exception:  # noqa: BLE001 — retention is the backstop
            logger.debug("session cleanup: could not drop the inbox items", exc_info=True)
    return True


def _annotate_failed_removal(
    sessions_dir: Path, record: dict[str, Any], exc: BaseException
) -> None:
    """Append the row that says the receipt above it did NOT happen. Never raises.

    WHY A SECOND ROW AND NOT A REWRITE: the log is append-only because the first
    write has to survive the process that made it. Editing the receipt in place
    would lose the whole line if this process died during the edit — the failure
    mode the ordering exists to prevent — so the correction is a following row
    that points back at the receipt it corrects (``receipt_at``) and names the
    policy and reason that receipt carried (``failed_policy``/``failed_reason``).

    THE POLICY IS :data:`REMOVAL_FAILED_POLICY`, not the original: the census
    reads any row naming a session as proof the directory left, so a failure row
    that kept the original policy would silently explain away a LATER, genuinely
    unrecorded disappearance. ``census._NON_REMOVAL_POLICIES`` excludes it.

    Swallowing here is deliberate and narrow: this runs on the failure path, and
    its own failure must not replace the exception the caller is about to see.
    """
    try:
        _append_cleanup_log(
            sessions_dir,
            {
                "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "session": record.get("session", ""),
                "policy": REMOVAL_FAILED_POLICY,
                "reason": f"removal failed after its receipt ({type(exc).__name__})",
                "actor": record.get("actor", ""),
                "pid": os.getpid(),
                "path": record.get("path", ""),
                "failed_policy": record.get("policy", ""),
                "failed_reason": record.get("reason", ""),
                "receipt_at": record.get("at", ""),
                "error": f"{type(exc).__name__}: {exc}",
            },
        )
    except Exception:  # noqa: BLE001 — see the docstring: never replace the raise
        logger.debug("session cleanup: could not annotate a failed removal", exc_info=True)


def _unlink_cache_file(cache_root: Path, target: Path) -> None:
    """Unlink ``target`` ONLY if it is a regular file strictly inside ``cache_root``.

    Shared by :func:`_drop_session_sidecars` for per-session derived cache files
    under ``<config>/cache/``. Checks ``lstat`` (refuses symlinks and
    directories — never ``rmdir``/``rmtree``) and containment under
    ``cache_root`` (can never reach ``sessions/``). Fail-soft on missing files
    or transient ``OSError``: leftover cache bytes are never a safety hazard.
    """
    try:
        st = os.lstat(target)
    except OSError:
        return
    if not stat.S_ISREG(st.st_mode):
        return
    try:
        if not target.resolve().is_relative_to(cache_root.resolve()):
            return
        os.unlink(target)
    except OSError:
        return


@contextmanager
def _try_cache_flock(cache_root: Path, lock_path: Path) -> Iterator[bool]:
    """Non-blocking exclusive advisory lock on an existing regular cache lock file.

    Yields ``True`` when ``lock_path`` is absent (nothing to contend with) OR
    when the exclusive lock was acquired and verified against the live directory
    entry so the caller may safely unlink companions and the lock file itself
    while held. Yields ``False`` when ``lock_path`` is contended, unopenable, a
    symlink/non-regular file, or outside ``cache_root`` — callers leave the
    protected cache files untouched.
    """
    try:
        st = os.lstat(lock_path)
    except FileNotFoundError:
        yield True
        return
    except OSError:
        yield False
        return
    if not stat.S_ISREG(st.st_mode):
        yield False
        return
    try:
        if not lock_path.resolve().is_relative_to(cache_root.resolve()):
            yield False
            return
    except OSError:
        yield False
        return
    from local_operator.wakes.lock import _try_lock, _unlock

    flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(os.fspath(lock_path), flags)
    except FileNotFoundError:
        yield True
        return
    except OSError:
        yield False
        return
    locked = False
    acquired = False
    try:
        try:
            fd_st = os.fstat(fd)
            if stat.S_ISREG(fd_st.st_mode) and _try_lock(fd):
                locked = True
                live_st = os.lstat(lock_path)
                if (live_st.st_dev, live_st.st_ino) == (fd_st.st_dev, fd_st.st_ino):
                    acquired = True
        except OSError:
            acquired = False
        yield acquired
    finally:
        if locked:
            try:
                _unlock(fd)
            except OSError:
                pass
        os.close(fd)


def _drop_cache_dir_files(cache_root: Path, subdir: Path) -> None:
    """Unlink regular files directly inside ``subdir``; never removes directories."""
    try:
        if _is_link(subdir) or not subdir.is_dir():
            return
        with os.scandir(subdir) as entries:
            for entry in entries:
                _unlink_cache_file(cache_root, Path(entry.path))
    except OSError:
        return


def _drop_session_sidecars(config_dir: Path, session_id: str) -> None:
    """Remove the per-session sidecars that live OUTSIDE the session directory.

    Called once the directory is GONE, by both removers that take an established
    session out of the store: :func:`remove_session_dir` and the source half of a
    committed mesh move (:func:`hand_off_session_dir`). Every file is keyed by
    session id and recreated from scratch if a session with that id is ever
    built again:

    * ``<config>/cache/session_files/<id>.json`` — file-scan ledger cache;
    * ``<config>/cache/prewarm_settled/<id>.json`` — prewarm settlement pin;
    * ``<config>/cache/code_requests/<id>.json`` & ``.dirty/<id>.json``;
    * ``<config>/cache/transcript_index/<id>.*`` — manifest, snapshots, deltas,
      locks;
    * files inside ``<config>/cache/transcript_index/read-models/<id>/``;
    * ``<config>/cache/transcript_prefix/<id>.prefix.v1.bin``;
    * ``<config>/cache/cold_replay/<id>.json``;
    * files inside ``<config>/cache/decompressed/<id>/``;
    * ``<config>/wakes/spooled/<id>.json`` & ``.<id>.lock``.

    Regular files (``S_ISREG``) only — never ``rmdir``/``rmtree`` on cache
    directories. Fail-soft on missing files or errors: this runs after the
    session directory is gone, and a leftover sidecar is bytes, not a loss.

    LOCK FILES NEED CARE. ``wakes/lock.py``, ``transcript_index.py``, and
    ``index_read_model.py`` all hold advisory locks on their per-session lock
    files: a lock file (and the cache companions it guards) is never unlinked
    while contended — each is unlinked only while THIS call holds its
    non-blocking exclusive lock, and any busy or unopenable one is left in place.
    """
    try:
        from local_operator.session_files import ledger as session_files_ledger

        session_files_ledger.cache_path(config_dir, session_id).unlink()
    except FileNotFoundError:
        pass
    except Exception:  # noqa: BLE001 — best effort, see the docstring
        logger.debug("session cleanup: could not drop the file-scan cache entry", exc_info=True)
    try:
        from local_operator.session import index_prewarm

        settled = index_prewarm.settled_record_path(config_dir, session_id)
        if settled is not None:
            settled.unlink()
    except FileNotFoundError:
        pass
    except Exception:  # noqa: BLE001 — best effort, see the docstring
        logger.debug("session cleanup: could not drop the prewarm settlement", exc_info=True)
    try:
        from local_operator.code_requests import cache as code_requests_cache
        from local_operator.code_requests import ledger as code_requests_ledger

        code_requests_ledger.drop_session(config_dir, session_id)
        # Validate the stem via ``cache_path`` before touching ``.dirty/<id>.json``
        # so an unsafe session id cannot escape the cache directory.
        code_requests_ledger.cache_path(config_dir, session_id)
        code_requests_cache.dirty_path(config_dir, session_id).unlink()
    except (FileNotFoundError, ValueError):
        pass
    except Exception:  # noqa: BLE001 — best effort, see the docstring
        logger.debug("session cleanup: could not drop code-request sidecars", exc_info=True)
    # Per-session derived cache trees under ``<config>/cache/`` (regular files
    # only, never rmdir/rmtree). Validate ``session_id`` as a single safe path
    # component before touching any cache path.
    if (
        session_id
        and session_id not in (".", "..")
        and Path(session_id).name == session_id
        and "/" not in session_id
        and "\\" not in session_id
    ):
        cache_root = Path(config_dir) / "cache"
        try:
            if not _is_link(cache_root) and cache_root.is_dir():
                # 1. cache/transcript_index/<sid>.* (.json, .snapshot, .log, .build.lock,
                #    .publish.lock). Acquire non-blocking locks in build -> publish order
                #    (matching ``transcript_index.refresh_index``) before unlinking
                #    companions and the lock files while held; leave untouched if busy.
                ti_dir = cache_root / "transcript_index"
                if not _is_link(ti_dir) and ti_dir.is_dir():
                    prefix = f"{session_id}."
                    ti_build_lock = ti_dir / f"{session_id}.build.lock"
                    ti_publish_lock = ti_dir / f"{session_id}.publish.lock"
                    ti_lock_names = frozenset({ti_build_lock.name, ti_publish_lock.name})
                    with _try_cache_flock(cache_root, ti_build_lock) as build_ok:
                        if build_ok:
                            with _try_cache_flock(cache_root, ti_publish_lock) as publish_ok:
                                if publish_ok:
                                    try:
                                        with os.scandir(ti_dir) as entries:
                                            for entry in entries:
                                                if (
                                                    entry.name.startswith(prefix)
                                                    and entry.name not in ti_lock_names
                                                ):
                                                    _unlink_cache_file(cache_root, Path(entry.path))
                                    except OSError:
                                        pass
                                    _unlink_cache_file(cache_root, ti_publish_lock)
                                    _unlink_cache_file(cache_root, ti_build_lock)
                                else:
                                    logger.debug(
                                        "session cleanup: left transcript_index sidecars for %s "
                                        "in place (publish lock busy or unopenable)",
                                        session_id,
                                    )
                        else:
                            logger.debug(
                                "session cleanup: left transcript_index sidecars for %s "
                                "in place (build lock busy or unopenable)",
                                session_id,
                            )
                    # 2. Files inside cache/transcript_index/read-models/<sid>/.
                    #    Acquire non-blocking exclusive flock on ``.build.lock`` before
                    #    unlinking companions and ``.build.lock`` while held; leave the
                    #    directory untouched if busy.
                    rm_dir = ti_dir / "read-models" / session_id
                    if not _is_link(rm_dir) and rm_dir.is_dir():
                        rm_lock = rm_dir / ".build.lock"
                        with _try_cache_flock(cache_root, rm_lock) as rm_ok:
                            if rm_ok:
                                try:
                                    with os.scandir(rm_dir) as entries:
                                        for entry in entries:
                                            if entry.name != rm_lock.name:
                                                _unlink_cache_file(cache_root, Path(entry.path))
                                except OSError:
                                    pass
                                _unlink_cache_file(cache_root, rm_lock)
                            else:
                                logger.debug(
                                    "session cleanup: left read-model sidecars for %s "
                                    "in place (.build.lock busy or unopenable)",
                                    session_id,
                                )
                # 3. cache/transcript_prefix/<sid>.prefix.v1.bin
                _unlink_cache_file(
                    cache_root,
                    cache_root / "transcript_prefix" / f"{session_id}.prefix.v1.bin",
                )
                # 4. cache/cold_replay/<sid>.json
                _unlink_cache_file(cache_root, cache_root / "cold_replay" / f"{session_id}.json")
                # 5. Files inside cache/decompressed/<sid>/
                _drop_cache_dir_files(cache_root, cache_root / "decompressed" / session_id)
                # 6. Fallback for cache/code_requests/<sid>.json and .dirty/<sid>.json
                _unlink_cache_file(cache_root, cache_root / "code_requests" / f"{session_id}.json")
                _unlink_cache_file(
                    cache_root, cache_root / "code_requests" / ".dirty" / f"{session_id}.json"
                )
        except Exception:  # noqa: BLE001 — best effort, see the docstring
            logger.debug("session cleanup: could not drop derived cache sidecars", exc_info=True)
    try:
        from local_operator.wakes import spooled as spooled_store
        from local_operator.wakes.lock import (
            WakeLockBusy,
            WakeLockUnavailable,
            WakeWriteLock,
        )

        if spooled_store.spooled_path(config_dir, session_id).exists():
            spooled_store.clear_spooled_turn(config_dir, session_id)
        spooled_directory = spooled_store.spooled_dir(config_dir)
        lock_file = spooled_directory / spooled_store.lock_name(session_id)
        if lock_file.exists():
            holder = WakeWriteLock(
                spooled_directory,
                name=spooled_store.lock_name(session_id),
                timeout_s=0.0,
            )
            try:
                with holder:
                    lock_file.unlink()
            except (WakeLockBusy, WakeLockUnavailable):
                logger.debug(
                    "session cleanup: left the spool lock for %s in place (busy or unopenable)",
                    session_id,
                )
    except FileNotFoundError:
        pass
    except Exception:  # noqa: BLE001 — best effort, see the docstring
        logger.debug("session cleanup: could not drop the spooled-wake sidecars", exc_info=True)


class HandOffOutcome(NamedTuple):
    """What :func:`hand_off_session_dir` did, and WHY when it did not.

    ``handed`` is the bool the callers used to get back wholesale. ``reason`` is a
    short human cause, never a code: it is what the refusal sentence shows the
    person reading it ("this device could not hand <id> away (<reason>), so
    nothing was moved"), and a caller that only logged a bare ``False`` left them
    with a refusal that named the step and not the cause (QA round 1, Q-4). It is
    also logged here, so this device's relay log carries the same words.
    """

    handed: bool
    reason: str


def hand_off_session_dir(
    target: Path,
    *,
    config_dir: Path,
    reason: str,
    actor: str,
    title: str = "",
) -> HandOffOutcome:
    """Atomically take a session directory OUT of the store, then delete it.

    THE COMMIT POINT OF A MESH MOVE (``docs/design/mesh-move-outcome.md`` clause 1).
    ``_source_commit`` used to write the tombstone first and delete afterwards, and a
    delete that the guards refused still answered ``committed`` — so the destination
    adopted a second copy of an id the source still listed, which is exactly the
    state INV-1 exists to prevent (measured on a real two-device run). The rename
    below is what makes "exactly one copy" atomic: from it on, no scanner, listing,
    picker or resume on this device can see a live conversation for the id, and it
    happens BEFORE the tombstone tells the destination anything.

    ORDER, and each step's failure has its own meaning:

    1. ``handed=True`` when ``target`` is already absent. That IS the desired
       post-state — a retry after a crash between the rename and the tombstone must
       not be read as a failure to hand the directory away.
    2. The same :func:`_refusal` guard :func:`remove_session_dir` uses. A directory
       this module may not touch is left exactly where it is and the caller rolls
       the move back.
    3. The cleanup-log record, BEFORE the rename (as the removal path does), so a
       process that dies mid-handoff still leaves a receipt naming the policy and
       the reason. A record that cannot be written refuses: a handoff nobody can
       describe afterwards is the incident shape this module exists to prevent.
    4. The rename into ``<config>/network/handed-away/`` on the same filesystem, so
       it is atomic. A failure HERE means the caller's move has not committed and
       must roll back; it is reported as ``handed=False`` with the ``OSError`` in
       the reason, never raised, so every caller has ONE shape to handle. Everything
       after is cleanup.
    5. Best-effort deletion of the quarantined tree by the one bounded removal. A
       failure logs and leaves the tree for :func:`sweep_handed_away` — it must not
       fail a move whose commit has already landed.

    ``mark_store`` is called here for the reason ``_remove_handed_away`` documents:
    a device that ADOPTED a session over the mesh may never have created one, so its
    store carries no marker and every guard below would refuse. This is the product
    path that decided the conversation lives here, which is the same authority
    ``session_factory`` and ``_promote`` exercise when they mark a store.
    """
    target = Path(target)
    if not target.exists():
        return HandOffOutcome(True, "the directory was already gone")
    mark_store(target.parent)
    refusal = _refusal(target, Path(config_dir))
    if refusal:
        logger.warning(
            "session cleanup: REFUSED to hand %s away: %s (policy=%s reason=%s actor=%s)",
            target,
            refusal,
            MESH_MOVE_POLICY,
            reason,
            actor,
        )
        return HandOffOutcome(False, f"the store guard refused: {refusal}")
    try:
        contents: dict[str, Any] = measure_session_dir(target)
    except Exception as exc:  # noqa: BLE001 — the decision is the guards'
        contents = {"contents_error": f"{type(exc).__name__}: {exc}"}
    record = {
        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "session": target.name,
        "title": title,
        "policy": MESH_MOVE_POLICY,
        "reason": reason,
        "actor": actor,
        "pid": os.getpid(),
        "path": os.fspath(target.absolute()),
        **contents,
    }
    if not _append_cleanup_log(target.parent, record):
        logger.error(
            "session cleanup: REFUSED to hand %s away: its receipt could not be written to %s",
            target,
            target.parent / CLEANUP_LOG_NAME,
        )
        return HandOffOutcome(False, "its receipt could not be written")
    quarantine_root = Path(config_dir) / "network" / HANDED_AWAY_DIRNAME
    quarantine = quarantine_root / f"{target.name}.{time.time_ns()}.{os.urandom(4).hex()}"
    from local_operator.guardrails.removals import observe

    removal = observe(target, state_root=Path(config_dir), session_directory=True)
    try:
        quarantine_root.mkdir(parents=True, exist_ok=True)
        # 0700: the tree it holds is a whole conversation on its way out — same user
        # only, and the name it is filed under carries a pid-independent token so two
        # handoffs in one nanosecond tick cannot collide.
        os.chmod(quarantine_root, 0o700)
        # THE COMMIT. Nothing has been told to anybody yet, so a failure here is a
        # refusal the caller rolls back from — never a raise, so both callers (the
        # live commit and the crash recovery) word it the same way.
        os.replace(target, quarantine)
    except OSError as exc:
        logger.warning(
            "session cleanup: REFUSED to hand %s away: the directory could not be renamed: %s",
            target,
            exc,
        )
        return HandOffOutcome(False, f"the directory could not be renamed: {exc}")
    logger.warning(
        "session cleanup: handed %s away to %s; policy=%s reason=%s actor=%s "
        "bytes=%s entries=%s transcript_bytes=%s (record: %s)",
        target.name,
        quarantine,
        MESH_MOVE_POLICY,
        reason,
        actor,
        contents.get("bytes", "?"),
        contents.get("entries", "?"),
        contents.get("transcript_bytes", "?"),
        target.parent / CLEANUP_LOG_NAME,
    )
    try:
        _audited_rmtree(quarantine, Path(config_dir), moved_from=removal)
    except OSError:
        logger.warning(
            "session cleanup: %s was quarantined but could not be deleted; "
            "sweep_handed_away will remove it once it ages out",
            quarantine,
            exc_info=True,
        )
    else:
        # A surviving quarantine is still this device's copy; the sidecars
        # remain useful for recovery until physical removal succeeds.
        _drop_session_sidecars(Path(config_dir), target.name)
    return HandOffOutcome(True, "")


def sweep_handed_away(config_dir: Path, *, max_age_s: float = HANDED_AWAY_MAX_AGE_S) -> list[str]:
    """Delete quarantined handoffs older than ``max_age_s``. Never raises.

    The BACKSTOP for :func:`hand_off_session_dir`'s best-effort deletion: a tree
    that could not be removed at commit time sits outside ``sessions/`` where no
    reader can mistake it for a live conversation, so leaving it is safe and
    removing it later is housekeeping. Age, not presence, decides: the window has
    to be long enough that an operator recovering a bad move can still find the
    bytes by hand (a day), and short enough that a stuck deletion cannot grow
    without bound.

    Called from the relay's start-up recovery and from ``reconcile``'s entry. Both
    are best-effort by contract, so a failure here is logged at debug and the entry
    stays for the next hour's attempt.
    """
    root = Path(config_dir) / "network" / HANDED_AWAY_DIRNAME
    swept: list[str] = []
    # The quarantine lives OUTSIDE sessions/ but INSIDE the store's config dir, so
    # the gate is asked about the config dir (review round 1, m-1). A test process
    # may not sweep the operator's real handoff quarantine: those trees are whole
    # conversations on their way out, and the 24 h age bound is not a substitute
    # for "this process has no business here".
    live_test_run = _live_config_refusal(config_dir)
    if live_test_run is not None:
        logger.warning(
            "session cleanup: REFUSED to sweep %s (%s); nothing was removed",
            root,
            live_test_run,
        )
        return swept
    try:
        children = list(root.iterdir())
    except OSError:
        return swept
    cutoff = time.time() - max_age_s
    for child in children:
        try:
            if child.stat().st_mtime >= cutoff:
                continue
        except OSError:
            continue
        try:
            _audited_rmtree(child, config_dir)
        except OSError:
            logger.debug("session cleanup: could not sweep %s", child, exc_info=True)
            continue
        swept.append(child.name)
    return swept


#: Where a REFUSED mesh recovery's partial copy is parked
#: (``<config>/network/quarantine/``) by :func:`quarantine_staged_recovery`.
#: Kept, never swept: the tree is evidence of what a peer sent. Spelled here AND
#: as ``network.sync.QUARANTINE_DIRNAME`` (sync's readers predate this helper);
#: ``test_mesh_origin_relay`` asserts the two agree.
QUARANTINE_DIRNAME = "quarantine"

#: ``renameat2(2)``'s RENAME_NOREPLACE (Linux) and ``renamex_np(2)``'s
#: RENAME_EXCL (macOS): the kernel refuses the rename if the destination exists,
#: atomically. Plain ``rename(2)`` silently REPLACES an empty destination
#: directory, so an exists-check alone leaves a window.
_AT_FDCWD = -100
_RENAME_NOREPLACE = 1
_RENAME_EXCL = 0x4


def _noreplace_rename_call() -> Callable[[bytes, bytes], int] | None:
    """The platform's atomic no-replace rename, or ``None`` where it has none."""
    # Only Linux and macOS expose a kernel no-replace rename; on Windows there is
    # none to look for and ``ctypes.CDLL(None)`` raises TypeError there, so do not
    # even load libc (the same guard as network/addresses._libc, issue #5783).
    if not (sys.platform.startswith("linux") or sys.platform == "darwin"):
        return None
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
    except (OSError, ImportError, AttributeError, TypeError):
        return None
    if sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        fn = libc.renameat2
        return lambda src, dst: fn(_AT_FDCWD, src, _AT_FDCWD, dst, _RENAME_NOREPLACE)
    if sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        fn = libc.renamex_np
        return lambda src, dst: fn(src, dst, _RENAME_EXCL)
    return None


def _rename_noreplace(src: Path, dst: Path) -> None:
    """Rename ``src`` to ``dst``, refusing (``FileExistsError``) if ``dst`` exists.

    A RENAME, never a copy-and-delete: nothing is removed. Atomic no-replace via
    the kernel where available. Where it is not (another OS, an old libc, or a
    filesystem answering ENOSYS/EINVAL/ENOTSUP), it falls back to an
    ``lexists`` check then ``os.rename``. That is safe enough HERE because the
    only caller holds the source's claim and the destination is a fresh name in
    a config-private directory nothing else writes to.
    """
    call = _noreplace_rename_call()
    if call is not None:
        import ctypes

        if call(os.fsencode(src), os.fsencode(dst)) == 0:
            return
        err = ctypes.get_errno()
        if err not in (errno.ENOSYS, errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP):
            raise OSError(err, os.strerror(err), os.fspath(src), None, os.fspath(dst))
    if os.path.lexists(dst):
        raise FileExistsError(errno.EEXIST, "destination exists", os.fspath(dst))
    os.rename(src, dst)


def quarantine_claimed_session_dir(
    target: Path,
    *,
    config_dir: Path,
    created: tuple[int, int] | None,
    reason: str,
    actor: str,
) -> Path | None:
    """Rename a session directory THIS CALL created, and still claims, out of the store.

    HISTORY: since security review #4403 r2 (S2) ``sync.promote_replica`` builds
    its copy off the store and refuses through :func:`quarantine_staged_recovery`
    instead; this guard stays for any claimed in-store tree and keeps its tests.

    WHY THIS EXISTS. ``sync.promote_replica`` created and claimed
    ``sessions/<new_id>``, then copies a peer's replica into it. When the import
    door refuses that copy (origin-stamp downgrade failure, a mismatched content
    digest), the partial tree must leave ``sessions/``: it may still hold stamps
    reading ``verified: true``, and every listing would offer it as a
    conversation. It is NOT deleted: the mesh layer never deletes, and the tree is
    evidence of what a peer sent. That is why neither :func:`hand_off_session_dir`
    (renames, then deletes) nor :func:`remove_fresh_session_dir` (deletes) fits.

    THE SECURITY BAR (guardrails owner, PR #4169). Every point is checked here,
    and ANY mismatch refuses, leaving the tree exactly where it is and still
    claimed:

    1. A rename only (:func:`_rename_noreplace`). Nothing is ever removed except
       the claim FILE, and only once the tree has landed.
    2. The source is the directory this call created, still claimed:
       - ``created`` is the ``(st_dev, st_ino)`` the caller recorded right after
         creating it, and the ``lstat`` of ``target`` must match it (a name alone
         proves nothing);
       - ``target/.session.pid`` must name ``os.getpid()``;
       - there must be no ``.execution-lease``;
       - ``target`` must be a real, direct child of ``<config>/sessions``.
    3. The destination is ``<config>/network/quarantine/<name>``, with no
       overwrite:
       - the holding dir must resolve to exactly that path (no symlinked
         detour);
       - a destination that already exists is refused, atomically where the
         kernel allows it.
       After the rename, the landing's inode is checked against ``created``. A
       mismatch (something swapped the source between check and rename) is
       renamed back and reported as a refusal.

    The move happens WHILE CLAIMED (review R2-2): the claim travels with the
    tree, so no unclaimed copy is ever visible under ``sessions/``.

    Returns:
    - the landing path once the tree has left ``sessions/``;
    - ``target`` itself when nothing is there (the desired post-state);
    - ``None`` on any refusal or rename failure. This is logged, never raised:
      the caller is already propagating its own refusal and only needs to know
      whether the claim stays.
    """
    target = Path(target)
    if not os.path.lexists(target):
        return target
    config_root = Path(config_dir)
    holding = config_root / "network" / QUARANTINE_DIRNAME
    landing = holding / target.name
    try:
        if created is None:
            raise OSError("no creation identity was recorded")
        st = os.lstat(target)
        if not stat.S_ISDIR(st.st_mode):
            raise OSError("not a real directory")
        if (st.st_dev, st.st_ino) != tuple(created):
            raise OSError("not the directory this call created (inode mismatch)")
        store = (config_root / SESSIONS_DIRNAME).resolve(strict=True)
        if target.resolve(strict=True).parent != store:
            raise OSError("not a direct child of the session store")
        if os.path.lexists(target / ".execution-lease"):
            raise OSError("a lease owns it")
        claimant = (target / LIVE_MARKER_NAME).read_text(encoding="utf-8").strip()
        if claimant != str(os.getpid()):
            raise OSError(f"claimed by {claimant or 'nobody'}, not this process")
        holding.mkdir(parents=True, exist_ok=True)
        expected_holding = config_root.resolve(strict=True) / "network" / QUARANTINE_DIRNAME
        if _is_link(holding) or holding.resolve(strict=True) != expected_holding:
            raise OSError("the quarantine directory is not where it should be")
        if os.path.lexists(landing):
            raise FileExistsError(errno.EEXIST, "destination exists", os.fspath(landing))
    except OSError as exc:
        logger.warning(
            "session cleanup: REFUSED to quarantine %s (%s); reason=%s actor=%s",
            target,
            exc,
            reason,
            actor,
        )
        return None
    try:
        _rename_noreplace(target, landing)
    except OSError as exc:
        logger.error(
            "session cleanup: could not quarantine %s (%s); its claim is kept; reason=%s actor=%s",
            target,
            exc,
            reason,
            actor,
        )
        return None
    try:
        moved = os.lstat(landing)
        swapped = (moved.st_dev, moved.st_ino) != tuple(created)
    except OSError:
        swapped = True
    if swapped:
        # Something replaced the source between the checks and the rename. Put
        # back whatever was moved (no-replace, so nothing is clobbered) and refuse.
        try:
            _rename_noreplace(landing, target)
        except OSError:
            logger.exception("session cleanup: could not restore %s after a swap", target)
        logger.error(
            "session cleanup: REFUSED to quarantine %s (it changed during the move); "
            "reason=%s actor=%s",
            target,
            reason,
            actor,
        )
        return None
    logger.warning(
        "session cleanup: quarantined %s to %s; reason=%s actor=%s",
        target.name,
        landing,
        reason,
        actor,
    )
    # ``retention.release_session`` only acts under ``sessions/``, so the claim
    # that travelled with the tree is dropped here, at its landing. Best-effort:
    # a stale claim outside the store protects nothing and harms nothing.
    try:
        (landing / LIVE_MARKER_NAME).unlink()
    except OSError:
        pass
    return landing


#: Where ``sync.promote_replica`` builds a recovered copy before publishing it:
#: ``<config>/network/staging/<new_id>``, the same off-store root a move stages into.
_RECOVERY_STAGING_PARTS: tuple[str, ...] = ("network", "staging")


def _verified_recovery_staging(staging: Path, config_root: Path, created: Any) -> None:
    """Raise ``OSError`` unless ``staging`` is the recovery's own staged directory.

    The same identity proof :func:`quarantine_claimed_session_dir` uses — a name alone
    proves nothing — applied to the off-store staging root: a real directory (not a
    link), whose ``(st_dev, st_ino)`` is the one the caller recorded when it created
    it, and a direct child of ``<config>/network/staging`` resolved without detours.
    """
    if created is None:
        raise OSError("no creation identity was recorded")
    st = os.lstat(staging)
    if not stat.S_ISDIR(st.st_mode):
        raise OSError("not a real directory")
    if (st.st_dev, st.st_ino) != tuple(created):
        raise OSError("not the directory this call created (inode mismatch)")
    expected = config_root.resolve(strict=True).joinpath(*_RECOVERY_STAGING_PARTS)
    if staging.resolve(strict=True).parent != expected:
        raise OSError("not a direct child of the network staging root")


def _rename_proven(src: Path, dst: Path, created: Any) -> None:
    """No-replace rename, then prove the landing is the inode that was checked.

    A swap between the checks and the rename is renamed back (no-replace, so
    nothing is clobbered) and raised, exactly as the quarantine does.
    """
    _rename_noreplace(src, dst)
    try:
        moved = os.lstat(dst)
        swapped = (moved.st_dev, moved.st_ino) != tuple(created)
    except OSError:
        swapped = True
    if swapped:
        try:
            _rename_noreplace(dst, src)
        except OSError:
            logger.exception("session cleanup: could not restore %s after a swap", src)
        raise OSError(f"{src} changed during the rename")


def publish_staged_recovery(
    staging: Path, *, config_dir: Path, created: Any, session_id: str
) -> Path:
    """Make a recovered replica visible as ``sessions/<session_id>`` in ONE rename.

    WHY (security review #4403 r2, S2). ``sync.promote_replica`` used to copy a
    replica straight into its final ``sessions/<new_id>`` and only then lower the
    stamps, contain the peer-authored ``cwd.json`` and write the import stamp. For
    that whole window a reader saw a local-looking session: an unremapped owner path
    as its cwd, and checkpoint rows with no stamp saying they came from elsewhere.
    The recovery now builds the copy in ``<config>/network/staging/<new_id>`` (off
    the store, like a move's staging) with all of that already in place, and this
    publishes it whole.

    The bar is :func:`quarantine_claimed_session_dir`'s, adapted to the direction:
    a rename only, never a replace (an id that now exists refuses); the source is
    proved by inode to be the directory the caller created, a direct child of the
    staging root; the landing is re-proved after the rename. Raises ``OSError`` on
    any refusal, leaving the staged copy where it is for the caller to quarantine.
    """
    config_root = Path(config_dir)
    staging = Path(staging)
    _verified_recovery_staging(staging, config_root, created)
    if not session_id or os.sep in session_id or session_id in (".", ".."):
        raise OSError(f"unsafe session id {session_id!r}")
    store = config_root / SESSIONS_DIRNAME
    store.mkdir(parents=True, exist_ok=True)
    if _is_link(store) or store.resolve(strict=True) != (
        config_root.resolve(strict=True) / SESSIONS_DIRNAME
    ):
        raise OSError("the session store is not where it should be")
    landing = store / session_id
    _rename_proven(staging, landing, created)
    logger.info("session cleanup: published recovered session %s", session_id)
    return landing


def quarantine_staged_recovery(
    staging: Path, *, config_dir: Path, created: Any, reason: str, actor: str
) -> Path | None:
    """Move a REFUSED recovery's staged copy to ``<config>/network/quarantine/<name>``.

    The staged copy never reached ``sessions/`` (:func:`publish_staged_recovery`),
    so it is no hazard to listings; it is moved anyway because it is evidence of
    what a peer sent and the staging sweep (``mobility.sweep_staging``) would
    eventually delete it — the mesh layer keeps a refused recovery, as before S2.
    A rename only, the source proved by inode; never raises. Returns the landing,
    ``staging`` itself when nothing is there, or ``None`` on refusal (logged; the
    copy then stays off-store in staging).
    """
    staging = Path(staging)
    if not os.path.lexists(staging):
        return staging
    config_root = Path(config_dir)
    holding = config_root / "network" / QUARANTINE_DIRNAME
    landing = holding / staging.name
    try:
        _verified_recovery_staging(staging, config_root, created)
        holding.mkdir(parents=True, exist_ok=True)
        expected_holding = config_root.resolve(strict=True) / "network" / QUARANTINE_DIRNAME
        if _is_link(holding) or holding.resolve(strict=True) != expected_holding:
            raise OSError("the quarantine directory is not where it should be")
        _rename_proven(staging, landing, created)
    except OSError as exc:
        logger.warning(
            "session cleanup: REFUSED to quarantine staged %s (%s); reason=%s actor=%s",
            staging,
            exc,
            reason,
            actor,
        )
        return None
    logger.warning(
        "session cleanup: quarantined %s to %s; reason=%s actor=%s",
        staging.name,
        landing,
        reason,
        actor,
    )
    return landing


def remove_fresh_session_dir(
    target: Path,
    *,
    config_dir: Path,
    policy: str,
    reason: str,
    actor: str,
    title: str = "",
) -> bool:
    """Remove a session directory THIS PROCESS just minted, receipt included.

    The two create paths that can fail after ``mkdir`` (a desktop wake whose arm
    fails, Aida's and the Librarian's failed first build) used a literal
    ``shutil.rmtree`` and left no trace at all. This is their audited shape.

    WHY NOT :func:`remove_session_dir`: that remover refuses a store without
    :data:`STORE_MARKER_NAME`, and ``mark_store``'s contract forbids cleanup
    from marking its own target — so the store a fresh draft lives in (one that
    has never had a session built in it) carries no marker, exactly where this
    call is needed. This function keeps every other refusal and adds the one
    identity proof the call sites relied on, checked HERE so a future caller
    cannot skip it: there is NO TRANSCRIPT. That window is between ``mkdir``
    and the first transcript append; a real conversation can never be inside it.

    The receipt is the same content receipt :func:`remove_session_dir` writes,
    with the caller's policy (``wake-rollback`` / ``failed-create``), and it is
    written BEFORE the removal: a directory whose receipt cannot be written is
    left alone, so the failure mode is a stray empty directory, never an
    unlogged loss.
    """
    try:
        if _is_link(target):
            logger.warning("session cleanup: REFUSED to remove fresh %s (symlink)", target)
            return False
        resolved = target.resolve(strict=True)
    except OSError:
        return False
    sessions_dir = resolved.parent
    try:
        expected = (Path(config_dir) / SESSIONS_DIRNAME).resolve(strict=True)
    except OSError:
        logger.warning(
            "session cleanup: REFUSED to remove fresh %s (config store cannot be resolved)",
            target,
        )
        return False
    if sessions_dir != expected:
        logger.warning(
            "session cleanup: REFUSED to remove fresh %s (not this config dir's store)", target
        )
        return False
    # Same test-run gate as :func:`remove_session_dir` (review round 1, m-1): a
    # just-minted directory is still a store directory, and the incident class
    # this guard exists for does not care whether the session had a transcript yet.
    live_test_run = _live_store_refusal(sessions_dir)
    if live_test_run is not None:
        logger.warning(
            "session cleanup: REFUSED to remove fresh %s (%s); policy=%s reason=%s",
            target,
            live_test_run,
            policy,
            reason,
        )
        return False
    if not resolved.is_dir():
        return False
    # THE IDENTITY PROOF: nothing durable has been written yet. A transcript,
    # even a zero-byte one another writer created, means the directory is no
    # longer the one this request left empty.
    try:
        # ``transcript_state``, not a stat of the plain name: an archived
        # transcript is still a transcript, AND an unreadable directory is not
        # proof of absence — this is the identity proof the whole removal rests
        # on, and either misreading lets a real conversation be deleted.
        state = compression.transcript_state(resolved)
        if state == compression.TRANSCRIPT_UNREADABLE:
            logger.warning(
                "session cleanup: REFUSED to remove fresh %s (its contents cannot be read)",
                resolved.name,
            )
            return False
        if state == compression.TRANSCRIPT_PRESENT:
            logger.warning(
                "session cleanup: REFUSED to remove fresh %s (a transcript exists)",
                resolved.name,
            )
            return False
    except OSError:
        return False
    try:
        held = hold_for(sessions_dir, resolved.name)
    except HoldsUnreadable as exc:
        logger.error(
            "session cleanup: REFUSED to remove fresh %s (operator holds unreadable: %s)",
            resolved.name,
            exc,
        )
        return False
    if held is not None:
        logger.warning(
            "session cleanup: REFUSED to remove fresh %s (held by the operator: %s)",
            resolved.name,
            held.get("reason") or "no reason recorded",
        )
        return False
    try:
        contents: dict[str, Any] = measure_session_dir(resolved)
    except Exception as exc:  # noqa: BLE001 — see remove_session_dir
        contents = {"contents_error": f"{type(exc).__name__}: {exc}"}
    record = {
        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "session": resolved.name,
        "title": title,
        "policy": policy,
        "reason": reason,
        "actor": actor,
        "pid": os.getpid(),
        "path": os.fspath(resolved),
        **contents,
    }
    if not _append_cleanup_log(sessions_dir, record):
        logger.error(
            "session cleanup: REFUSED to remove fresh %s: its receipt could not be written to %s",
            resolved.name,
            sessions_dir / CLEANUP_LOG_NAME,
        )
        return False
    logger.warning(
        "session cleanup: removing fresh %s; policy=%s reason=%s actor=%s bytes=%s entries=%s "
        "(record: %s)",
        resolved.name,
        policy,
        reason,
        actor,
        contents.get("bytes", "?"),
        contents.get("entries", "?"),
        sessions_dir / CLEANUP_LOG_NAME,
    )
    _audited_rmtree(resolved, config_dir)
    return True


#: Caps for :func:`_widen_for_removal`, mirroring the scratchpad search's style
#: (``delegated_retention.SCRATCH_MAX_DEPTH``/``_ENTRIES``). The measured shape
#: reaches depth 8-9 (a pytest tmpdir chain whose 0000 ``guard`` holds a file),
#: so the depth clears real nesting with margin; past either cap nothing more is
#: widened and the retry simply fails closed, exactly as before the walk.
WIDEN_MAX_DEPTH = 16
WIDEN_MAX_ENTRIES = 20_000


def _widen_owner_mode(path: str, owner_bits: int) -> bool:
    """Add ``S_IRWXU`` to ``path`` when ``owner_bits`` are missing; True if so.

    Never raises: a failed stat or chmod leaves the path as it was, and the
    retry that follows is the decider.
    """
    try:
        mode = os.lstat(path).st_mode
    except OSError:  # pragma: no cover — gone under the walk
        return False
    if mode & owner_bits == owner_bits:
        return False
    try:
        os.chmod(path, mode | stat.S_IRWXU)
    except OSError:
        logger.debug("session cleanup: could not widen %s for removal", path, exc_info=True)
        return False
    return True


def _widen_for_removal(root: Path) -> int:
    """Add missing owner bits under ``root`` so a mode-blocked removal can retry.

    WHY IT EXISTS. Some leftovers block the ``rmtree`` WALK itself, not any one
    removal: a directory without its owner read bit cannot be opened or listed,
    so the walk dies before it can even see the children — the measured second
    husk (live store ``30776a2dc9b8``) is exactly this, a pytest tmpdir chain
    whose deepest directory is mode 0000. A per-entry ``onexc`` retry cannot
    fix that shape (the walk never re-issues its open), so the modes are
    widened in place first and the walk is attempted once more.

    WHAT IT TOUCHES. Only paths under ``root`` — the directory this call has
    already committed to deleting, with the guards passed. Directories get
    ``S_IRWXU`` when any owner bit is missing (they need read to be listed and
    write+execute to be emptied); non-directories get it when the owner write
    bit is missing (the bit that blocks unlink on some platforms). The
    directory is widened BEFORE it is scanned: an unreadable directory cannot
    be listed, and its children can only be found after its own bits are back.
    Symlinks are skipped, never followed or chmod-ed through.

    BOUNDED, BEST EFFORT. At most :data:`WIDEN_MAX_DEPTH` levels deep and
    :data:`WIDEN_MAX_ENTRIES` entries examined; past either cap nothing further
    is widened. Every failure to stat, scan or chmod is swallowed (the
    caller's retry is the decider; a failure of THAT still propagates).
    Returns the number of paths actually widened, which the caller logs as one
    WARNING line.
    """
    widened = 0
    visited = 0
    stack: list[tuple[str, int]] = [(os.fspath(root), 0)]
    while stack:
        current, depth = stack.pop()
        if _widen_owner_mode(current, stat.S_IRWXU):
            widened += 1
        if depth >= WIDEN_MAX_DEPTH:
            continue
        try:
            with os.scandir(current) as entries:
                children = list(entries)
        except OSError:  # pragma: no cover — gone under the walk
            logger.debug(
                "session cleanup: could not scan %s while widening", current, exc_info=True
            )
            continue
        visited += len(children)
        if visited > WIDEN_MAX_ENTRIES:
            break
        for entry in children:
            try:
                if _is_link(entry):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    stack.append((entry.path, depth + 1))
                elif _widen_owner_mode(entry.path, stat.S_IWUSR):
                    widened += 1
            except OSError:  # pragma: no cover — a stat race under the scan
                logger.debug(
                    "session cleanup: could not inspect %s while widening",
                    entry.path,
                    exc_info=True,
                )
    return widened


def _audited_rmtree(target: Path, state_root: Path, *, moved_from: Any = None) -> None:
    from local_operator.guardrails.removals import audited_removal

    with audited_removal(
        target,
        source="session_cleanup",
        state_root=state_root,
        session_directory=True,
        moved_from=moved_from,
    ):
        _bounded_rmtree(target)


def _bounded_rmtree(target: Path) -> None:
    """Remove ``target`` with the bounded widen-and-retry discipline.

    THE ONE ``shutil.rmtree`` OF A DIRECTORY UNDER ``sessions/`` — pinned by
    ``tests/unit/session/test_no_session_deletion.py`` — and it has exactly
    two callers: :func:`remove_session_dir` (a session the guards cleared) and
    :func:`remove_scratchpad_entry` (a tree inside a pad, for the content
    pass). Read-only or no-permission leftovers inside the target (rig-created
    0555/0444 trees and 0000 dirs — the measured husk causes) are handled by
    two bounded phases: the ``onexc`` hook below widens and retries each
    single removal once, and a still-failing removal gets one pre-widen walk
    (``_widen_for_removal``) plus one further attempt; anything neither phase
    can clear still raises to the caller, exactly as a plain removal did.

    WHAT IT MAY WIDEN: only paths inside ``target`` — resolved HERE, so no
    caller can widen a containment root beyond what it asked to remove. A
    symlink candidate is skipped, never followed: ``chmod`` would reach its
    target, a path this call was never asked to touch (``update.py``'s
    sibling handler measured that).
    """
    try:
        resolved_root = target.resolve()
    except (OSError, RuntimeError):  # pragma: no cover — gone, or a loop
        # The shapes ``resolve()`` refuses here fail the removal below anyway;
        # this fallback only keeps the containment test meaningful while that
        # failure surfaces.
        resolved_root = target

    def _widen_and_retry(function: Callable[..., Any], path: str, error: BaseException) -> None:
        """``onexc`` hook for the removal below: widen, then retry ONCE.

        WHY IT EXISTS. Session scratchpads can contain read-only trees left by
        test rigs — measured on the live store, 2026-10-09: a 0555 directory
        holding a 0444 file (husks ``ebf4ed0639c6`` and ``30776a2dc9b8``). A
        plain removal deletes most of the target, then dies on the entry; for
        a session directory the record was already written, so the remainder
        (origin.json gone) can never be classified again — a partial husk no
        later pass can see.

        WHAT IT MAY TOUCH. Only paths inside ``resolved_root`` — the tree this
        call already selected for removal, with the guards passed — get their
        owner bits widened: ``unlink`` inside an unwritable directory needs
        the PARENT's write+execute bit, ``rmdir`` needs the parent's too, so
        both the failing path and its parent are candidates. A symlink
        candidate is skipped, never followed (``chmod`` would reach its
        target, a path this call was never asked to touch).

        FAIL CLOSED, BOUNDED. Only ``os.unlink``/``os.rmdir`` are re-issued;
        the other shapes ``rmtree`` reports cannot be re-issued with just a
        path, and letting them return would silently skip a subtree — a
        removal still failing after this hook takes the second phase
        (``_widen_for_removal``, then one further attempt), and only a failure
        of that reaches the caller exactly as the plain removal's did: an
        error is counted and the target stays on disk — nothing is suppressed.
        """
        for candidate in (Path(path).parent, Path(path)):
            try:
                if _is_link(candidate) or not candidate.resolve().is_relative_to(resolved_root):
                    continue
            except (OSError, RuntimeError):  # pragma: no cover — gone, or a loop
                continue
            try:
                os.chmod(candidate, os.stat(candidate).st_mode | stat.S_IRWXU)
            except OSError:
                logger.debug(
                    "session cleanup: could not widen %s for removal",
                    candidate,
                    exc_info=True,
                )
        if function is os.unlink or function is os.rmdir:
            # The one retry: a second failure propagates, by design.
            function(path)
        else:
            # Not re-issuable with just a path (see above): fail closed.
            raise error

    # ``onexc``, not ``onerror``: the non-deprecated spelling since 3.12 (the
    # type stubs flag ``onerror``), and what ``update.py``'s chmod-and-retry
    # handler already uses. The same guarded call is attempted at most twice —
    # still the module's single removal call site — with the bounded widen
    # walk in between for the shapes the hook cannot re-issue (``os.open``).
    for attempt in (1, 2):
        try:
            shutil.rmtree(target, onexc=_widen_and_retry)
            break
        except OSError:
            if attempt == 2:
                raise
            # One bounded second phase: a directory without its owner read bit
            # cannot be opened or listed at all, so per-entry retries can never
            # reach it — widen the modes in place first, then attempt the walk
            # once more. Past the caps nothing further is widened, and the
            # second failure propagates as the first would have.
            widened = _widen_for_removal(resolved_root)
            logger.warning(
                "session cleanup: widened %d path(s) inside %s; retrying the removal once",
                widened,
                target.name,
            )


def _scratchpad_refusal(target: Path, *, config_dir: Path | None, sessions_dir: Path) -> str | None:
    """Why :func:`remove_scratchpad_entry` must not touch ``target``; ``None`` if it may.

    Same discipline as :func:`_refusal`, scoped to pads: the target must not
    be a symlink (checked BEFORE any resolve — the only moment the check can
    fire, because ``resolve`` has erased the information by the time it
    returns); it must resolve STRICTLY INSIDE
    ``<sessions_dir>/<session>/scratchpad/`` — the session directory, the pad
    root itself, and anything outside the store are never removable here;
    ``sessions_dir`` must carry the store marker; and, when a ``config_dir``
    is given, it must be THAT config dir's store.
    """
    try:
        if _is_link(target):
            return "target is a symlink"
    except OSError:
        # An unreadable target lands here; ``resolve`` below refuses it with
        # its own reason, exactly as it did before this check existed.
        pass
    try:
        resolved = target.resolve(strict=True)
        store = sessions_dir.resolve(strict=True)
    except OSError:
        return "target or store does not exist or cannot be resolved"
    try:
        relative = resolved.relative_to(store)
    except ValueError:
        return f"target {resolved} is not inside the store {store}"
    parts = relative.parts
    if len(parts) < 3 or parts[1] != PAD_DIRNAME:
        return "not a path inside a session's scratchpad/ directory"
    if not store_marker_path(store).is_file():
        return f"store carries no {STORE_MARKER_NAME} marker"
    # The same test-run gate :func:`_refusal` applies, at the same point in the
    # order (before the config-dir comparison, so the more actionable sentence
    # wins when both are true). A pad's content is store data: a test process
    # pointed at the live config dir must not strip a live session's scratchpad
    # any more than it may delete the directory itself.
    live_test_run = _live_store_refusal(store)
    if live_test_run is not None:
        return live_test_run
    if config_dir is not None:
        try:
            expected = (config_dir / SESSIONS_DIRNAME).resolve()
        except OSError:
            return "config dir cannot be resolved"
        if store != expected:
            return f"store {store} is not this process's store {expected}"
    if not resolved.is_dir() and not resolved.is_file():
        return "not a file or directory"
    return None


def remove_scratchpad_entry(
    target: Path,
    *,
    config_dir: Path | None,
    sessions_dir: Path,
) -> bool:
    """Remove ONE file or tree inside a session's scratchpad: the content phase's remover.

    THE second — and last — removal shape in this module, reached only by the
    delegated class's content phase (``delegated_retention``), never by a
    user-facing command directly. Refuses unless :func:`_scratchpad_refusal`
    clears the target and logs the refusal at WARNING, like
    :func:`remove_session_dir`. The removal shape is decided by ``lstat``: a
    directory goes through :func:`_bounded_rmtree` (the shared widen-and-retry
    discipline — a 0555 rig-created tree inside a pad is a measured shape); a
    file goes through a plain ``os.unlink``. Files get no widen phase on
    purpose: the content pass removes a file only when shape+size+age passed,
    nothing here is mid-record (the session record is untouched by this
    pass), and a file that cannot be unlinked is left for a later pass to
    retry — so the failure raises to the caller, exactly as
    :func:`remove_session_dir`'s does, and is counted. Returns whether the
    entry was (or, in a dry run, would have been) removed; ``False`` for a
    refusal.
    """
    why_not = _scratchpad_refusal(target, config_dir=config_dir, sessions_dir=sessions_dir)
    if why_not is not None:
        logger.warning(
            "session cleanup: REFUSED to remove scratchpad entry %s (%s)", target, why_not
        )
        return False
    # Save parent directory timestamps BEFORE removal so emptying ``scratchpad/``
    # does not stamp ``scratchpad/``'s mtime to ``now`` (which would otherwise
    # hold an idle session as "pad edited within 12h" on the next sweep).
    parent = target.parent
    try:
        parent_st = os.lstat(parent)
        parent_ns: tuple[int, int] | None = (parent_st.st_atime_ns, parent_st.st_mtime_ns)
    except OSError:
        parent_ns = None
    mode = os.lstat(target).st_mode
    if stat.S_ISDIR(mode):
        _audited_rmtree(target, config_dir or sessions_dir.parent)
    else:
        os.unlink(target)
    if parent_ns is not None:
        try:
            os.utime(parent, ns=parent_ns)
        except OSError:
            pass
    return True


#: The record ``policy`` string for a delete the USER asked for, as opposed to
#: one of the automatic limits. It is what tells the two apart in the cleanup
#: log, which is the only durable record either of them leaves.
EXPLICIT_DELETE_POLICY = "explicit-delete"

#: The record ``policy`` string for a directory this device handed to another
#: device over the mesh (``network/mobility.py``, the move's commit). It gets its
#: own value rather than reusing ``EXPLICIT_DELETE_POLICY`` because the two answer
#: different questions in an incident: an explicit delete is a person destroying
#: their own copy, while this one means **the conversation was not destroyed at
#: all** — it is now on the device the tombstone names. A shared policy string
#: would make the cleanup log unable to tell "deleted" from "moved", which is the
#: one distinction an operator recovering a lost session needs from that file.
MESH_MOVE_POLICY = "mesh-move"

#: The record ``policy`` string for a directory the mesh cleared so a VERIFIED
#: copy could land (``network/mobility.py``'s ``_promote``): a BARE REMNANT — no
#: transcript, no stamp, only a reader's leftover birth sidecar — that the
#: recall would otherwise strand on. Its own value for the same reason
#: ``MESH_MOVE_POLICY`` has one: the record must say what was actually removed,
#: and a remnant is neither a move (no session moved) nor a delete (no
#: conversation was destroyed — there was never a conversation in it).
MESH_REMNANT_POLICY = "mesh-remnant"

#: The user-facing sentence for each hard guard an explicit delete can be
#: refused by, keyed by the reason :func:`_guard` returns.
#:
#: ONE SENTENCE PER GUARD rather than one blanket refusal, because the remedies
#: differ: a running session is stopped, an armed wake is cancelled from the
#: conversation or its entry file, unread mail is read by reopening. Every
#: sentence names an action the user can actually take — review round 1 and UX
#: round 1 both found sentences naming doors that did not exist. The mapping is
#: closed on purpose — a reason it does not carry still refuses through the
#: fallback below, so a guard added to :func:`_guard` later cannot quietly become
#: a condition the user is allowed to delete through. That direction is the whole
#: safety property here: every path that does not
#: positively clear is a refusal.
_GUARD_REFUSALS: dict[str, str] = {
    "claimed by a live process": (
        "That conversation is open in a running session. Stop it before deleting it."
    ),
    "leased by a live process": (
        "That conversation is open in a running session. Stop it before deleting it."
    ),
    "has an armed wake": (
        # THE REMEDY HAS TO EXIST SOMEWHERE THE USER CAN REACH (UX round 1, U1).
        # "Cancel the wake before deleting it" named an action with no surface:
        # the composer offers no wake command, the wake band lists schedules with
        # no cancel action or binding, and `lop wake`'s own copy says there is no
        # cancel (`cli.py` names the entry FILE for the same reason, round 3
        # D20). The two doors that do exist are the conversation itself — the
        # model-facing `wake` tool cancels by schedule id, so asking is an action
        # a user can take — and the index entry, which is the same file remedy
        # the CLI's ghost row already names.
        #
        # ``{wake_file}`` IS RESOLVED AND STORE-RELATIVE (design round 2, D8;
        # desktop QA round 4, Q14). The sentence first printed a literal
        # ``<session-id>`` template on a screen where the app holds the id and
        # prints it elsewhere (the rehearsal one keystroke earlier says
        # ``(c3d4e5f6a1b2)``), so a user was told to delete a file whose name they
        # had to go and find. Resolving it to a machine-ABSOLUTE path fixed that
        # finding and broke a different rule: this sentence is read inside a
        # confirmation dialog for a conversation the user is looking at, and an
        # absolute path leaks the layout of the host and reads as an internal
        # detail. ``wakes/<id>.json`` is the form the CLI's own ghost row uses, so
        # the family reads in one register, and the id stays resolved so the door
        # is addressable without a template.
        "That conversation has a wake armed for it. Reopen it and ask it to cancel "
        "the wake, or delete its {wake_file} entry, before deleting it."
    ),
    "has unread spooled mail": (
        # "Read them" named no way to read them (UX round 1, U4). The spool
        # drains once, at open (`inbox.drain_inbox`), and no command reads
        # another conversation's inbox — so reopening that conversation IS the
        # action, and it is the one this names.
        "That conversation has unread messages waiting. Reopen it to read them "
        "before deleting it."
    ),
    "has an armed monitor": (
        # The wake sentence's twin, with the SAME two doors: the conversation
        # (the model-facing ``monitor`` tool cancels by id) and the index entry
        # file, resolved store-relative like ``{wake_file}``.
        "That conversation has a monitor armed for it. Reopen it and ask it to "
        "cancel the monitor, or delete its {monitor_file} entry, before "
        "deleting it."
    ),
    # A HOLD IS NOT AN UNKNOWN (review round 1, M6): the fallback says "could
    # not be checked", which is false — it was checked and the operator's own
    # record is the answer. The remedy is the one command that clears it,
    # resolved to this session id so the door is addressable.
    "held by the operator": (
        "That conversation is held as a value you asked to keep. Release the hold "
        "with `lop sessions unhold {session_id} --reason ...` before deleting it."
    ),
    # The index itself is the thing to repair; deleting it would silently drop
    # every hold, and nothing removes a session while it cannot be read. The
    # sentence names the CONVERSATION first, like every other refusal in this
    # table (the table is read by a user looking at one conversation), and
    # names the file store-relative — never a host path.
    "operator holds unreadable": (
        "That conversation's value-hold index could not be read, so nothing was "
        "deleted. Repair or restore the store's .session-holds.json file, then "
        "try again."
    ),
}

#: Used for a guard reason with no sentence of its own, INCLUDING a guard that
#: could not be evaluated. Deliberately says "could not be checked" rather than
#: naming a condition it did not observe: the user's next move differs, and
#: telling them to stop a session that is not running sends them looking for
#: something that is not there.
_GUARD_REFUSAL_FALLBACK = (
    "Whether that conversation is in use could not be checked, so nothing was deleted."
)

#: Used when the deletion itself declined for a reason that is not a guard —
#: an unmarked or foreign store, which :func:`_refusal` owns. Nothing was
#: removed and the caller must not report success, so it is a refusal rather
#: than an empty answer.
_DELETE_REFUSAL_FALLBACK = "That conversation could not be deleted, so nothing was removed."

#: ``_guard``'s reason for a session holding a still-answerable ask. Named once
#: because ``delete_session`` treats it differently from every other guard (it
#: withdraws the asks rather than refusing); the policy passes still keep it.
_OPEN_ASK_GUARD = "has an open ask"
_ARMED_WAKE_GUARD = "has an armed wake"


@dataclass(frozen=True)
class DeleteOutcome:
    """What an explicit delete decided, in the shape both frontends answer from.

    ``found=False`` is the 404 case (unknown or malformed id) and carries no
    sentence: the caller cannot act on the difference between the two, and
    inventing a distinction with no remedy behind it is the rule the desktop
    pin route already applies to its own 404.

    ``refusal`` non-empty means NOTHING WAS DELETED and the sentence names why
    — the 409 case. It is a field rather than an exception because the desktop
    route has to map it to a status and the TUI paints it as a notice, and both
    want the same sentence.

    ``children`` is how many subagent runs this conversation launched, counted
    so a receipt can say they are KEPT. It is information about the blast
    radius, never an input to the decision: the deletion removes one directory.

    ``label`` is how a sentence names the conversation — title first, id in
    parentheses. The hosts all print it rather than re-deriving it, so a
    rehearsal cannot name the target in one frontend and not another (design
    round 1, D2). Empty when ``found`` is false: an id that resolves to nothing
    has no title to show and the 404 sentence names it already.
    """

    session_id: str
    found: bool
    deleted: bool
    refusal: str = ""
    children: int = 0
    label: str = ""

    def rehearsal(self) -> str:
        """The sentence a two-step delete shows BEFORE the confirmed one runs.

        ON THE OUTCOME rather than retyped in the three hosts that ask for it
        (review round 3, R3-2): ``label`` was shared but the sentence around it
        was copied verbatim into ``tui/app.py`` twice and
        ``session/runtime/serving.py`` once, so a wording edit in one host would
        silently give the terminal and the detached runtime different
        confirmations for the same irreversible act — and only the local host had
        a test. The children clause belongs here with it: it is the fact that says
        what the deletion does NOT touch, and it was duplicated on the same terms.

        PERMANENCE IS STATED ONCE. "for good — it cannot be undone" said the same
        thing twice in one breath and wrapped ``for good`` across lines at the
        standard width (design round 2, D10); the irreversibility is the part a
        user must take away, so it is the part that stays.
        """
        kept = f" {self.children} subagent run(s) it started are kept." if self.children else ""
        return (
            f"/delete removes {self.label} and its transcript — it cannot be "
            f"undone.{kept} Run /delete yes to confirm."
        )


def session_label(directory: Path) -> str:
    """How a destructive sentence names the conversation it will remove.

    TITLE FIRST because the id is not on the screen the rehearsal is typed into
    (design round 1, D2): the status band carries the model and the cwd, and the
    id appears only as a dim right-hand column inside a different screen
    (``/resume``). A rehearsal that named only the id asked a user to confirm the
    destruction of something they could not see — and in the PR's own frame the
    fixture's id was the string ``sess``, which reads as a truncated word.

    Falls back to ``this conversation (<id>)`` when the session has no stored
    title rather than inventing one: the lists have no label for it either, so a
    second spelling of "Untitled conversation" here would be a name the user
    never chose and cannot search for.
    """
    try:
        from local_operator.resume import stored_session_title

        title = stored_session_title(directory)
    except Exception:  # noqa: BLE001 — a label is never worth failing a delete over
        title = ""
    return f"“{title}” ({directory.name})" if title else f"this conversation ({directory.name})"


def _subagent_child_count(directory: Path) -> int:
    """How many subagent runs ``directory`` launched, best-effort, or 0.

    Read from the runtime's own roster sidecar through the same reader the
    desktop's child routes use (``session.roster_sidecar.read_roster_sidecar``) rather
    than re-parsing the file, so "how many children does this conversation
    have" has one answer per conversation.

    BEST-EFFORT IN THE SAFE DIRECTION: an unreadable roster reports 0, which
    understates what survives the deletion — and what survives is the point.
    The removal itself takes exactly one directory whether this answers or not,
    so a low count can never widen the blast radius; it can only make a receipt
    less informative.
    """
    try:
        from local_operator.session.roster_sidecar import (
            SUBAGENT_ROSTER_SIDECAR,
            read_roster_sidecar,
        )

        payload = read_roster_sidecar(directory / SUBAGENT_ROSTER_SIDECAR)
    except Exception:  # noqa: BLE001 — bookkeeping for a receipt, never a decision
        return 0
    if not payload:
        return 0
    records = payload.get("records")
    return len(records) if isinstance(records, list) else 0


def delete_session(
    config_dir: Path,
    session_id: str,
    *,
    actor: str,
    now: float | None = None,
    dry_run: bool = False,
) -> DeleteOutcome:
    """Delete ONE conversation the user explicitly asked to delete.

    THE ONLY ENTRY POINT BESIDES THE POLICY, and it goes through
    :func:`remove_session_dir` like everything else — this module stays the one
    place a session directory is removed, which is what
    ``tests/unit/session/test_no_session_deletion.py`` enforces by walking the
    package for a second ``rmtree``.

    WHAT AN EXPLICIT DELETE IS ALLOWED THAT THE POLICY IS NOT:

    * **``RECENT_KEEP`` does not apply.** That constant bounds the AUTOMATIC
      sweep — it exists so a routine run can never take the sessions someone is
      most likely to still want. A person who names a conversation and confirms
      a typed ``yes`` has answered the question ``RECENT_KEEP`` is a proxy for,
      so applying it would refuse the one deletion that is certainly intended.
    * **``CleanupPolicy.enabled`` does not apply.** The switch gates the
      automatic reapers (the module docstring's incident is why the default is
      off); an explicit delete is not one of them, and a user whose cleanup is
      disabled must still be able to delete a conversation they asked to
      delete.

    WHAT IT IS NOT ALLOWED, and every one of these is a refusal rather than a
    silent no-op:

    * **A running session.** Every hard guard in :func:`_guard` applies
      unchanged — a live claim, a live lease, an ARMED wake, unread spooled
      mail, and a guard that could not be evaluated. Deleting the directory of a
      session that is serving a turn leaves a process writing into a path that
      no longer exists, and the ledger the user reads would lose the record of
      the turn in flight. The refusal NAMES the guard it hit: the remedy is
      different for each, and a generic "in use" would send the user to stop a
      session that was never running.
    * **A session the user did not open.** A delegated subagent run resolves by
      id like any other session, but it is not a conversation anyone opened, so
      an id that is not ``is_user_session`` is answered as unknown rather than
      deleted. Deleting is irreversible and the user cannot see the row they are
      naming; the reversible verbs that keep hidden runs reachable (``/v1/desktop
      .../pin``, and ``/archive``) deliberately keep the looser id-shape-only
      admission, which is the asymmetry this sentence is here to explain.

    ``children`` on the outcome is the number of subagent runs the conversation
    launched, so a receipt can say those are KEPT: this removes exactly the
    addressed directory. Those runs live as siblings under ``sessions/`` and
    nothing here touches them — stated because the opposite is the natural
    assumption to make about a delete, and a user who assumed it would not look
    for their delegated work again.

    Deleting also leaves the PIN store and the ARCHIVE store consistent without
    touching either: both prune at read against the session store, so an id
    whose directory is gone reads back as neither pinned nor archived. That is
    asserted in this feature's tests rather than assumed here, and it is why
    this function has no import of either module. The wake index IS pruned
    explicitly, the same way the automatic path does it.
    """
    from local_operator.resume import is_user_session
    from local_operator.session.catalog import session_directory_name

    # The same id-shape guard the pin store applies to a stored entry, reused
    # rather than re-spelled: ``Path.__truediv__`` does not keep an id inside
    # ``sessions/`` (``sessions / "/tmp"`` IS ``/tmp``), so the shape test has
    # to come before the id is joined onto the store.
    if not session_directory_name(session_id) or session_id != Path(session_id).name:
        return DeleteOutcome(session_id=session_id, found=False, deleted=False)
    directory = config_dir / "sessions" / session_id
    if not directory.is_dir() or not is_user_session(directory):
        return DeleteOutcome(session_id=session_id, found=False, deleted=False)

    children = _subagent_child_count(directory)
    clock = time.time() if now is None else now
    rehearsed_owner_gone = False
    reason = _guard(directory, config_dir, clock)
    if reason is not None and reason in _KEEP_ALIVE_PREEMPTABLE_GUARDS:
        from local_operator.session.runtime import registry

        # THE KEEP-ALIVE IS NOT AN OCCUPANT (QA round 1, Q-1). A conversation
        # whose only obstacle is a runtime this policy is holding warm is
        # deleted AT ONCE, by asking that runtime to leave and waiting for it:
        # the alternative was a five-minute window in which an explicit,
        # confirmed delete was refused with "That conversation is open in a
        # running session. Stop it before deleting it." about a session the user
        # had just closed. The design note never considered this interaction —
        # this is where it is extended, and it is stated in the PR.
        #
        # A REHEARSAL ASKS FOR NOTHING **AND TOUCHES NOTHING** (review round 2,
        # R2-1; QA round 2, Q2-1). Two bugs lived in the one-line arm this used
        # to be, and both were in the rehearsal:
        #
        #   * it WITHDREW a request it had not written. The withdrawal sits on
        #     the asking arm — its condition is "we asked and the delete still
        #     refuses" — and a rehearsal that asks nothing has nothing to take
        #     back. Running it there removed the file of a REAL delete running
        #     at that moment, so the runtime never saw the request and the real
        #     delete refused after its whole bound: a rehearsal defeating the act
        #     it was rehearsing.
        #   * it REPORTED the refusal the real call does not give. Re-reading
        #     ``_guard`` for the dry arm returns the lease sentence the real call
        #     is about to clear, so a user who rehearsed first was told the
        #     conversation could not be deleted and never reached the confirmed
        #     call — the opposite of what this comment used to claim.
        #
        # So the dry arm reports the guards AS THEY WOULD STAND once the resident
        # this policy is holding has left (``live_owner_gone``), which is the
        # question the real call answers after its wait, and it writes nothing.
        # What it does not do is promise the deletion: if the real call's request
        # goes unanswered the real call refuses, in the same sentence, on the
        # same outcome field, and every host reports it.
        resident = _keep_alive_resident(directory, config_dir)
        if resident is not None:
            if dry_run:
                rehearsed_owner_gone = True
                reason = _guard(directory, config_dir, clock, live_owner_gone=True)
            elif _ask_keep_alive_to_leave(resident, directory, actor=actor):
                reason = _guard(directory, config_dir, clock)
                if reason is not None:
                    # THE REQUEST BELONGED TO AN ACT THAT DID NOT HAPPEN. The
                    # lease is gone — the runtime left — but something else still
                    # refuses (a wake armed in the meantime, mail that arrived, a
                    # guard that stopped answering), and this act is over.
                    # Leaving the file behind would end the NEXT runtime for this
                    # conversation at its first idle drain: bounded now by the
                    # request's own freshness window, and still not a thing to
                    # leave behind (see ``registry.EXIT_REQUEST_NAME``).
                    registry.remove_exit_request(directory)
    if reason in (_ARMED_WAKE_GUARD, _OPEN_ASK_GUARD):
        # SETTLE THE ASKS ONLY WHEN THE DELETE WILL PROCEED (review round 1,
        # R1/Q1). ``_guard`` stops at its FIRST refusal, and the armed-wake probe
        # sits before the monitor and spooled-mail probes, so "has an armed wake"
        # (the asks' own deadline rows) or "has an open ask" says nothing about
        # the guards behind it. Withdrawing on that alone wrote withdrawals for a
        # delete that then refused on unread mail -- a kept conversation whose
        # live question was gone. So every guard EXCEPT the asks' own is
        # evaluated first (``settling_asks``), with the same owner-gone premise
        # the rehearsal used above, and a remaining obstacle is the refusal --
        # for the rehearsal too, so both report one verdict.
        remaining = _guard(
            directory,
            config_dir,
            clock,
            live_owner_gone=rehearsed_owner_gone,
            settling_asks=True,
        )
        reason = remaining if remaining is not None else _OPEN_ASK_GUARD
    if reason == _OPEN_ASK_GUARD:
        # AN EXPLICIT DELETE SETTLES ITS OWN OPEN QUESTIONS (operator report
        # 2026-11-24). The guard exists so an AUTOMATIC pass never destroys a
        # question the user can still answer -- and the policy keeps it. A person
        # who names this conversation and confirms the delete has decided about
        # the question too, and refusing them left only a misleading fallback
        # sentence ("whether that conversation is in use could not be checked":
        # this reason has no entry in ``_GUARD_REFUSALS``) and a conversation
        # that could never be removed until the agent's deadline lapsed. So the
        # asks are WITHDRAWN first (``reason: conversation_deleted`` in the
        # session's own log, the same event the queue's withdraw writes) and the
        # guard is re-evaluated: only a withdrawal that did not land keeps the
        # refusal. A rehearsal writes nothing and reports the delete it would do.
        if dry_run:
            reason = None
        else:
            from local_operator.asks.orphans import (
                drop_ask_deadline_wakes,
                withdraw_open_asks,
            )

            # THE LAST MOMENT A RUNTIME COULD HAVE CLAIMED IT (review round 1,
            # R3). A runtime engaging between the guard read above and the
            # appends below (a phone answer, a wake firing) would otherwise get
            # withdrawals written behind it and the delete refused afterwards.
            # There is no engage lock to take from here, so the claim and lease
            # probes are read once more as close to the write as possible; this
            # narrows the window to the appends themselves.
            if _claimed(directory, clock):
                reason = "claimed by a live process"
            elif _lease_runtime_alive(directory):
                reason = "leased by a live process"
            else:
                try:
                    withdraw_open_asks(directory, by=actor or "delete")
                    drop_ask_deadline_wakes(config_dir, session_id)
                except Exception:  # noqa: BLE001 -- the re-check below decides
                    logger.warning("session delete: could not withdraw open asks", exc_info=True)
                reason = _guard(directory, config_dir, clock)
    if reason is not None:
        return DeleteOutcome(
            session_id=session_id,
            found=True,
            deleted=False,
            refusal=_guard_refusal(reason, session_id),
            children=children,
            label=session_label(directory),
        )
    removed = remove_session_dir(
        directory,
        config_dir=config_dir,
        policy=EXPLICIT_DELETE_POLICY,
        reason="the user deleted this conversation",
        actor=actor,
        title=_session_title(directory),
        dry_run=dry_run,
    )
    if removed and not dry_run:
        # Unreachable while the wake guard holds (an armed wake is a refusal
        # above), and still done: a wake entry whose session is gone is an index
        # pointing at nothing, and the guard is one config write away from being
        # bypassed by hand. Same call the automatic path makes, for the same
        # reason.
        _forget_wake_entry(config_dir, session_id)
        _forget_monitor_entry(config_dir, session_id)
        _forget_session_captures(config_dir, session_id)
    return DeleteOutcome(
        session_id=session_id,
        found=True,
        deleted=removed,
        refusal="" if removed else _DELETE_REFUSAL_FALLBACK,
        children=children,
        label=session_label(directory),
    )


def _forget_session_captures(config_dir: Path, session_id: str) -> None:
    """Forget an explicitly deleted conversation's CAPTURED memory (decision D2).

    WHY: session memory used to outlive its session forever — 1,911 facts /
    334k tokens belonged to 65 deleted sessions on the operator's store, all of
    them unreviewed captures nobody could reach any more. Only captures go:
    deliberate facts (stated by an agent or the operator, or a promoted
    candidate) are KEPT, listable with ``lop memory list --session ID`` and
    movable, because someone chose to write them.

    Only the EXPLICIT delete calls this. The automatic retention sweeps do not:
    their contract is reclaiming disk, a sweep can reap hundreds of sessions in
    one run (each forget re-exports and checkpoints the store), and their
    captures still expire on their own 14-day deadline — the maintenance pass
    expires a capture this host WROTE even after its directory is gone
    (``memory_maintenance._expirable``; PR #3057 review round 3, M1-r3).

    Best-effort like the wake/monitor pruning beside it — the directory is
    already gone, so a store error must not turn a completed delete into a
    reported failure; the captures then expire on schedule.
    """
    try:
        from local_operator.memory_maintenance import forget_session_captures

        forgotten = forget_session_captures(config_dir, session_id)
        if forgotten:
            logger.info("forgot %d captured memories of deleted session %s", forgotten, session_id)
    except Exception:  # noqa: BLE001 — the delete already happened; see docstring
        logger.warning(
            "could not forget deleted session %s's captured memory", session_id, exc_info=True
        )


def _append_cleanup_log(sessions_dir: Path, record: dict[str, Any]) -> bool:
    """Append one row to the store's cleanup log; True only if it is DURABLE.

    Returns False on any write failure and says so at ERROR. THE RETURN VALUE
    IS THE REMOVAL GATE (2026-10-20): every content removal and every session
    removal writes its receipt BEFORE it removes anything, and a caller that
    gets False must not remove. A directory whose receipt cannot be written
    survives — the log is the durable record the operator is told to read, and
    the per-removal WARNING is not a substitute for it (it lives in a rotating
    process log, not the store).

    ``fsync`` before returning, deliberately: an append that reached the page
    cache and died with the host is the same lost receipt as an append that
    never happened, and this is the one write whose whole job is to outlive
    the process. The cost is one fsync per removed item, which is bounded by
    the same removals-per-pass bounds as the removals themselves.
    """
    from local_operator.storage_hygiene import session_log_lock

    sessions_path = Path(sessions_dir)
    path = sessions_path / CLEANUP_LOG_NAME
    # Serialize with storage_hygiene.rotate_session_jsonl_logs on
    # <config_dir>/.session-logs.lock so a durable receipt can never land on an
    # inode immediately replaced by log rotation.
    with session_log_lock(sessions_path.parent, blocking=True) as locked:
        if not locked:
            logger.error("session cleanup: cannot acquire session-log lock for %s", path)
            return False
        try:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        except OSError as exc:
            logger.error("session cleanup: cannot append to %s: %s", path, exc)
            return False
    return True


# ---------------------------------------------------------------------------
# Hard guards
# ---------------------------------------------------------------------------


# EVERY GUARD FAILS CLOSED. A guard answers "may this directory be removed?"
# and the only safe answer to "I could not find out" is NO: the cost of a
# kept directory is bytes, the cost of a removed one is the incident. So
# each probe below treats any failure — an unreadable file, a corrupt
# payload, a missing module, a bug in the callee — as "keep", and
# :func:`_guard` wraps the lot so that an exception a probe did not
# anticipate is still "keep", named. Review round 3 (R3-1) found the
# recent-N guard returning an EMPTY set on failure and the run proceeding
# with zero recent protection; that shape is what this block forbids.


def _claimed(directory: Path, now: float) -> bool:
    """:func:`_is_claimed`, closed: an unreadable or unparseable marker keeps.

    ``_is_claimed`` itself reads a missing marker as "not claimed" — correct,
    absence is the common case — but an EACCES on a present marker also
    comes back as False there, because that function serves liveness
    questions where "assume dead" is the right default. Here it is not.
    """
    marker = directory / LIVE_MARKER_NAME
    try:
        if not marker.exists():
            return False
    except OSError:
        return True
    try:
        marker.read_text(encoding="utf-8")
    except OSError:
        return True  # present but unreadable: assume claimed
    return _is_claimed(directory, now)


#: How long an explicit delete waits for a KEEP-ALIVE resident to leave after
#: it has been asked (:func:`_ask_keep_alive_to_leave`).
#:
#: MEASURED, not chosen for looks: an idle, clientless runtime — exactly the
#: population that can be asked — exits 0.13 s after the request (p50 of five
#: runs, 0.21 s max, lease released in the same instant; probe in the authoring
#: session's scratchpad). The bound is what the DELETE may spend waiting, so it
#: is set ~10x the observed exit and the poll interval below decides the typical
#: cost: a request the runtime grants returns in ~0.15 s, and only a runtime that
#: does NOT leave (work arrived, or an older build that cannot read the request)
#: spends the whole bound before the delete refuses as it did before.
KEEP_ALIVE_PREEMPT_WAIT_S = 2.0

#: How often the wait above re-reads the lease. 20 ms is well under the reaper's
#: own 250 ms tick, so the wait is bounded by the runtime's exit and not by this
#: poll — and it is cheap: one ``read_text`` of a ~40-byte file per tick.
_KEEP_ALIVE_PREEMPT_POLL_S = 0.02

#: The guards an EXPLICIT delete may PREEMPT, by asking the runtime the
#: keep-alive alone is holding to leave. Both are the same fact — a live process
#: owns this session's claim/lease — and both are released by that process's own
#: exit path, so one request clears both.
#:
#: THE OTHER GUARDS ARE NOT PREEMPTABLE, deliberately: an armed wake, unread
#: spooled mail and a guard that could not be evaluated are not about a process
#: being alive, so nothing this module can ask would clear them.
_KEEP_ALIVE_PREEMPTABLE_GUARDS = frozenset(
    {"claimed by a live process", "leased by a live process"}
)


def _lease_pid(directory: Path) -> int | None:
    """The pid the ``.execution-lease`` names, or ``None``.

    Narrower than :func:`_lease_runtime_alive` on purpose, and used only to
    IDENTIFY a target: a lease that cannot be read or parsed names no pid, so
    the caller has nothing to ask and asks nothing. The liveness question keeps
    its own fail-closed reader above, because "unreadable" and "not alive" are
    different answers there.
    """
    try:
        pid = json.loads((directory / ".execution-lease").read_text(encoding="utf-8")).get("pid")
    except (OSError, ValueError, AttributeError):
        return None
    return pid if isinstance(pid, int) else None


def _keep_alive_resident(directory: Path, config_dir: Path) -> object | None:
    """The runtime the keep-alive ALONE holds for this session, or ``None``.

    The whole safety of the preempt is in this predicate, so it is deliberately
    narrow: the record must be THIS conversation's, must belong to the pid the
    lease names (so the process a signal-free request reaches is the one holding
    the directory), and must report no work in flight and NO ATTACH CLIENT —
    the reaper's own term 3. A busy runtime, one someone is looking at, another
    conversation's record, or a lease that cannot be matched to a record all
    answer ``None``, and the delete then refuses exactly as it did before this
    change.

    ``record.watching`` rather than ``record.detached`` for the reason
    ``process._keep_alive_candidates`` states: ``detached`` is VISIBILITY, so a
    multiplexing TUI that has switched away reads as detached while still
    holding its viewer.
    """
    try:
        from local_operator.session.runtime import registry

        lease_pid = _lease_pid(directory)
        if lease_pid is None:
            return None
        for record, state in registry.scan(config_dir, reap=False):
            if state == "stale" or record.pid != lease_pid:
                continue
            if record.session_id != directory.name:
                return None
            if getattr(record, "busy", False) or getattr(record, "watching", False):
                return None
            return record
    except Exception:  # noqa: BLE001 — a target that cannot be proved is not asked
        logger.debug("session cleanup: could not classify the live owner", exc_info=True)
    return None


def _ask_keep_alive_to_leave(record: object, directory: Path, *, actor: str) -> bool:
    """Ask the resident :func:`_keep_alive_resident` found to leave, and wait.

    Returns True once the lease is released (the caller re-runs the guard and
    the delete proceeds in THIS request), False when the runtime did not go —
    in which case the request is withdrawn, because a request that outlived the
    act it belonged to would end the NEXT runtime for this conversation at its
    first idle drain.

    A FILE AND NOT A SIGNAL, and the runtime grants it only inside its own idle
    drain: see ``registry.EXIT_REQUEST_NAME`` for why (SIGTERM would drain and
    then cut work two minutes later; a new signal is fatal to an older build in
    a mixed-version fleet).
    """
    from local_operator.session.runtime import registry

    try:
        registry.write_exit_request(
            directory,
            {
                "session_id": getattr(record, "session_id", "") or "",
                "pid": getattr(record, "pid", None),
                "actor": actor,
                "requested_at": time.time(),
            },
        )
    except OSError as exc:
        logger.warning("session cleanup: could not ask the runtime to leave: %s", exc)
        return False
    deadline = time.monotonic() + KEEP_ALIVE_PREEMPT_WAIT_S
    while time.monotonic() < deadline:
        if not _lease_runtime_alive(directory):
            return True
        time.sleep(_KEEP_ALIVE_PREEMPT_POLL_S)
    registry.remove_exit_request(directory)
    return False


def _lease_runtime_alive(directory: Path) -> bool | None:
    """Whether the ``.execution-lease`` names a live pid; ``None`` = no lease."""
    lease = directory / ".execution-lease"
    try:
        raw = lease.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError:
        return True  # unreadable: assume owned
    try:
        pid = json.loads(raw).get("pid")
    except (ValueError, AttributeError):
        return True  # corrupt lease: assume owned
    if not isinstance(pid, int):
        return True
    return _process_alive(pid)


def _only_ask_deadline_wakes(config_dir: Path, session: str) -> bool:
    """Whether the armed wake is nothing but open asks' deadline rows.

    Imported lazily because ``asks.orphans`` sits above this module; any failure
    answers ``False`` so the armed-wake refusal stands (unprovable keeps).
    """
    from local_operator.asks.orphans import only_ask_deadline_wakes

    try:
        return only_ask_deadline_wakes(config_dir, session)
    except Exception:  # noqa: BLE001 -- unprovable keeps the refusal
        logger.debug("session delete: wake probe failed", exc_info=True)
        return False


def _has_armed_wake(config_dir: Path, session: str) -> bool:
    """Whether a wake for this session can still FIRE (U2).

    THE GUARD ASKS ABOUT FIRING, NOT ABOUT EXISTENCE. It used to be
    ``entry_path(...).exists()``, and `/stop` deliberately does not delete a
    schedule — it stamps ``stopped_at`` on the index entry, which the supervisor
    skips in every path it has (``wakes/supervisor.py``: the due scan, the
    delivery reconciliation and ``_next_wake_ms``), with its own comment saying
    the wakes "stay armed but do not fire until the user reopens it". So a
    conversation in which the user had ever set a reminder could NEVER be deleted
    from the moment they stopped it: `/delete` is refused with a sentence about a
    wake the product has itself put to sleep, and re-stopping or waiting does not
    change the answer. A marker that cannot fire is not pending live work — the
    invariant this guard protects is that nothing which can still happen is
    silently destroyed, and a dormant entry cannot happen.

    REOPENING REVIVES IT, and that is why dropping dormancy here is safe rather
    than merely convenient: the session's next open clears ``stopped_at``
    (``wakes/store.write_entry``'s ``clear`` argument), and a later delete of
    that conversation is refused again while the schedule is armed. Nothing the
    user can still receive is lost without a refusal; what stops being refused is
    the reminder attached to a conversation they have already ended and now ask
    to destroy.

    FAIL-CLOSED ON ANYTHING UNREADABLE, exactly as the existence check was: an
    entry that cannot be parsed may be armed, and the guard's contract is that
    every path which does not positively clear is a refusal. ``store.read_entry``
    is deliberately NOT used — it treats an unreadable file as absent for
    display's sake, which here would turn a corrupt entry into a delete.
    """
    try:
        from local_operator.wakes.store import entry_path

        path = entry_path(config_dir, session)
        if not path.exists():
            return False
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return True  # present but unreadable: assume it fires
        if not isinstance(entry, dict):
            return True
        return not entry.get("stopped_at")
    except Exception:  # noqa: BLE001 — unprovable is "yes"
        return True


def _has_armed_monitor(config_dir: Path, session: str) -> bool:
    """Whether a monitor for this session can still FIRE (§11.5).

    The ``_has_armed_wake`` twin: asks about firing, not existence. A
    DISABLED monitor is failed state and an EXPIRED one (`until_at` passed)
    is finished — neither arms the refusal — while a durable or
    future-bounded one does. A dormant entry (``stopped_at``) cannot fire
    until reopened and does not refuse, exactly like a dormant wake.

    FAIL-CLOSED ON ANYTHING UNREADABLE, like the wake check: an entry that
    cannot be parsed may be armed, and the guard's contract is that every
    path which does not positively clear is a refusal. ``store.read_entry``
    is deliberately NOT used — it treats an unreadable file as absent, which
    here would turn a corrupt entry into a delete.
    """
    try:
        from local_operator.monitors.store import entry_path

        path = entry_path(config_dir, session)
        if not path.exists():
            return False
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return True  # present but unreadable: assume it fires
        if not isinstance(entry, dict):
            return True
        if entry.get("stopped_at"):
            return False  # dormant: cannot fire until the session is reopened
        now_ms = int(time.time() * 1000)
        for raw in entry.get("monitors") or ():
            if not isinstance(raw, dict):
                continue
            if raw.get("disabled"):
                continue
            until = raw.get("until_at")
            if isinstance(until, int) and not isinstance(until, bool) and until <= now_ms:
                continue
            return True
        return False
    except Exception:  # noqa: BLE001 — unprovable is "yes"
        return True


def _has_spooled_mail(directory: Path) -> bool:
    try:
        from local_operator.session.runtime.inbox import INBOX_NAME

        spool = directory / INBOX_NAME
        return spool.exists() and spool.stat().st_size > 0
    except Exception:  # noqa: BLE001 — unprovable is "yes"
        return True


def _read_strict_asks_events(asks_path: Path) -> list[dict[str, Any]] | None:
    """Strictly read and parse ``asks.jsonl`` for fail-closed cleanup guards.

    Returns ``None`` when ``asks_path`` does not exist, or the list of parsed
    JSON object rows (empty list for an empty/whitespace-only file). Raises
    ``OSError`` or ``ValueError`` if ``asks_path`` is a symlink or non-regular
    file, cannot be opened/read, contains invalid UTF-8, or has any non-empty
    line that is not a valid JSON object (``dict``).

    Unlike ``asks.store.read_events`` (which deliberately skips torn/corrupt
    lines beside live writers), deletion and retention guards must never treat
    a corrupted, truncated, or symlinked ``asks.jsonl`` as "no open asks".
    """
    try:
        st = os.lstat(asks_path)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(st.st_mode):
        raise OSError(f"{asks_path.name} is not a regular file")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(os.fspath(asks_path), flags)
    except FileNotFoundError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"{asks_path.name} is not a regular file")
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            raw = handle.read()
    finally:
        if fd >= 0:
            os.close(fd)
    text = raw.decode("utf-8", errors="strict")
    events: list[dict[str, Any]] = []
    for lineno, line in enumerate(text.split("\n"), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        row = json.loads(stripped)
        if not isinstance(row, dict):
            raise ValueError(f"{asks_path.name}:{lineno}: expected JSON object")
        events.append(row)
    return events


def _has_open_asks(directory: Path) -> bool:
    """Whether this session has an ask that can still be ANSWERED (design §2.2).

    The guard's invariant is that nothing which can still happen is silently
    destroyed, so the question is not "is there an ask file" but "is any ask
    still live". ``open`` obviously counts. So does ``timed_out`` and ``late``:
    an ask past its deadline is still answerable for the 7-day window, and the
    design's whole point is that a late answer is accepted and attributed —
    deleting the log would destroy a question the user can see on their phone.

    FAIL-CLOSED on anything unreadable, corrupt, or non-regular, like every
    probe in this module: ``asks.store.read_events`` deliberately skips
    unreadable logs and malformed lines into ``[]`` (it runs beside live
    writers), which would otherwise read as "no asks" and let cleanup delete an
    answerable question. :func:`_read_strict_asks_events` enforces ``S_ISREG``
    without following symlinks, strict UTF-8 decoding, and strict JSON-object
    parsing of every non-empty line.

    RELAYS ARE READ FROM THE WATCHER'S OWN LOG, NEVER THE ORIGIN'S (#2673,
    R1-3). A relay's status is normally DERIVED from the origin by the live
    queue, and that derivation is unreachable here BY DESIGN: this probe runs on
    a directory whose runtime is gone, and the queue is the only reader allowed
    to open another session's log. So a relay whose origin was answered while
    the watcher was stopped still folds ``open`` and holds its directory — the
    conservative answer, since a pointer is cheap to keep and destroying a
    session that still shows a card is not recoverable. What this probe CAN see
    is folded: a locally withdrawn or dismissed relay reads settled
    (``store._relay_record``), so the ordinary way to retire one works.
    """
    try:
        from local_operator.asks import store as ask_store

        path = ask_store.asks_log_path(directory)
        events = _read_strict_asks_events(path)
        if not events:
            return False
        records = ask_store.fold(events, ask_store.now_ms())
        return any(
            record.get("status")
            in (ask_store.STATUS_OPEN, ask_store.STATUS_TIMED_OUT, ask_store.STATUS_LATE)
            for record in records
        )
    except Exception:  # noqa: BLE001 — unprovable is "yes"
        return True


def _transcript_write_guard(
    directory: Path,
    config_dir: Path,
    now: float,
    *,
    live_owner_gone: bool = False,
    settling_asks: bool = False,
) -> str | None:
    """The hazards that make REWRITING this session's transcript unsafe.
    Returns the hazard's name, ``None`` when a writer may proceed.

    This is the narrower half of :func:`_guard`, split out by CONCERN rather
    than for reuse's sake. Compression rewrites the transcript and can be undone
    (a verified restore happens on open), so the hazards that matter to it are
    the ones a rewrite could race or contradict: an operator hold, a live claim
    or lease on the directory, an armed wake or monitor that will fire against
    it. The two CONTENT probes stay out of here and live in :func:`_guard`
    because they answer a different question — see the asymmetry note there.

    Closed on every path: each probe already answers "keep" to its own
    failures, and the outer ``except`` makes an exception NONE of them
    anticipated (a bug in ``_process_alive``, a ``MemoryError`` mid-read)
    also "keep", with the probe named so the refusal is diagnosable.

    ``live_owner_gone`` SKIPS the two live-owner probes, and only a REHEARSAL
    passes it (review round 2, R2-1). The question it asks is the one the real
    call answers *after* its preempt wait, i.e. "with the resident this policy is
    holding removed, what is left to refuse?" — every other guard is still
    consulted, so a rehearsal cannot promise a deletion a wake or spooled mail
    will refuse. Only :func:`_guard` forwards it, because only the deletion path
    rehearses; the content probes it skips past are still read by ``_guard``
    itself. The real path never passes it: there the lease is genuinely gone,
    and the guards are read as they stand.
    """
    try:
        try:
            held = hold_for(Path(config_dir) / SESSIONS_DIRNAME, directory.name)
        except HoldsUnreadable as exc:
            # Fail closed with a diagnosable reason: an unreadable file is not
            # evidence that nothing is held, it is absence of evidence.
            logger.error(
                "session cleanup: holds unreadable for %s (%s); keeping it",
                directory.name,
                exc,
            )
            return "operator holds unreadable"
        if held is not None:
            # The operator's explicit statement outranks every policy question
            # below; nothing removes a held session but `release_hold`, which is
            # itself a logged decision.
            return "held by the operator"
        if not live_owner_gone:
            if _claimed(directory, now):
                return "claimed by a live process"
            if _lease_runtime_alive(directory):
                return "leased by a live process"
        if _has_armed_wake(config_dir, directory.name) and not (
            settling_asks and _only_ask_deadline_wakes(config_dir, directory.name)
        ):
            return "has an armed wake"
        if _has_armed_monitor(config_dir, directory.name):
            return "has an armed monitor"
    except Exception as exc:  # noqa: BLE001 — a guard that cannot answer keeps
        logger.warning("session cleanup: guard failed for %s (%r); keeping it", directory.name, exc)
        return f"guard failed: {type(exc).__name__}"
    return None


#: Protection reason constants shared across parent cleanup, delegated
#: retention, and inactive scratchpad hygiene.
OPEN_PROJECT_REASON = "linked to an open project"
AIDA_REASON = "Aida companion session"
LIBRARIAN_REASON = "Librarian companion session"
TEAM_BRIDGE_REASON = "Team Bridge designated session"
ACTIVE_MESH_MOVE_REASON = "has an active mesh move"
LIVE_WRITER_LOCK_REASON = "transcript writer lock is held"
LIVE_RUNTIME_REGISTRY_REASON = "active in the runtime registry"
PENDING_WAKE_DELIVERY_REASON = "has a pending wake delivery"
PENDING_WAKE_TRIGGER_REASON = "has a pending wake trigger"
PENDING_SPOOLED_TURN_REASON = "has a pending spooled wake turn"
RELAYED_ASK_ORIGIN_REASON = "origin of an open relayed ask"
RELAYED_ASK_UNREADABLE_REASON = "relayed ask origins unreadable"
SCRATCHPAD_GIT_HAZARD_REASON = "scratchpad git repo has uncommitted/unpushed work"

_PROJECT_CLOSED = frozenset({"done", "archived"})
_MESH_MOVE_TERMINAL_PHASES = frozenset({"resumed", "failed", "cancelled"})


def _writer_lock_busy(directory: Path) -> bool:
    """Whether a live writer holds ``.transcript.lock`` (fail-closed)."""
    try:
        return compression.lock_is_busy(directory)
    except Exception:  # noqa: BLE001 — unprovable is "busy"
        return True


def _live_runtime_registry_sessions(config_dir: Path) -> frozenset[str]:
    """Session ids with a non-stale entry in the runtime registry (fail-closed)."""
    from local_operator.session.runtime import registry

    directory = registry.run_dir(config_dir)
    try:
        exists = directory.exists()
    except OSError as exc:
        raise GuardUnavailable(f"runtime registry {directory}: {exc}") from exc
    if not exists:
        return frozenset()
    try:
        rows = registry.scan(config_dir, reap=False, strict=True)
    except FileNotFoundError:
        return frozenset()
    except Exception as exc:  # noqa: BLE001 — unreadable runtime registry fails closed
        raise GuardUnavailable(f"runtime registry: {type(exc).__name__}: {exc}") from exc
    active: set[str] = set()
    for record, state in rows:
        if state == "stale":
            continue
        sid = getattr(record, "session_id", None)
        if isinstance(sid, str) and sid:
            active.add(sid)
    return frozenset(active)


def _pending_wake_deliveries(config_dir: Path) -> frozenset[str]:
    """Session ids with any pending file under ``wakes/deliveries/<sid>.json``."""
    directory = Path(config_dir) / "wakes" / "deliveries"
    try:
        with os.scandir(directory) as entries:
            children = list(entries)
    except FileNotFoundError:
        return frozenset()
    except OSError as exc:
        raise GuardUnavailable(f"wakes/deliveries: {exc}") from exc
    protected: set[str] = set()
    for entry in children:
        if entry.name.startswith(".") or not entry.name.endswith(".json"):
            continue
        try:
            if not entry.is_file(follow_symlinks=False):
                continue
        except OSError as exc:
            raise GuardUnavailable(f"wakes/deliveries/{entry.name}: {exc}") from exc
        stem = entry.name[: -len(".json")]
        if stem:
            protected.add(stem)
        # Also include an explicit ``session_id`` inside the payload when readable;
        # any existing delivery file protects its stem regardless of JSON contents.
        try:
            payload = json.loads(Path(entry.path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict):
            sid = payload.get("session_id")
            if isinstance(sid, str) and sid:
                protected.add(sid)
    return frozenset(protected)


def _pending_wake_triggers(config_dir: Path, now: float) -> frozenset[str]:
    """Session ids with a non-expired trigger under ``wakes/triggers/pending/<sid>.json``."""
    from local_operator.wakes.triggers import RECORD_TTL_S, pending_dir

    directory = pending_dir(config_dir)
    try:
        with os.scandir(directory) as entries:
            children = list(entries)
    except FileNotFoundError:
        return frozenset()
    except OSError as exc:
        raise GuardUnavailable(f"wakes/triggers/pending: {exc}") from exc
    protected: set[str] = set()
    now_ms = now * 1000.0
    for entry in children:
        if entry.name.startswith(".") or not entry.name.endswith(".json"):
            continue
        try:
            if not entry.is_file(follow_symlinks=False):
                continue
            payload = json.loads(Path(entry.path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise GuardUnavailable(f"wakes/triggers/pending/{entry.name}: {exc}") from exc
        if not isinstance(payload, dict):
            raise GuardUnavailable(f"wakes/triggers/pending/{entry.name}: not an object")
        updated = payload.get("updated_at_ms")
        updated_ms = updated if isinstance(updated, int) and not isinstance(updated, bool) else 0
        expired = updated_ms > 0 and (now_ms - updated_ms) / 1000.0 > RECORD_TTL_S
        if expired:
            continue
        stem = entry.name[: -len(".json")]
        if stem:
            protected.add(stem)
        target = payload.get("target")
        if isinstance(target, str) and target:
            protected.add(target)
    return frozenset(protected)


def _pending_spooled_turns(config_dir: Path) -> frozenset[str]:
    """Session ids with a pending turn under ``wakes/spooled/<sid>.json``."""
    directory = Path(config_dir) / "wakes" / "spooled"
    try:
        with os.scandir(directory) as entries:
            children = list(entries)
    except FileNotFoundError:
        return frozenset()
    except OSError as exc:
        raise GuardUnavailable(f"wakes/spooled: {exc}") from exc
    protected: set[str] = set()
    for entry in children:
        if entry.name.startswith(".") or not entry.name.endswith(".json"):
            continue
        try:
            if not entry.is_file(follow_symlinks=False):
                continue
        except OSError as exc:
            raise GuardUnavailable(f"wakes/spooled/{entry.name}: {exc}") from exc
        stem = entry.name[: -len(".json")]
        if stem:
            protected.add(stem)
        try:
            payload = json.loads(Path(entry.path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict):
            sid = payload.get("session_id")
            if isinstance(sid, str) and sid:
                protected.add(sid)
    return frozenset(protected)


def _relayed_ask_origins(config_dir: Path, now: float) -> tuple[frozenset[str], str | None]:
    """``(origin_session_ids, unreadable_reason)`` for open/timed_out/late relayed asks.

    Scans ``sessions/*/asks.jsonl`` once per pass and collects the origin
    session id of every still-live ``relayed`` ask (``open``, ``timed_out``,
    ``late``). If any ``asks.jsonl`` exists but cannot be opened or folded,
    ``unreadable_reason`` is non-None so :func:`session_deletion_protection`
    fails closed for every session that did not already fail its own ask guard.
    """
    sessions_dir = Path(config_dir) / SESSIONS_DIRNAME
    try:
        with os.scandir(sessions_dir) as entries:
            children = list(entries)
    except FileNotFoundError:
        return frozenset(), None
    except OSError as exc:
        return frozenset(), f"sessions/: {exc}"
    origins: set[str] = set()
    ask_store: Any = None
    now_ms = int(now * 1000)
    for entry in children:
        if entry.name.startswith("."):
            continue
        try:
            if not entry.is_dir(follow_symlinks=False):
                continue
        except OSError as exc:
            return frozenset(origins), f"sessions/{entry.name}: {exc}"
        asks_path = Path(entry.path) / "asks.jsonl"
        try:
            events = _read_strict_asks_events(asks_path)
            if not events:
                continue
            if ask_store is None:
                from local_operator.asks import store as ask_store
            records = ask_store.fold(events, now_ms)
        except Exception as exc:  # noqa: BLE001 — fail closed if unreadable or corrupt
            return frozenset(origins), f"{entry.name}/asks.jsonl: {exc}"
        live_statuses = (
            ask_store.STATUS_OPEN,
            ask_store.STATUS_TIMED_OUT,
            ask_store.STATUS_LATE,
        )
        for record in records:
            if record.get("status") not in live_statuses:
                continue
            ref = record.get("relay") or record.get("origin")
            if isinstance(ref, dict):
                origin_sid = ref.get("session_id")
                if isinstance(origin_sid, str) and origin_sid:
                    origins.add(origin_sid)
    return frozenset(origins), None


def open_project_sessions(config_dir: Path) -> frozenset[str]:
    """Session ids listed by any project whose status is not ``done``/``archived``.

    A project file missing ``status`` counts as OPEN (cannot prove it closed).
    Raises :class:`GuardUnavailable` if ``projects/`` or any ``*.json`` file
    exists and cannot be read or parsed as a JSON object.
    """
    projects_dir = Path(config_dir) / "projects"
    files: list[os.DirEntry[str]] = []
    try:
        with os.scandir(projects_dir) as entries:
            for entry in entries:
                # Match ``projects.py``: skip dot-prefixed temp/lock files and
                # never follow symlinks outside the projects registry.
                if entry.name.startswith(".") or not entry.name.endswith(".json"):
                    continue
                try:
                    if entry.is_file(follow_symlinks=False):
                        files.append(entry)
                except FileNotFoundError:
                    continue
                except OSError as exc:
                    raise GuardUnavailable(f"projects/{entry.name}: {exc}") from exc
    except FileNotFoundError:
        return frozenset()
    except OSError as exc:
        raise GuardUnavailable(f"projects/: {exc.strerror or exc}") from exc
    protected: set[str] = set()
    for entry in files:
        try:
            payload = json.loads(Path(entry.path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise GuardUnavailable(f"projects/{entry.name}: {exc}") from exc
        if not isinstance(payload, dict):
            raise GuardUnavailable(f"projects/{entry.name}: not an object")
        status = payload.get("status")
        if isinstance(status, str) and status.strip().lower() in _PROJECT_CLOSED:
            continue
        sessions = payload.get("sessions")
        if isinstance(sessions, list):
            protected.update(item for item in sessions if isinstance(item, str) and item)
    return frozenset(protected)


def _companion_session_id(path: Path, label: str) -> str | None:
    """Read a companion state file (``aida/state.json`` or ``librarian/state.json``) fail-closed.

    Unlike the runtime's tolerant helpers, a present but unreadable/corrupt
    companion state file raises :class:`GuardUnavailable` rather than returning
    ``None`` — protecting the companion session even when unpinned or paused.
    """
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise GuardUnavailable(f"{label}: {exc}") from exc
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        raise GuardUnavailable(f"{label}: invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise GuardUnavailable(f"{label}: not an object")
    sid = payload.get("session_id")
    if isinstance(sid, str) and sid:
        return sid
    if sid is None or sid == "":
        schema = payload.get("schema_version")
        if schema is not None and schema != 1:
            raise GuardUnavailable(f"{label}: unknown schema_version {schema!r}")
        return None
    raise GuardUnavailable(f"{label}: malformed session_id")


def _team_bridge_designated_session(config_dir: Path) -> str | None:
    """The Team Bridge designated Chief-of-Staff session id, read-only and fail-closed.

    Follows ``network/workset_probe.py:263-270`` (``Store.active_owner_readonly``
    + ``Store.designated_session_for_readonly``), never creating or migrating
    ``state.sqlite3``. If ``state.sqlite3`` exists and cannot be opened or
    queried, raises :class:`GuardUnavailable`.
    """
    from local_operator.team_bridge.store import Store, state_db_path

    db_path = state_db_path(Path(config_dir))
    try:
        exists = db_path.exists()
    except OSError as exc:
        raise GuardUnavailable(f"team_bridge/{db_path.name}: {exc}") from exc
    if not exists:
        return None
    try:
        store = Store(Path(config_dir))
        owner = store.active_owner_readonly()
        if owner is None:
            return None
        return store.designated_session_for_readonly(owner)
    except Exception as exc:  # noqa: BLE001 — existing but unreadable store fails closed
        raise GuardUnavailable(f"team_bridge/{db_path.name}: {type(exc).__name__}: {exc}") from exc


def _active_mesh_moves(config_dir: Path) -> frozenset[str]:
    """Session ids with a non-terminal move record under ``network/queue/move-<sid>.json``."""
    directory = Path(config_dir) / "network" / "queue"
    try:
        with os.scandir(directory) as entries:
            children = list(entries)
    except FileNotFoundError:
        return frozenset()
    except OSError as exc:
        raise GuardUnavailable(f"network/queue: {exc}") from exc
    protected: set[str] = set()
    for entry in children:
        if (
            entry.name.startswith(".")
            or not entry.name.startswith("move-")
            or not entry.name.endswith(".json")
        ):
            continue
        try:
            if not entry.is_file(follow_symlinks=False):
                continue
            payload = json.loads(Path(entry.path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise GuardUnavailable(f"network/queue/{entry.name}: {exc}") from exc
        if not isinstance(payload, dict):
            raise GuardUnavailable(f"network/queue/{entry.name}: not an object")
        phase = payload.get("phase")
        if isinstance(phase, str) and phase in _MESH_MOVE_TERMINAL_PHASES:
            continue
        stem = entry.name[len("move-") : -len(".json")]
        if stem:
            protected.add(stem)
        sid = payload.get("session_id")
        if isinstance(sid, str) and sid:
            protected.add(sid)
    return frozenset(protected)


@dataclass(frozen=True)
class ProtectionSnapshot:
    """Pass-scoped store-wide must-retain state, computed once per cleanup/hygiene pass.

    Centralises every store-wide deletion and scratchpad-reclaim guard so
    parent-class cleanup, delegated retention, and inactive parent scratchpad
    hygiene enforce ONE unified set-and-forget contract. Fails closed via
    :class:`GuardUnavailable` on unreadable store indexes (and records
    per-index unreadable flags for holds and relayed asks so per-session
    evaluations still surface exact reasons without ever deleting anything).
    """

    holds: dict[str, dict[str, Any]] = field(default_factory=dict)
    holds_unreadable: str | None = None
    pinned: frozenset[str] = frozenset()
    picker: tuple[str, ...] = ()
    recent: frozenset[str] = frozenset()
    open_projects: frozenset[str] = frozenset()
    aida_session_id: str | None = None
    librarian_session_id: str | None = None
    team_bridge_session_id: str | None = None
    active_mesh_moves: frozenset[str] = frozenset()
    live_runtime_sessions: frozenset[str] = frozenset()
    pending_wake_deliveries: frozenset[str] = frozenset()
    pending_wake_triggers: frozenset[str] = frozenset()
    pending_spooled_turns: frozenset[str] = frozenset()
    relayed_ask_origins: frozenset[str] = frozenset()
    relayed_ask_origins_unreadable: str | None = None
    live_resolved: Path | None = None

    @classmethod
    def build(
        cls,
        config_dir: Path,
        now: float | None = None,
        *,
        include_recent_keep: bool = True,
        live_dir: Path | None = None,
        pinned: frozenset[str] | None = None,
        open_projects: frozenset[str] | None = None,
    ) -> ProtectionSnapshot:
        """Build a fail-closed protection snapshot for ``config_dir`` at ``now``."""
        root = Path(config_dir)
        clock = time.time() if now is None else now
        sessions_dir = root / SESSIONS_DIRNAME

        holds_map: dict[str, dict[str, Any]] = {}
        holds_unreadable: str | None = None
        try:
            holds_map = read_holds(sessions_dir)
        except HoldsUnreadable as exc:
            holds_unreadable = str(exc)

        pinned_set = pinned_session_ids(root) if pinned is None else frozenset(pinned)
        picker_rows: tuple[str, ...] = ()
        recent_set: frozenset[str] = frozenset()
        if include_recent_keep:
            picker_rows = tuple(_picker_rows(root))
            recent_set = frozenset(picker_rows[:RECENT_KEEP])

        projects_set = (
            open_project_sessions(root) if open_projects is None else frozenset(open_projects)
        )
        aida_sid = _companion_session_id(root / "aida" / "state.json", "aida/state.json")
        librarian_sid = _companion_session_id(
            root / "librarian" / "state.json", "librarian/state.json"
        )
        bridge_sid = _team_bridge_designated_session(root)
        mesh_moves = _active_mesh_moves(root)
        runtime_sessions = _live_runtime_registry_sessions(root)
        wake_deliveries = _pending_wake_deliveries(root)
        wake_triggers = _pending_wake_triggers(root, clock)
        spooled_turns = _pending_spooled_turns(root)
        relayed_origins, relayed_unreadable = _relayed_ask_origins(root, clock)

        live_resolved: Path | None = None
        if live_dir is not None:
            try:
                live_resolved = live_dir.resolve()
            except OSError:
                live_resolved = None

        return cls(
            holds=holds_map,
            holds_unreadable=holds_unreadable,
            pinned=pinned_set,
            picker=picker_rows,
            recent=recent_set,
            open_projects=projects_set,
            aida_session_id=aida_sid,
            librarian_session_id=librarian_sid,
            team_bridge_session_id=bridge_sid,
            active_mesh_moves=mesh_moves,
            live_runtime_sessions=runtime_sessions,
            pending_wake_deliveries=wake_deliveries,
            pending_wake_triggers=wake_triggers,
            pending_spooled_turns=spooled_turns,
            relayed_ask_origins=relayed_origins,
            relayed_ask_origins_unreadable=relayed_unreadable,
            live_resolved=live_resolved,
        )


def _scratchpad_git_hazard(directory: Path) -> str | None:
    """Lazy wrapper around ``delegated_retention.scratchpad_git_hazard``."""
    from local_operator.session.delegated_retention import scratchpad_git_hazard

    return scratchpad_git_hazard(directory)


def session_deletion_protection(
    directory: Path,
    config_dir: Path,
    now: float | None = None,
    *,
    snapshot: ProtectionSnapshot | None = None,
    include_recent: bool = False,
    include_projects: bool = True,
    parents: set[str] | frozenset[str] = frozenset(),
    check_git_hazard: bool = False,
    live_resolved: Path | None = None,
    live_owner_gone: bool = False,
    settling_asks: bool = False,
) -> str | None:
    """Unified must-retain predicate for deletion AND scratchpad reclaim.

    Returns a short human-readable protection reason when ``directory`` MUST
    NOT be deleted or have its scratchpad wiped, or ``None`` when no
    must-retain signal holds. Fails closed on every error.
    """
    clock = time.time() if now is None else now
    sid = directory.name
    try:
        snap = (
            snapshot
            if snapshot is not None
            else ProtectionSnapshot.build(config_dir, clock, include_recent_keep=include_recent)
        )
    except GuardUnavailable as exc:
        logger.warning(
            "session cleanup: protection snapshot unavailable for %s (%s); keeping it",
            sid,
            exc,
        )
        return f"guard unavailable: {exc}"
    try:
        effective_live = live_resolved if live_resolved is not None else snap.live_resolved
        if effective_live is not None:
            try:
                if directory.resolve() == effective_live:
                    return "the current session"
            except OSError:
                return "cannot resolve path"
        if snap.holds_unreadable is not None:
            logger.error(
                "session cleanup: holds unreadable for %s (%s); keeping it",
                sid,
                snap.holds_unreadable,
            )
            return "operator holds unreadable"
        if sid in snap.holds:
            return "held by the operator"
        if sid in snap.pinned:
            return PINNED_REASON
        if snap.aida_session_id == sid:
            return AIDA_REASON
        if snap.librarian_session_id == sid:
            return LIBRARIAN_REASON
        if snap.team_bridge_session_id == sid:
            return TEAM_BRIDGE_REASON
        if sid in parents:
            return "parent session still active"
        if include_projects and sid in snap.open_projects:
            return OPEN_PROJECT_REASON
        if include_recent and sid in snap.recent:
            return f"one of the {RECENT_KEEP} most recent"
        if sid in snap.active_mesh_moves:
            return ACTIVE_MESH_MOVE_REASON
        if not live_owner_gone:
            if _claimed(directory, clock):
                return "claimed by a live process"
            if _lease_runtime_alive(directory):
                return "leased by a live process"
            if _writer_lock_busy(directory):
                return LIVE_WRITER_LOCK_REASON
            if sid in snap.live_runtime_sessions:
                return LIVE_RUNTIME_REGISTRY_REASON
        if _has_armed_wake(config_dir, sid) and not (
            settling_asks and _only_ask_deadline_wakes(config_dir, sid)
        ):
            return "has an armed wake"
        if sid in snap.pending_wake_deliveries:
            return PENDING_WAKE_DELIVERY_REASON
        if sid in snap.pending_wake_triggers:
            return PENDING_WAKE_TRIGGER_REASON
        if sid in snap.pending_spooled_turns:
            return PENDING_SPOOLED_TURN_REASON
        if _has_armed_monitor(config_dir, sid):
            return "has an armed monitor"
        if _has_spooled_mail(directory):
            return "has unread spooled mail"
        if not settling_asks:
            if _has_open_asks(directory):
                return _OPEN_ASK_GUARD
            if sid in snap.relayed_ask_origins:
                return RELAYED_ASK_ORIGIN_REASON
            if snap.relayed_ask_origins_unreadable is not None:
                return RELAYED_ASK_UNREADABLE_REASON
        if check_git_hazard:
            hazard = _scratchpad_git_hazard(directory)
            if hazard is not None:
                return SCRATCHPAD_GIT_HAZARD_REASON
    except Exception as exc:  # noqa: BLE001 — a guard that cannot answer keeps
        logger.warning("session cleanup: guard failed for %s (%r); keeping it", sid, exc)
        return f"guard failed: {type(exc).__name__}"
    return None


def _guard(
    directory: Path,
    config_dir: Path,
    now: float,
    *,
    live_owner_gone: bool = False,
    settling_asks: bool = False,
) -> str | None:
    """The hard guards for DELETION, in one place. Returns the guard's name
    when the directory must be kept, ``None`` when the policy may consider it.

    THE ASYMMETRY, which is why this is two layers and not one: deletion
    destroys what it removes. An unread spooled message or an ask that can still
    be answered is unrecoverable once the directory is gone — the user loses a
    message they were never shown, or a question they can still see on their
    phone. Compression does not: it rewrites the transcript and restores it on
    open, and the mail and asks live in ``inbox.jsonl``/``asks.jsonl``, which no
    compression path touches. So the two CONTENT probes must hold a deletion
    and must not narrow a rewrite; ``compression._keep_reason`` therefore calls
    :func:`_transcript_write_guard` and never this function. Narrowing _guard
    instead would make the reversible pass refuse the operator's real old
    transcripts (all 15 of a cloned store's sessions older than 30 days skipped
    on "has unread spooled mail"), and widening the rewrite guard to match this
    one would delete mail-protected sessions on a pass that has no business
    asking.

    Everything above the content probes is :func:`_transcript_write_guard`; the
    composition keeps one definition per probe and keeps ``live_owner_gone``
    meaning the same thing to both callers.

    ``settling_asks`` answers "what ELSE refuses?" for the one caller about to
    withdraw this session's asks itself (``delete_session``'s explicit delete):
    it skips the open-ask probe and an armed wake made only of those asks'
    hidden deadline rows, and reads every other guard as it stands. No policy
    pass passes it; they keep a session with an answerable question.
    """
    reason = _transcript_write_guard(
        directory,
        config_dir,
        now,
        live_owner_gone=live_owner_gone,
        settling_asks=settling_asks,
    )
    if reason is not None:
        return reason
    try:
        if not live_owner_gone and _writer_lock_busy(directory):
            return LIVE_WRITER_LOCK_REASON
        if _has_spooled_mail(directory):
            return "has unread spooled mail"
        if not settling_asks and _has_open_asks(directory):
            return _OPEN_ASK_GUARD
    except Exception as exc:  # noqa: BLE001 — a guard that cannot answer keeps
        logger.warning("session cleanup: guard failed for %s (%r); keeping it", directory.name, exc)
        return f"guard failed: {type(exc).__name__}"
    return None


# ---------------------------------------------------------------------------
# The policy
# ---------------------------------------------------------------------------


def _guard_refusal(reason: str, session_id: str) -> str:
    """The refusal sentence for ``reason``, with its remedy RESOLVED.

    The armed-wake door is a file, and a file the user has to go and find is not a
    door (design round 2, D8): the sentence carries ``wakes/<id>.json`` — the id
    resolved, no template — RELATIVE to the config directory, which is the form
    the CLI's own ghost row uses. A machine-absolute path was tried and rejected
    (desktop QA round 4, Q14): this is a sentence in a confirmation dialog for a
    conversation the user is looking at, and the host's layout is not part of it.
    Substituted rather than ``.format`` because the sentences are prose that may
    legitimately contain braces.
    """
    template = _GUARD_REFUSALS.get(reason)
    if template is None:
        return _GUARD_REFUSAL_FALLBACK
    return (
        template.replace("{wake_file}", f"wakes/{session_id}.json")
        .replace("{monitor_file}", f"monitors/{session_id}.json")
        .replace("{session_id}", session_id)
    )


def _is_delegated_dir(directory: Path) -> bool:
    """Whether ``directory`` is in the DELEGATED class (hidden origin).

    This is the class SPLIT, and it asks the LISTING question
    (``resume.is_user_session_origin``) — the same one every user-facing surface
    asks — so it is what keeps a hidden directory out of the PARENT class. It is
    NOT the deletion rule: :func:`_is_deletable_dir` is, and the two are kept
    apart on purpose (see :func:`deletable_origins`). Reads CLOSED toward the
    user: a missing, truncated or non-object ``origin.json`` reads as ``""``
    (the user's own), which puts the directory in the PARENT class — the one
    class the delegated pass never touches. Lazy import: ``resume`` is heavy and
    this module must stay light for the runtime child.
    """
    from local_operator.resume import is_user_session_origin, session_origin

    return not is_user_session_origin(session_origin(directory))


def _is_deletable_dir(directory: Path) -> bool:
    """Whether the delegated pass may REAP ``directory``, by its recorded origin.

    An allow-list (:func:`deletable_origins`), never an inversion of the
    visibility predicate. Everything else — an origin minted by a later build, a
    value this build does not know, and a missing/corrupt/empty marker (which
    reads as ``""``) — is kept. Ambiguity therefore costs disk, never a session
    nobody can recover.
    """
    from local_operator.resume import session_origin

    return session_origin(directory) in deletable_origins()


def _has_transcript(directory: Path) -> bool:
    """Whether the session holds a NON-EMPTY transcript, in any physical form.

    The physical source's size, so a compressed session still answers "yes, and
    it has content": the archive is the conversation, and stat-ing the absent
    plain name would report an empty session in the census.
    """
    source, _codec = compression.transcript_source(directory)
    try:
        return source.stat().st_size > 0
    except OSError:
        return False


def measure_session_dir(
    directory: Path, *, max_entries: int = CONTENTS_MAX_ENTRIES
) -> dict[str, Any]:
    """What a session directory HOLDS, bounded, for a removal receipt.

    ``transcript_bytes`` (the conversation itself), ``pad_bytes``/
    ``pad_entries`` (the scratchpad subtree, measured during the SAME walk that
    produces the total — a second walk of the pad would double the cost of the
    largest part of a session for no extra fact), ``bytes``/``entries`` (the
    whole directory), ``origin`` (origin.json's value), ``last_activity_at``
    (retention's ONE clock, rendered UTC ISO 8601), ``contents_complete`` (False
    when the walk was CAPPED at ``max_entries`` **or** any entry could not be
    read — both make every size a lower bound) and ``skipped_entries``.

    NEVER RAISES for a filesystem problem, and an unreadable subtree is NOT
    zero bytes: an ``OSError`` on a directory or an entry is counted in
    ``skipped_entries`` and clears ``contents_complete``. The census relies on
    that flag to refuse a size comparison — a 0000 pad read as "0 bytes" made
    it report a 2 MB content loss that was still on disk (review round 1, M1) —
    and a removal receipt that cannot see a subtree says so rather than
    understating the loss.
    """
    pad_root = os.path.join(os.fspath(directory), PAD_DIRNAME)
    contents: dict[str, Any] = {
        "transcript_bytes": 0,
        "pad_bytes": 0,
        "pad_entries": 0,
        "bytes": 0,
        "entries": 0,
        "origin": "",
        "last_activity_at": None,
        "contents_complete": True,
        "skipped_entries": 0,
    }
    transcript_file, _codec = compression.transcript_source(directory)
    try:
        # The PHYSICAL bytes the conversation occupies now (the journal, or the
        # archive that replaced it). A removal receipt states what is on disk, and
        # the census compares like with like across passes; a compressed session
        # reporting 0 would read as a 300 MB content loss.
        contents["transcript_bytes"] = transcript_file.stat().st_size
    except OSError:
        pass
    total = 0
    entries = 0
    pad_bytes = 0
    pad_entries = 0
    seen = 0
    complete = True
    skipped = 0
    stack: list[tuple[str, bool]] = [(os.fspath(directory), False)]
    while stack:
        current, in_pad = stack.pop()
        try:
            with os.scandir(current) as scanned:
                for entry in scanned:
                    seen += 1
                    if seen > max_entries:
                        complete = False
                        stack.clear()
                        break
                    entries += 1
                    if in_pad:
                        pad_entries += 1
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            child_in_pad = in_pad or entry.path == pad_root
                            stack.append((entry.path, child_in_pad))
                        elif entry.is_file(follow_symlinks=False):
                            size = entry.stat(follow_symlinks=False).st_size
                            total += size
                            if in_pad:
                                pad_bytes += size
                    except OSError:
                        # The entry exists (scandir listed it) but cannot be
                        # read: its bytes are unknown, not absent.
                        skipped += 1
                        continue
        except OSError:
            # The DIRECTORY itself could not be scanned. Count it so the
            # measurement cannot pass a partial walk off as complete.
            skipped += 1
            continue
    contents["bytes"] = total
    contents["entries"] = entries
    contents["pad_bytes"] = pad_bytes
    contents["pad_entries"] = pad_entries
    contents["skipped_entries"] = skipped
    contents["contents_complete"] = complete and skipped == 0
    try:
        from local_operator.resume import session_origin

        contents["origin"] = session_origin(directory) or ""
    except Exception:  # noqa: BLE001 — a label, never a reason to fail a receipt
        contents["origin"] = ""
    activity = session_activity(directory)
    if activity is not None:
        contents["last_activity_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(activity))
    return contents


class DirScanIncomplete(Exception):
    """Part of a tree could not be inspected, and the caller asked to know.

    Raised by :func:`bounded_dir_scan` in ``strict`` mode only. It carries the
    offending path and the reason so the caller can name them to the operator:
    "cannot be inspected" and "cannot be read" are different repair actions, and
    a bare exception type tells nobody which happened where.
    """

    def __init__(self, path: str, reason: str) -> None:
        self.path = path
        self.reason = reason
        super().__init__(f"{path}: {reason}")


#: How far AHEAD of the pass clock an entry's ``st_mtime`` may sit and still be
#: trusted as a genuine edit time (matching ``delegated_retention.MAX_BIRTH_SKEW_S``).
#: Beyond +24 h is an implausible synthetic future timestamp (e.g. a QA test
#: fixture stamping ``now + 688h``), which would otherwise hold a dead session as
#: "pad edited within 12h" indefinitely; falling back to ``st_ctime_ns`` (which
#: ``os.utime`` cannot forge into the future) keeps real recent writes protected
#: while unblocking stale future-stamped fixtures.
MAX_FUTURE_MTIME_SKEW_S = 86_400.0


def effective_mtime_ns(info: os.stat_result, now: float | None = None) -> int:
    """``st_mtime_ns`` for recency evaluation, clamping far-future mtimes to ``st_ctime_ns``."""
    clock = time.time() if now is None else now
    future_limit_ns = int((clock + MAX_FUTURE_MTIME_SKEW_S) * 1_000_000_000)
    if info.st_mtime_ns > future_limit_ns:
        return info.st_ctime_ns
    return info.st_mtime_ns


def bounded_dir_scan(
    directory: Path,
    max_entries: int = CONTENTS_MAX_ENTRIES,
    *,
    recency_max_entries: int | None = None,
    fresh_since_ns: int | None = None,
    strict: bool = False,
    now: float | None = None,
) -> tuple[int, int, int, bool]:
    """``(bytes, entries, newest_mtime_ns, truncated)`` under ``directory``.

    BYTES AND ENTRIES ARE BOUNDED AT ``max_entries`` and are LOWER BOUNDS once
    capped. One walk serves the size estimate a notice records, the entry count
    a cleanup-log row carries, and the newest mtime a caller may use as a safety
    signal, so the three can never disagree about what was measured.
    Deliberately not :func:`_dir_bytes` (an unbounded ``rglob`` that also
    follows into ``node_modules``): this runs per removed item.

    THE MTIME IS THE REASON THIS RETURNS FOUR VALUES. A caller about to delete a
    directory it takes whole (the content layer's shape arm) has no other cheap
    sight of a file written inside it. Its two questions have different costs
    and different stakes, so they carry different bounds: ``regency`` —
    ``recency_max_entries`` (default ``max_entries``) — may look further than
    the byte figure, because a size is only ever quoted in a notice while a
    recency answer decides whether work is destroyed. Every enumerated entry is
    statted, directories included: their own mtime changes when a file is added
    or removed beside them.

    ``truncated`` IS A FAIL-CLOSED SIGNAL: true means the walk stopped at the
    recency bound without finishing, so "no recent entry" is NOT established and
    the caller must keep what it was about to delete. ``fresh_since_ns`` lets a
    caller stop the moment a recent entry is seen (nothing later can make the
    subtree safer), which truncates the byte figure — safe only because that
    caller then keeps the whole item; ignore ``bytes`` in that case.

    ``strict`` IS FOR CALLERS THAT WILL DELETE ON THE ANSWER, AND ONLY FOR THEM.
    Non-strict mode swallows every ``OSError`` (an unstattable entry, a
    classification that fails, a subtree that cannot be scanned) and simply
    does not observe it — so ``newest_mtime_ns`` can come back blind to a fresh
    file it could not stat, and a caller that deletes on "no recent entry" would
    destroy exactly the work this walk exists to protect. Strict mode raises
    :class:`DirScanIncomplete` instead, carrying the path and the reason; the
    content layer turns that into a whole-pad abort. Non-strict is therefore
    only for callers that will NOT delete on the answer — the removal receipt
    and any size notice — which need a lower bound, not a verdict.

    Shared with ``delegated_retention`` — it lives HERE because the receipt
    writer needs the same walk and cannot import that module, not the other way
    round.
    """
    recency_cap = max_entries if recency_max_entries is None else recency_max_entries
    total = 0
    seen = 0
    newest = 0
    stack = [os.fspath(directory)]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    if seen >= recency_cap:
                        return total, min(seen, max_entries), newest, True
                    seen += 1
                    try:
                        info = entry.stat(follow_symlinks=False)
                    except OSError as exc:
                        if strict:
                            raise DirScanIncomplete(
                                entry.path, f"cannot be inspected ({exc.strerror or exc})"
                            ) from exc
                        continue
                    effective = effective_mtime_ns(info, now=now)
                    newest = max(newest, effective)
                    if fresh_since_ns is not None and effective >= fresh_since_ns:
                        # Recent activity found: the caller keeps the whole item,
                        # so its byte figure is never shown and the walk can stop.
                        return total, min(seen, max_entries), newest, False
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=False) and seen <= max_entries:
                            total += info.st_size
                    except OSError as exc:
                        if strict:
                            raise DirScanIncomplete(
                                entry.path, f"cannot be classified ({exc.strerror or exc})"
                            ) from exc
                        continue
        except OSError as exc:
            if strict:
                raise DirScanIncomplete(current, f"cannot be read ({exc.strerror or exc})") from exc
            continue
    return total, seen, newest, False


def _bounded_dir_stats(directory: Path, max_entries: int = CONTENTS_MAX_ENTRIES) -> tuple[int, int]:
    """``(bytes, entries)``: :func:`bounded_dir_scan` without the mtime figure.

    Kept as the name every existing caller uses, so adding the mtime observation
    could not silently change their shape.
    """
    total, seen, _newest, _truncated = bounded_dir_scan(directory, max_entries)
    return total, seen


def bounded_dir_bytes(directory: Path, max_entries: int = CONTENTS_MAX_ENTRIES) -> int:
    """Bytes under ``directory`` counting at most ``max_entries`` entries.

    A lower bound once capped. Deliberately not :func:`_dir_bytes` (an
    unbounded ``rglob`` that also follows into ``node_modules``): this runs only
    for the items about to be removed, so its cost is bounded per removal.
    """
    return _bounded_dir_stats(directory, max_entries)[0]


def _dir_bytes(directory: Path) -> int:
    total = 0
    try:
        for entry in directory.rglob("*"):
            try:
                if entry.is_file() and entry.name not in _SIDECAR_NAMES:
                    total += entry.stat().st_size
            except OSError:
                continue
    except OSError:
        pass
    return total


@dataclass
class _Entry:
    path: Path
    activity: float | None
    has_transcript: bool
    size: int


#: The reason a pinned session is kept, by the parent class and the delegated pass.
PINNED_REASON = "pinned by the operator"


def pinned_session_ids(config_dir: Path) -> frozenset[str]:
    """Session ids the operator pinned in the sidebar; raises :class:`GuardUnavailable`.

    The standing rule is "never remove a pinned session", and no cleanup path
    consulted pins before. Uses the strict reader (``load_pin_ids``), not
    ``read_pins``: the latter turns an unreadable file into ``[]``, which here
    would mean "remove everything the operator pinned". An ABSENT file is "nothing
    pinned". Read once per pass by each caller. Lazy import: ``local_operator.tui``
    is heavy and this module must stay light for the runtime child.
    """
    from local_operator.tui.sidebar_pins import load_pin_ids

    try:
        return frozenset(load_pin_ids(config_dir))
    except (OSError, ValueError) as exc:
        raise GuardUnavailable(f"sidebar-pins.json: {exc}") from exc


class GuardUnavailable(Exception):
    """A guard could not be evaluated, so the run must not proceed.

    Raised, not swallowed, because the alternative — an empty protected set
    — is a run with the guard silently gone: review round 3 (R3-1) measured
    5 → 12 of 15 removable with no ``skipped`` and nothing logged when the
    picker raised. :func:`run_cleanup` turns this into ``skipped`` + an
    ``errors`` count and removes nothing.
    """


def _picker_rows(config_dir: Path) -> list[str]:
    """Every id ``/resume`` would list, in the picker's order.

        Owned by ``resume.recent_sessions`` — ONE ranking, consumed by the picker
        and by this policy — and imported lazily because ``resume`` is heavier
        than this module wants at import. The first :data:`RECENT_KEEP` are the
        recent guard; the whole list is the unit ``max_sessions`` counts in. A
        picker that cannot be listed is a guard that cannot be evaluated:
        :class:`GuardUnavailable`, never an empty list.

        ``revalidate=True`` IS THE GUARD, NOT AN OPTIMISATION KNOB. The scan
        normally serves an armed fast path that can report a session as hidden for
        up to ``REVALIDATE_EVERY`` polls after its marker was removed — cheap and
        correct for a sidebar that re-polls every 2 seconds and self-heals. But
        the recent-N guard IS this listing, so a session missing from it is not
        merely invisible here: it is UNPROTECTED, and this module deletes. Agent
        review round 1 (R2) reproduced it in production order — the TUI's first
        poll arms the path, the operator deletes ``origin.json`` by hand (the
        supported un-hide gesture), and startup maintenance 0.75 s later chose
        that session for removal while a fresh scan protected it as "one of the
        10 most recent". Deletion is irreversible; a stale display is not.

        The cost is deliberate and measured: this scan is 4,101 syscalls against
        an armed scan's 151 on a 4,000-directory store, paid ONCE per cleanup run
        — startup maintenance and periodic sweeps — rather than every 2 seconds,
        which is the poll this optimisation exists to make cheap. The sidebar's
        own steady-state poll is unchanged at 266 and still flat across a 40x
        store. It also makes the guard independent of whichever poll happened to
        precede it, which is the property that makes this decidable at all, and it
        does not starve the sidebar's repair: a forced revalidation rewrites the
        verdict cache, so a hand-un-hidden session becomes visible at that scan
        rather than later.

        ``include_archived=True`` IS LOAD-BEARING, and it is the one place in the
        codebase that must override the listing's default. An archived session is
        hidden from every list a user browses, but it is still the user's work and
        still something this policy protects: with the default filter it would
    drop out of the recent-N guard the moment it was archived — precisely the
        sessions a user archives are the OLDER ones, so it would drop straight
        into the ranked set every limit draws from — and a routine sweep would
        delete the archive. Archive hides a conversation; it does not declare it
        disposable, and nothing else in this module may read the listing with the
        archive filter on.
    """
    try:
        from local_operator.resume import recent_sessions

        return [
            name
            for name, _stamp in recent_sessions(
                config_dir,
                limit=None,
                revalidate=True,
                include_archived=True,
                # Same reason as the archive flag: this listing is a deletion
                # authority, and its view of the store must not change because
                # the listings now leave temporary chats out.
                include_temporary=True,
            )
        ]
    except Exception as exc:  # noqa: BLE001 — re-raised as the typed refusal
        raise GuardUnavailable(f"recent-session picker: {type(exc).__name__}: {exc}") from exc


def _origin_label(directory: Path) -> str:
    """``"user"`` or the recorded origin, for a row a human has to judge."""
    try:
        from local_operator.resume import session_origin

        return session_origin(directory) or "user"
    except Exception:  # noqa: BLE001 — a label, never a reason to fail
        return "user"


def _session_title(directory: Path) -> str:
    """The name ``/resume`` would show for this directory, or ``""``.

    Resolved through ``resume.session_name`` so the CLI list and the picker
    agree on what a session is called. Import-lazy: ``resume`` is heavy and
    this runs only for the directories the policy CHOSE, never for the scan.
    """
    try:
        from local_operator.resume import session_name

        return session_name(directory, max_chars=48)
    except Exception:  # noqa: BLE001 — a name is a courtesy, never a reason to fail
        return ""


def _observe(callback: Callable[..., None] | None, *args: Any) -> None:
    """Call a display observer; its failure never changes a cleanup decision."""
    if callback is None:
        return
    try:
        callback(*args)
    except Exception:  # noqa: BLE001 — display only
        logger.debug("session cleanup: observer callback failed", exc_info=True)


def run_cleanup(
    config_dir: Path,
    policy: CleanupPolicy,
    *,
    live_dir: Path | None = None,
    now: float | None = None,
    dry_run: bool = False,
    force: bool = False,
    actor: str = "startup",
    on_plan: Callable[[Candidate], None] | None = None,
    on_kept: Callable[[str, str], None] | None = None,
) -> CleanupResult:
    """Apply ``policy`` to ``config_dir/sessions``.

    ``on_plan(row)`` / ``on_kept(name, guard)`` are display observers for the
    CLI's preview: called as each candidate is DECIDED (chosen by the first limit
    that takes it, or kept by a guard), with the values ``result.chosen`` /
    ``result.protected`` end up holding, so a streamed listing never differs from
    the final one. They fire while the PLAN is decided (a real run applies it
    later, in :func:`apply_cleanup`, which they do not observe) and a failing
    observer never changes a decision.

    THE MASTER SWITCH GOVERNS EVERY CALLER. Round 1 let the CLI run with
    ``enabled: false`` on the theory that typing the command was consent;
    QA (Q1), UX (U2) and review (R1-5) each showed why that is the incident's
    shape: ``/settings`` leaves the limits in the file when the switch is
    turned OFF, so a user who read "off: nothing ever removes a session
    directory" and then ran the command "to see what it would do" lost 16 of
    34 sessions. Now ``enabled: false`` means nothing is removed by anyone
    unless ``force`` is set — and the CLI sets it only for ``--force``, after
    listing and confirming. A dry run with the switch off still LISTS what
    the limits would take (safe and useful) and reports ``skipped`` so the
    caller can say the switch is off.

    ``actor`` is recorded in the cleanup log: ``"startup"`` for the
    maintenance pass, ``"cli"`` for ``lop sessions cleanup``.

    Selection order, deliberately from least to most aggressive, with each
    limit re-checking the guards on its own candidates:

    1. ``remove_empty`` — directories with no non-empty transcript.
    2. ``max_inactive_days`` — last activity (:func:`session_activity`: the
       transcript's or the mail spool's mtime, never a sidecar's, never the
       directory's) older than the limit.
    3. ``max_sessions`` — beyond the N most recently active CONVERSATIONS
       SHOWN BY ``/resume``, oldest first.
    4. ``max_total_bytes`` — least recently active first until under budget.

    Only directories WITH activity are ranked; a never-active directory is
    outside the ranked set, never counts toward ``max_sessions`` or
    :data:`RECENT_KEEP`, and is only a ``remove_empty`` candidate (U11). The
    first :data:`RECENT_KEEP` rows of ``/resume`` — exactly what
    ``resume.recent_sessions`` lists — are excluded from every limit (Q8).

    ``max_sessions`` COUNTS IN THE PICKER'S UNIT. "Keep 50 sessions" to a
    user means the 50 conversations ``/resume`` shows; on a store that is
    85% subagent-origin, counting every transcript made ``max_sessions: 50``
    remove 21 of the user's 31 conversations while the picker read
    "31 sessions" (UX round 3, U15). So the cap ranks ONLY the rows
    ``recent_sessions`` lists (user-origin, with activity); a subagent-origin
    transcript is never a ``max_sessions`` candidate — a cap on those, if
    ever wanted, is a separately named setting. The age and byte limits are
    about staleness and disk, not about "how many conversations", and still
    consider every ranked directory.
    Ties on the activity clock break on the directory NAME so a dry run and
    the real run pick the same directories on any filesystem (R1-11).

    A real run is a plan followed by :func:`apply_cleanup` on that exact
    plan; a caller that previewed first should pass its preview to
    :func:`apply_cleanup` rather than calling this again (R2-2).
    """
    result = CleanupResult(dry_run=dry_run)
    if not policy.enabled and not force and not dry_run:
        result.skipped = "disabled"
        return result
    if not policy.has_any_limit:
        result.skipped = "no limits configured"
        return result
    sessions_dir = config_dir / SESSIONS_DIRNAME
    if not sessions_dir.is_dir():
        result.skipped = "no store"
        return result

    moment = now if now is not None else time.time()
    live_resolved: Path | None = None
    if live_dir is not None:
        try:
            live_resolved = live_dir.resolve()
        except OSError:
            live_resolved = None

    entries: list[_Entry] = []
    try:
        # A hidden directory is a SIDECAR, not a conversation (review M1):
        # ``sessions/.cleanup-manifests/`` holds the content pass's path-level
        # reclaim records, and ``sessions/.cleanup-log.jsonl`` lives beside them.
        # Counting a sidecar as a transcriptless user session let `remove_empty`
        # delete the whole audit trail and log a phantom row.
        children = [
            child
            for child in sessions_dir.iterdir()
            if child.is_dir() and not child.name.startswith(".")
        ]
    except OSError as exc:
        logger.warning("session cleanup: cannot scan %s: %s", sessions_dir, exc)
        result.errors += 1
        return result
    for child in children:
        try:
            # PARENT CLASS ONLY. Delegated sessions are another class with their
            # own policy (``delegated_retention``); counting them here made
            # ``max_total_bytes`` trim a user's conversations to make room for
            # subagent transcripts, and ``_dir_bytes`` walk 64 GB of them. A
            # directory that cannot be classified is the user's (see
            # :func:`_is_delegated_dir`), so it stays in this class. ``scanned``
            # is therefore the PARENT population, so the dry run's "scanned N"
            # is the number of conversations the limits could have seen.
            try:
                delegated = _is_delegated_dir(child)
            except (
                Exception
            ):  # noqa: BLE001 — cannot classify: it is the user's, kept in this class
                # (an ImportError of ``resume`` lands here too; the picker guard
                # below then refuses the whole run, exactly as it always did).
                delegated = False
            if delegated:
                continue
            result.scanned += 1
            if live_resolved is not None and child.resolve() == live_resolved:
                result.protected.append((child.name, "the current session"))
                _observe(on_kept, child.name, "the current session")
                continue
            entries.append(
                _Entry(child, session_activity(child), _has_transcript(child), _dir_bytes(child))
            )
        except OSError:
            continue

    # THE RANKED SET IS ONLY DIRECTORIES WITH ACTIVITY. A directory that has
    # never been worked in (no transcript, no spool — every idle open-and-quit
    # launch) has no place in "the N most recently active": it is not a
    # conversation, and ranking it by any fallback made each such launch
    # displace a real one (UX round 2, U11: eleven launches emptied an
    # 8-session store under `max_sessions: 5`). It is only ever a
    # `remove_empty` candidate. Newest first; equal stamps fall back to the
    # name so the order is a property of the store, not of `iterdir`.
    ranked = sorted(
        (entry for entry in entries if entry.activity is not None),
        key=lambda entry: (-(entry.activity or 0.0), entry.path.name),
    )
    never_active = [entry for entry in entries if entry.activity is None]
    # THE RECENT-N GUARD IS THE PICKER'S FIRST PAGE, LITERALLY. ``recent``
    # is what ``resume.recent_sessions(limit=RECENT_KEEP)`` returns — the
    # same function, the same rows, the same order the user sees on
    # ``/resume``. The policy used to rank every directory for this guard
    # while the picker lists only transcripted, user-origin sessions; on a
    # real store that is 179/210 subagent-origin the two sets did not
    # intersect at all, and ``max_sessions: 12`` would have removed 9 of the
    # 10 rows the user could see (QA round 2, Q8). Subagent-origin sessions
    # are real transcripts and rank under ``max_sessions`` by activity like
    # any other — they are never "empty" — but they are not on the picker,
    # so they are not what this guard protects.
    try:
        snapshot = ProtectionSnapshot.build(
            config_dir,
            moment,
            include_recent_keep=True,
            live_dir=live_dir,
        )
    except GuardUnavailable as exc:
        logger.warning("session cleanup: REFUSING to run, %s", exc)
        result.skipped = f"guard unavailable: {exc}"
        result.errors += 1
        return result
    visible = set(snapshot.picker)
    chosen: dict[str, Candidate] = {}

    # A directory several limits would take is reported once, under the first
    # guard that saved it; without this a dry run listed the same session
    # per limit.
    protected_seen: set[str] = set()

    def protect(name: str, guard: str) -> None:
        if name not in protected_seen:
            protected_seen.add(name)
            result.protected.append((name, guard))
            _observe(on_kept, name, guard)

    def consider(entry: _Entry, policy_name: str, reason: str) -> bool:
        name = entry.path.name
        if name in chosen:
            return True
        guard = session_deletion_protection(
            entry.path,
            config_dir,
            moment,
            snapshot=snapshot,
            include_recent=True,
            include_projects=True,
            check_git_hazard=True,
            live_resolved=live_resolved,
        )
        if guard is not None:
            protect(name, guard)
            return False
        idle = 0.0 if entry.activity is None else max(0.0, (moment - entry.activity) / 86400.0)
        chosen[name] = Candidate(
            name,
            policy_name,
            reason,
            title=_session_title(entry.path) if entry.has_transcript else "",
            idle_days=idle,
            size_bytes=entry.size,
            origin=_origin_label(entry.path),
            active=entry.activity is not None,
        )
        _observe(on_plan, chosen[name])
        return True

    if policy.remove_empty:
        for entry in [*never_active, *ranked]:
            if not entry.has_transcript:
                consider(entry, "remove_empty", "no transcript")

    if policy.max_inactive_days:
        cutoff = moment - policy.max_inactive_days * 86400.0
        for entry in ranked:
            activity = entry.activity or 0.0
            if activity < cutoff:
                # The row already carries the exact idle age; repeating it
                # rounded here read as `idle 10d > 10d` on a 10.0001-day
                # session. The reason states the LIMIT, the column the fact.
                consider(
                    entry,
                    "max_inactive_days",
                    f"idle over {policy.max_inactive_days}d",
                )

    if policy.max_sessions:
        # Walk oldest-first and stop once the KEPT count fits the cap. Not a
        # positional slice of the ranked list: a guarded row (a picker row,
        # a live claim) that sits inside the top-N slice would otherwise
        # shield everything newer than it from ever being considered, and
        # the cap would silently not apply (Q8's scenario: 10 older picker
        # rows guarded, 7 newer subagent runs, cap 12 -> the 5 oldest
        # subagent runs must go). Ranked over the PICKER'S rows only (U15):
        # ``kept`` is the number the user would read off ``/resume``.
        survivors = [
            entry
            for entry in ranked
            if entry.path.name in visible and entry.path.name not in chosen
        ]
        kept = len(survivors)
        for entry in reversed(survivors):  # oldest first
            if kept <= policy.max_sessions:
                break
            if consider(
                entry,
                "max_sessions",
                f"beyond newest {policy.max_sessions}",
            ):
                kept -= 1

    if policy.max_total_bytes:
        survivors = [entry for entry in ranked if entry.path.name not in chosen]
        total = sum(entry.size for entry in survivors)
        for entry in reversed(survivors):  # least recently active first
            if total <= policy.max_total_bytes:
                break
            if consider(
                entry,
                "max_total_bytes",
                f"store over {policy.max_total_bytes // 1024} kB",
            ):
                total -= entry.size

    result.chosen = list(chosen.values())
    if dry_run and not policy.enabled and not force:
        # Listed, not removed, and the caller is told why: the switch is off.
        result.skipped = "disabled"
    if dry_run:
        result.removed = list(result.chosen)
        return result
    return apply_cleanup(config_dir, result, actor=actor, now=moment)


def apply_cleanup(
    config_dir: Path,
    plan: CleanupResult,
    *,
    actor: str,
    now: float | None = None,
) -> CleanupResult:
    """Remove EXACTLY the set ``plan`` chose, re-checking only the hard guards.

    The CLI shows the user a plan (a dry run), asks, then removes. If the
    removal were a second scan, a session created between the prompt and the
    ``yes`` would shift the recent-N window and a row shown as KEPT could be
    removed (review round 2, R2-2 — reproduced). So the set is fixed here:
    nothing is re-ranked, nothing is added. What IS re-checked is whether a
    chosen directory has since acquired a live claim, an armed wake or
    unread mail, because those are facts about NOW and refusing is always the
    safe side. A directory that is no longer there is not an error.
    """
    moment = now if now is not None else time.time()
    sessions_dir = config_dir / SESSIONS_DIRNAME
    result = CleanupResult(scanned=plan.scanned, protected=list(plan.protected))
    result.chosen = list(plan.chosen)
    result.skipped = plan.skipped
    try:
        # Re-read store-wide protections at APPLY time: a pin, hold, project
        # link, wake delivery, or active move placed between preview and
        # confirmation must still protect the row (RECENT_KEEP stays fixed to
        # the preview per R2-2).
        snapshot = ProtectionSnapshot.build(config_dir, moment, include_recent_keep=False)
    except GuardUnavailable as exc:
        logger.warning("session cleanup: REFUSING to apply, %s", exc)
        result.skipped = f"guard unavailable: {exc}"
        result.errors += 1
        return result
    for candidate in plan.chosen:
        target = sessions_dir / candidate.session
        if not target.is_dir():
            continue
        guard = session_deletion_protection(
            target,
            config_dir,
            moment,
            snapshot=snapshot,
            include_recent=False,
            include_projects=True,
            check_git_hazard=True,
        )
        if guard is not None:
            result.protected.append((candidate.session, f"{guard} (since the preview)"))
            continue
        try:
            done = remove_session_dir(
                target,
                config_dir=config_dir,
                policy=candidate.policy,
                reason=candidate.reason,
                actor=actor,
                title=candidate.title,
            )
        except OSError as exc:
            logger.warning("session cleanup: cannot remove %s: %s", candidate.session, exc)
            result.errors += 1
            continue
        if done:
            result.removed.append(candidate)
            _forget_wake_entry(config_dir, candidate.session)
            _forget_monitor_entry(config_dir, candidate.session)
    return result


def _forget_wake_entry(config_dir: Path, session: str) -> None:
    """A removed session cannot have a wake fire for it; drop its index entry.

    REACHABLE since U2: a DORMANT entry no longer refuses the delete, so a
    stopped conversation whose reminder was put to sleep is removed together with
    that entry. An ARMED entry still refuses above, which is why this stays
    best-effort — it is cleanup for the case the guard now lets through, not a
    step the delete depends on."""
    try:
        from local_operator.wakes.store import remove_entry

        remove_entry(config_dir, session)
    except Exception:  # noqa: BLE001
        pass


def _forget_monitor_entry(config_dir: Path, session: str) -> None:
    """A removed session cannot have a monitor fire for it: drop its index
    entry AND its per-monitor state directory (§11.5).

    The ``_forget_wake_entry`` twin — reachable for the same reason (a dormant,
    disabled or expired entry no longer refuses the delete), best-effort for
    the same reason: cleanup for the case the guard now lets through, not a
    step the delete depends on. The state directory (counters + snapshot
    blobs) goes with it; leaving it would be orphaned bytes no reader consults.
    """
    try:
        from local_operator.monitors import store as monitor_store
        from local_operator.monitors.state import remove_session_state

        remove_session_state(config_dir, session)
        monitor_store.remove_entry(config_dir, session)
    except Exception:  # noqa: BLE001
        pass


def cleanup_from_config(
    config_manager: Any, config_dir: Path, *, live_dir: Path | None = None
) -> CleanupResult:
    """The startup entry point. Reads the policy and runs it — which, with the
    default config, means reading five keys and returning."""
    policy = policy_from_config(config_manager)
    if not policy.enabled:
        return CleanupResult(skipped="disabled")
    result = run_cleanup(config_dir, policy, live_dir=live_dir, actor="startup")
    if result.removed:
        logger.warning(
            "session cleanup: removed %d of %d sessions (see %s)",
            len(result.removed),
            result.scanned,
            config_dir / SESSIONS_DIRNAME / CLEANUP_LOG_NAME,
        )
        write_last_cleanup(config_dir / SESSIONS_DIRNAME, result, actor="startup")
    return result


def write_last_cleanup(sessions_dir: Path, result: CleanupResult, *, actor: str) -> None:
    """Record a removing pass in :data:`LAST_CLEANUP_NAME` for the TUI to announce."""
    policies: dict[str, int] = {}
    origins: dict[str, int] = {}
    for candidate in result.removed:
        policies[candidate.policy] = policies.get(candidate.policy, 0) + 1
        origins[candidate.origin] = origins.get(candidate.origin, 0) + 1
    # A pass that only swept never-active directories is recorded but
    # pre-acknowledged: nothing a user worked in went, so there is nothing
    # to announce (N6). ``quiet`` says why the flag is already set.
    quiet = bool(result.removed) and all(not candidate.active for candidate in result.removed)
    payload = {
        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "actor": actor,
        "pid": os.getpid(),
        "removed": len(result.removed),
        "scanned": result.scanned,
        "policies": policies,
        "origins": origins,
        "record": str(sessions_dir / CLEANUP_LOG_NAME),
        "acknowledged": quiet,
        "quiet": "only never-active directories were removed" if quiet else None,
    }
    _write_record(sessions_dir / LAST_CLEANUP_NAME, payload)


def _write_record(path: Path, payload: Any) -> bool:
    """tmp + ``os.replace``: a viewer never reads a half-written record.

    Same shape as ``resume._save_origin_cache``. The ``os.replace`` here is
    on a FILE beside the session directories, never on one of them; the
    deletion guard allow-lists this call by name for that reason (R3-4).
    """
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        logger.warning("session cleanup: cannot write %s: %s", path.name, exc)
        try:
            tmp.unlink()
        except OSError:
            pass
        return False
    return True


def take_unannounced_cleanup(
    sessions_dir: Path, *, runtime_pid: int | None = None
) -> dict[str, Any] | None:
    """The last removing pass if no viewer has announced it yet, marking it
    announced; ``None`` otherwise.

    WHO ANNOUNCES: the viewer attached to the runtime that did the removing,
    when there is one. The record names the removing ``pid``; a caller whose
    ``runtime_pid`` is that pid takes the record outright. Any OTHER viewer
    defers while that pid is still alive — its own viewer is about to look
    — and takes it only once the writer is gone (a headless run, a runtime
    that exited before its viewer attached). Without this rule the notice
    went to whichever terminal read the file first: term2 announced what
    term1's runtime had removed while term1 stayed blank (UX round 3, U14).
    ``runtime_pid=None`` (a cold viewer, no runtime yet) defers the same way.

    Read-then-rewrite without a lock: two viewers of the SAME runtime
    adopting in the same instant could both announce, which is the harmless
    direction. A malformed or unreadable file is treated as "nothing to
    announce" — the jsonl and the WARNING still hold the facts.
    """
    path = sessions_dir / LAST_CLEANUP_NAME
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or payload.get("acknowledged") or not payload.get("removed"):
        return None
    writer = payload.get("pid")
    if isinstance(writer, int) and not isinstance(writer, bool) and writer != runtime_pid:
        if _process_alive(writer) and writer != os.getpid():
            # The removing runtime is still up: its own viewer announces.
            return None
    payload["acknowledged"] = True
    if not _write_record(path, payload):
        # Announced anyway — the facts are true — but a record that cannot be
        # flipped announces on every boot, which is worth one diagnosable line.
        logger.debug("session cleanup: %s is not writable; the notice will repeat", path)
    return payload


def _counts(value: Any, joiner: str) -> str:
    """``"3 by remove_empty, 2 by max_sessions"`` (``joiner=" by "``) or
    ``"2 user, 3 subagent"`` (``joiner=" "``) from a ``{name: count}``
    mapping, tolerating any shape: a hand-edited or newer-schema record must
    still format (R3-2)."""
    if not isinstance(value, dict):
        return ""
    parts: list[str] = []
    for name, count in sorted(value.items(), key=lambda item: str(item[0])):
        if isinstance(count, bool) or not isinstance(count, (int, float)):
            continue
        parts.append(f"{int(count)}{joiner}{name}")
    return ", ".join(parts)


def format_cleanup_notice(payload: Any) -> str:
    """The one-line transcript notice for a removing pass.

    Total, not partial: every field is read defensively because this runs at
    boot and a malformed record must never take the app down (review round
    3, R3-2: ``"removed": "many"`` crashed the first frame). ``payload`` is
    typed ``Any`` for the same reason — the caller has already checked it is
    a dict, but this function must not depend on that.
    """
    if not isinstance(payload, dict):
        payload = {}
    try:
        removed = int(payload.get("removed") or 0)
    except (TypeError, ValueError):
        removed = 0
    by = _counts(payload.get("policies"), " by ")
    origins = _counts(payload.get("origins"), " ")
    noun = "session" if removed == 1 else "sessions"
    record = payload.get("record")
    record = str(record) if isinstance(record, str) and record else CLEANUP_LOG_NAME
    home = os.path.expanduser("~")
    if record.startswith(home + os.sep):
        record = "~" + record[len(home) :]
    detail = "; ".join(part for part in (by, origins) if part)
    # Authored rows, one per clause: a NoticeBlock treats a newline as a row
    # boundary and wraps each row on its own, so the count, the record, the
    # preview command and the off-switch each keep their words together.
    # Left to the fold, 100 columns broke `lop / sessions cleanup` across
    # rows and stranded `/settings › Session cleanup` alone on the last one
    # (design round 3, N7). A clause that is still too wide for the column
    # wraps inside itself, which is the least bad break.
    return "\n".join(
        (
            f"session cleanup removed {removed} {noun} at launch"
            + (f" ({detail})" if detail else ""),
            f"record: {record}",
            "preview next time: lop sessions cleanup --dry-run",
            "turn off: /settings › Session cleanup",
        )
    )


# ---------------------------------------------------------------------------
# The temporary-chat pass
# ---------------------------------------------------------------------------
#
# A temporary chat (``session/temporary.py``) is the user's own conversation,
# marked to be deleted after a window of inactivity. The pass is modelled on
# :func:`delete_session`, NOT on :func:`run_cleanup`: the mark is a per-session
# opt-in, so neither ``CleanupPolicy.enabled`` nor ``RECENT_KEEP`` applies (a
# temporary chat is usually among the ten most recent, so the parent-class
# policy would never expire it). Every hard guard still applies, and every
# removal still goes through :func:`remove_session_dir`.

#: The cleanup-log ``policy`` for a temporary chat that expired, and for the
#: settled subagent runs it launched (removed with it, see the cascade).
TEMPORARY_POLICY = "temporary"
TEMPORARY_CHILD_POLICY = "temporary-child"

#: Per-pass bounds. A pass removes at most this many chats, so a clock jump or
#: a mass-marked store degrades into several passes rather than one long one.
TEMPORARY_PASS_CAP = 50
TEMPORARY_CASCADE_DEPTH = 4
TEMPORARY_CASCADE_MAX = 256

#: Beside the store (not inside it: the store directory is listed as sessions),
#: the same placement as the delegated sweep's lock.
TEMPORARY_LOCK_NAME = "temporary-sweep.lock"

#: A pass younger than this makes the next tick skip: every process hosts a
#: sweeper, and the lock alone would let N processes each run a pass a minute.
TEMPORARY_FRESH_S = 55.0

#: ``_guard`` reasons → hold codes (the closed set in ``temporary.HOLD_CODES``).
_TEMPORARY_GUARD_HOLDS: dict[str, str] = {
    "held by the operator": "operator_hold",
    "operator holds unreadable": "cannot_verify",
    "claimed by a live process": "running",
    "leased by a live process": "running",
    "has an armed wake": "armed_wake",
    "has an armed monitor": "armed_monitor",
    "has unread spooled mail": "unread_mail",
    "has an open ask": "open_ask",
}

#: An unseen completion holds a temporary chat at most this long after the
#: chat's last activity, so a result nobody will ever look at cannot keep a
#: "temporary" conversation forever.
TEMPORARY_UNSEEN_CAP_S = 24 * 3600.0


@dataclass
class TemporaryPassResult:
    """What one temporary pass decided. ``skipped`` is non-empty when it ran nothing."""

    evaluated: int = 0
    expired: list[str] = field(default_factory=list)
    held: dict[str, str] = field(default_factory=dict)
    children: list[str] = field(default_factory=list)
    errors: int = 0
    skipped: str = ""


def _temporary_hold_for_reason(reason: str, directory: Path | None = None) -> str:
    """Map a ``_guard`` reason to a hold code; anything unknown cannot be verified.

    AN OPEN ASK OUTRANKS THE WAKE IT ARMED (QA Q5). The ``ask`` tool arms a
    hidden ``ask_timeout`` wake for its deadline, and ``_guard`` probes wakes
    (in :func:`_transcript_write_guard`) before it reaches the open-ask probe,
    so a chat waiting on a question reported "kept while a wake is set" and
    ``open_ask`` was unreachable for any ask with a deadline. The guard order
    is left alone -- it is shared with ordinary cleanup and compression, and
    either reason holds -- and only the WORD the user sees is corrected.
    """
    if reason == "has an armed wake" and directory is not None:
        try:
            if _has_open_asks(directory):
                return "open_ask"
        except Exception:  # noqa: BLE001 — the wake still holds; its word stands
            logger.debug("temporary pass: open-ask probe failed", exc_info=True)
    return _TEMPORARY_GUARD_HOLDS.get(reason, "cannot_verify")


def _temporary_live_hold(directory: Path, config_dir: Path) -> str:
    """``on_screen`` when a viewer is attached to this chat's runtime, else ``running``."""
    try:
        from local_operator.session.runtime import registry

        for record, state in registry.scan(config_dir, reap=False):
            if state == "stale" or getattr(record, "session_id", "") != directory.name:
                continue
            if getattr(record, "watching", False):
                return "on_screen"
    except Exception:  # noqa: BLE001 — either answer holds; running is the safe word
        logger.debug("temporary pass: could not read the runtime registry", exc_info=True)
    return "running"


#: ``TemporaryPassResult.skipped`` for a store with no mark and no leftover state.
TEMPORARY_NOTHING_MARKED = "nothing marked"


def _marked_temporary_dirs(sessions_dir: Path) -> list[Path]:
    """Every session directory carrying a ``temporary.json`` (a stat each).

    Existence only: the pass reads each mark with its OWN clock
    (``read_mark(now=...)``), so a candidate is never decided here.
    """
    from local_operator.session.temporary import MARK_NAME

    found: list[Path] = []
    try:
        with os.scandir(sessions_dir) as entries:
            for entry in entries:
                if entry.name.startswith("."):
                    continue
                try:
                    if not entry.is_dir(follow_symlinks=False):
                        continue
                except OSError:
                    continue
                if os.path.exists(os.path.join(entry.path, MARK_NAME)):
                    found.append(Path(entry.path))
    except FileNotFoundError:
        return []
    found.sort(key=lambda path: path.name)
    return found


class _EmptyProjectLookup:
    """Sentinel used when ``projects/`` does not exist so per-session checks skip stat."""

    @staticmethod
    def projects_for_session(_session_id: str) -> tuple[Any, ...]:
        return ()


_NO_PROJECTS = _EmptyProjectLookup()


def _temporary_extra_hold(
    directory: Path,
    config_dir: Path,
    now: float,
    *,
    activity: float | None,
    attention: dict[str, dict[str, Any]] | None,
    attention_failed: bool,
    pinned: frozenset[str] | None,
    project_registry: Any | None = None,
    project_registry_failed: bool = False,
) -> str | None:
    """The holds beyond ``_guard``, in the contract's order; ``None`` when free.

    Every probe that cannot answer returns ``cannot_verify``: the pass deletes,
    so "could not tell" keeps the chat.
    """
    from local_operator.session import delegated_retention as dr
    from local_operator.session.attention import conversation_identity
    from local_operator.session.runtime.presence import desktop_attending_session

    session_id = directory.name
    try:
        if desktop_attending_session(session_id, config_dir):
            return "on_screen"
    except Exception:  # noqa: BLE001
        return "cannot_verify"
    roster = directory / dr.ROSTER_NAME
    if roster.exists():
        try:
            if dr.roster_children(roster):
                return "running"
        except Exception:  # noqa: BLE001 — an unreadable roster may hide a live child
            return "cannot_verify"
    if attention_failed:
        return "cannot_verify"
    state = (attention or {}).get(conversation_identity(directory)) or {}
    if state.get("unseen") and activity is not None and now - activity < TEMPORARY_UNSEEN_CAP_S:
        return "unseen_result"
    try:
        if dr.scratchpad_git_hazard(directory):
            return "unsaved_files"
    except Exception:  # noqa: BLE001
        return "cannot_verify"
    if pinned is None:
        return "cannot_verify"
    if session_id in pinned:
        return "linked"
    if project_registry_failed:
        return "cannot_verify"
    try:
        registry = project_registry
        if registry is None:
            projects_dir = Path(config_dir) / "projects"
            try:
                os.stat(projects_dir)
            except FileNotFoundError:
                return None
            from local_operator.notifications.items import shared_project_registry

            registry = shared_project_registry(config_dir).registry_for_read(force_scan=True)
        if registry.projects_for_session(session_id):
            return "linked"
    except Exception:  # noqa: BLE001
        return "cannot_verify"
    return None


def _append_temporary_tombstone(config_dir: Path, session_id: str, now: float) -> bool:
    """Record ``session_id`` as a deleted temporary chat BEFORE it is removed.

    Ids and times only — a tombstone carries no title or content. Pruned to 7
    days and 1,000 rows on every write (and at every read). Returns whether the
    write landed; the caller keeps the session when it did not, so a client
    is never left with a "not found" for a chat it watched being deleted.
    """
    from local_operator.session.temporary import (
        TOMBSTONE_CAP,
        TOMBSTONES_NAME,
        read_tombstones,
    )

    entries = [entry for entry in read_tombstones(config_dir, now=now) if entry["id"] != session_id]
    entries.insert(0, {"id": session_id, "deleted_at": now})
    return _write_record(
        Path(config_dir) / SESSIONS_DIRNAME / TOMBSTONES_NAME, entries[:TOMBSTONE_CAP]
    )


def _withdraw_temporary_tombstone(config_dir: Path, session_id: str, now: float) -> bool:
    """Remove ``session_id``'s tombstone: the chat was kept after it was written."""
    from local_operator.session.temporary import (
        TOMBSTONE_CAP,
        TOMBSTONES_NAME,
        read_tombstones,
    )

    entries = read_tombstones(config_dir, now=now)
    kept = [entry for entry in entries if entry["id"] != session_id]
    if len(kept) == len(entries):
        return True
    return _write_record(
        Path(config_dir) / SESSIONS_DIRNAME / TOMBSTONES_NAME, kept[:TOMBSTONE_CAP]
    )


def _write_temporary_state(config_dir: Path, now: float, sessions: dict[str, Any]) -> bool:
    """The pass's state file: the ONLY writer, under the pass lock."""
    from local_operator.session.temporary import STATE_NAME

    return _write_record(
        Path(config_dir) / SESSIONS_DIRNAME / STATE_NAME,
        {"v": 1, "evaluated_at": now, "sessions": sessions},
    )


def _temporary_cascade(
    config_dir: Path, children: set[str], *, actor: str, now: float, dry_run: bool
) -> list[str]:
    """Remove the SETTLED subagent runs a deleted temporary chat launched.

    Only origins in :func:`deletable_origins` (subagent, agent-shell) — never a
    workstream or a fork, which are conversations in their own right — and only
    a child that passes its own :func:`_guard` and has no in-flight child of its
    own. Bounded in depth and count; a refused child is left for the delegated
    class, which reaps it once its parent is gone.
    """
    from local_operator.resume import session_origin
    from local_operator.session import delegated_retention as dr

    sessions_dir = Path(config_dir) / SESSIONS_DIRNAME
    removed: list[str] = []
    frontier = sorted(children)
    seen: set[str] = set()
    for _depth in range(TEMPORARY_CASCADE_DEPTH):
        next_frontier: list[str] = []
        for child_id in frontier:
            if child_id in seen or len(seen) >= TEMPORARY_CASCADE_MAX:
                continue
            seen.add(child_id)
            child = sessions_dir / child_id
            if child_id != Path(child_id).name or not child.is_dir():
                continue
            if session_origin(child) not in deletable_origins():
                continue
            grandchildren: set[str] = set()
            roster = child / dr.ROSTER_NAME
            if roster.exists():
                try:
                    actionable, settled = dr._roster_ledger(roster)
                except Exception:  # noqa: BLE001 — unknowable roster keeps the subtree
                    continue
                if actionable:
                    continue
                grandchildren = settled
            if _guard(child, config_dir, now) is not None:
                continue
            if remove_session_dir(
                child,
                config_dir=config_dir,
                policy=TEMPORARY_CHILD_POLICY,
                reason="subagent run of an expired temporary chat",
                actor=actor,
                title="",
                dry_run=dry_run,
            ):
                removed.append(child_id)
                if not dry_run:
                    _forget_wake_entry(config_dir, child_id)
                    _forget_monitor_entry(config_dir, child_id)
                next_frontier.extend(sorted(grandchildren))
        frontier = next_frontier
        if not frontier:
            break
    return removed


def run_temporary_pass(
    config_dir: Path,
    policy: CleanupPolicy,
    *,
    actor: str,
    now: float | None = None,
    should_stop: Callable[[], bool] | None = None,
    dry_run: bool = False,
) -> TemporaryPassResult:
    """Expire temporary chats idle past their window. Each step fails closed.

    Per marked session: the exact-schema mark, a user session, no hold (the
    hard guards of :func:`_guard`, then desktop presence, in-flight children,
    an unseen result, unsaved scratchpad work, a pin or project link), and an
    idle window that has elapsed from ``max(activity, marked_at, held_at)``.
    ``held_at`` is stamped every pass a hold is seen, so the window restarts
    when the hold ends ("leaving the screen counts as activity").

    An idle keep-alive runtime that alone holds the claim is asked to leave —
    exactly :func:`delete_session`'s sequence, and only once the window has
    otherwise elapsed, so a warm runtime inside the window is never preempted.
    The mark is re-read immediately before removal, so a "Keep" that landed
    during the preempt wait wins. The tombstone is written before the removal;
    if it cannot be, the chat is kept and the next pass retries.
    """
    from local_operator.resume import is_user_session
    from local_operator.session import temporary as temp
    from local_operator.session.retention import session_activity

    result = TemporaryPassResult()
    if not policy.temporary_enabled:
        result.skipped = "disabled"
        return result
    clock = time.time() if now is None else now
    config_dir = Path(config_dir)
    sessions_dir = config_dir / SESSIONS_DIRNAME
    window_s = temp.clamp_idle_minutes(policy.temporary_idle_minutes) * 60.0
    previous = temp.read_state(config_dir).get("sessions") or {}
    marked = _marked_temporary_dirs(sessions_dir)
    if not marked and not previous:
        # Nothing marked and nothing to prune: an unmarked store is never written to.
        result.skipped = TEMPORARY_NOTHING_MARKED
        return result

    attention: dict[str, dict[str, Any]] | None = None
    attention_failed = False
    if marked:
        try:
            from local_operator.session.attention import (
                AttentionStore,
                conversation_identity,
            )

            attention = AttentionStore(config_dir / "attention.db").state_many(
                [conversation_identity(directory) for directory in marked]
            )
        except Exception:  # noqa: BLE001 — unseen state unknown: hold every candidate
            logger.warning("temporary pass: attention state unreadable", exc_info=True)
            attention_failed = True
    try:
        pinned: frozenset[str] | None = pinned_session_ids(config_dir)
    except GuardUnavailable:
        pinned = None
    # Hoist ONE shared project-registry lookup outside the per-session loop:
    # instantiating a fresh ``ProjectRegistry(config_dir)`` per marked session
    # rescanned the entire projects directory N times per pass (measured at
    # 3.83M allocated objects and N duplicate-name warnings on large stores).
    # ``force_scan=True`` still validates per-file stat signatures once per
    # pass so a freshly linked project is observed immediately even on coarse
    # filesystem mtimes, while reusing the shared ``lite=True`` row cache.
    project_registry: Any | None = None
    project_registry_failed = False
    if marked:
        projects_dir = config_dir / "projects"
        has_projects_dir = True
        try:
            os.stat(projects_dir)
        except FileNotFoundError:
            has_projects_dir = False
        except OSError:
            has_projects_dir = True
        if has_projects_dir:
            try:
                from local_operator.notifications.items import shared_project_registry

                project_registry = shared_project_registry(config_dir).registry_for_read(
                    force_scan=True
                )
            except Exception:  # noqa: BLE001 — project links unknown: hold every candidate
                logger.warning("temporary pass: project registry unreadable", exc_info=True)
                project_registry_failed = True
        else:
            project_registry = _NO_PROJECTS

    state: dict[str, Any] = {}
    unvisited = {directory.name for directory in marked}
    for directory in marked:
        if should_stop is not None and should_stop():
            break
        session_id = directory.name
        unvisited.discard(session_id)
        recorded = previous.get(session_id)
        prior: dict[str, Any] = recorded if isinstance(recorded, dict) else {}
        held_at = temp._finite(prior.get("held_at"))
        mark = temp.read_mark(directory, now=clock)
        if mark is None or not is_user_session(directory):
            continue
        result.evaluated += 1

        def hold(code: str) -> None:
            state[session_id] = {"held_at": clock, "hold": code}
            result.held[session_id] = code

        resident: object | None = None
        reason = _guard(directory, config_dir, clock)
        if reason is not None and reason in _KEEP_ALIVE_PREEMPTABLE_GUARDS:
            resident = _keep_alive_resident(directory, config_dir)
            if resident is None:
                hold(_temporary_live_hold(directory, config_dir))
                continue
            # The rehearsal: with the idle resident gone, what else refuses?
            reason = _guard(directory, config_dir, clock, live_owner_gone=True)
        if reason is not None:
            hold(_temporary_hold_for_reason(reason, directory))
            continue
        activity = session_activity(directory)
        extra = _temporary_extra_hold(
            directory,
            config_dir,
            clock,
            activity=activity,
            attention=attention,
            attention_failed=attention_failed,
            pinned=pinned,
            project_registry=project_registry,
            project_registry_failed=project_registry_failed,
        )
        if extra is not None:
            hold(extra)
            continue
        idle_since = max(activity or 0.0, mark.marked_at, held_at or 0.0)
        if clock < idle_since + window_s:
            state[session_id] = {"held_at": held_at, "hold": None}
            continue
        if len(result.expired) >= TEMPORARY_PASS_CAP:
            state[session_id] = {"held_at": held_at, "hold": None}
            continue
        if resident is not None and not dry_run:
            from local_operator.session.runtime import registry

            if not _ask_keep_alive_to_leave(resident, directory, actor=actor):
                hold("running")
                continue
            reason = _guard(directory, config_dir, clock)
            if reason is not None:
                registry.remove_exit_request(directory)
                hold(_temporary_hold_for_reason(reason, directory))
                continue
        children: set[str] = set()
        roster = directory / "subagent-roster.v1.json"
        if roster.exists():
            try:
                from local_operator.session import delegated_retention as dr

                children = dr._roster_ledger(roster)[1]
            except Exception:  # noqa: BLE001 — no cascade; the delegated class reaps them
                children = set()
        if not dry_run and not _append_temporary_tombstone(config_dir, session_id, clock):
            logger.warning("temporary pass: tombstone not written for %s; keeping it", session_id)
            result.errors += 1
            state[session_id] = {"held_at": held_at, "hold": None}
            continue
        # A KEEP THAT LANDED WHILE WE WORKED WINS, and this is the LAST read
        # before the remover (review R1-m3): after the runtime wait, the roster
        # read and the tombstone write, so the only window left is the
        # remover's own hold check. The tombstone just written for a chat the
        # user kept is withdrawn, so a later deletion of the KEPT chat is never
        # reported as "this temporary chat was deleted".
        if temp.read_mark(directory, now=clock) is None:
            if not dry_run and not _withdraw_temporary_tombstone(config_dir, session_id, clock):
                # Harmless (the kept chat still opens), but leave a trace.
                logger.debug("temporary: tombstone for kept %s not withdrawn", session_id)
            continue
        removed = remove_session_dir(
            directory,
            config_dir=config_dir,
            policy=TEMPORARY_POLICY,
            reason="temporary chat idle past its window",
            actor=actor,
            # Deliberately empty: the cleanup log is durable, and a title is
            # conversation content the user asked not to keep.
            title="",
            dry_run=dry_run,
        )
        if not removed:
            result.errors += 1
            state[session_id] = {"held_at": held_at, "hold": None}
            continue
        result.expired.append(session_id)
        if not dry_run:
            _forget_wake_entry(config_dir, session_id)
            _forget_monitor_entry(config_dir, session_id)
            _forget_session_captures(config_dir, session_id)
        result.children.extend(
            _temporary_cascade(config_dir, children, actor=actor, now=clock, dry_run=dry_run)
        )
    # A pass cut short by ``should_stop`` keeps what it knew about the chats it
    # did not reach; entries for ids no longer marked or gone are pruned.
    for session_id in unvisited:
        if isinstance(previous.get(session_id), dict):
            state[session_id] = previous[session_id]
    if not dry_run:
        _write_temporary_state(config_dir, clock, state)
    return result


# -- hosting: one daemon thread per process ----------------------------------

_TEMPORARY_SWEEPER_LOCK = threading.Lock()
_TEMPORARY_SWEEPER: dict[str, Any] = {}


#: How long "nothing is marked" is believed while the change stamp stands still.
#: Every mark writer moves the stamp (``temporary.write_mark``), so this only
#: bounds a mark that arrived without one: a directory restored or copied in, or
#: a binary older than the stamp. An hour late is on the KEEP side.
TEMPORARY_RECHECK_S = 3600.0

#: ``sessions dir -> (change stamp, monotonic time)`` of the last walk that found
#: no mark and no leftover state in this process.
_TEMPORARY_EMPTY: dict[str, tuple[int | None, float]] = {}


def _temporary_tick(
    config_dir: Path, policy_provider: Callable[[], CleanupPolicy], *, actor: str
) -> TemporaryPassResult | None:
    """One sweeper tick: cheap when nothing is marked, locked when something is.

    "Cheap" has to hold per PROCESS. Every session hosts a sweeper, and an empty
    pass writes nothing (an unmarked store stays untouched), so no process could
    tell that another had just looked: 40 runtimes each statted all 2,100
    session directories every minute, for ever, on a store with no temporary
    chat in it. An empty walk is now remembered until the change stamp moves.
    """
    from local_operator.session import temporary as temp

    config_dir = Path(config_dir)
    policy = policy_provider()
    if not policy.temporary_enabled:
        return None
    sessions_dir = config_dir / SESSIONS_DIRNAME
    # Read BEFORE any walk: a mark written during it moves the stamp past this
    # value, so the next tick looks again.
    changed = temp.changes_stamp(config_dir)
    empty = _TEMPORARY_EMPTY.get(str(sessions_dir))
    if (
        empty is not None
        and empty[0] == changed
        and time.monotonic() - empty[1] < TEMPORARY_RECHECK_S
    ):
        return None

    def remember_empty() -> None:
        _TEMPORARY_EMPTY[str(sessions_dir)] = (changed, time.monotonic())

    # No marks and no state: return before touching the lock, so a store that
    # never used the feature is never written to by it.
    if not (sessions_dir / temp.STATE_NAME).exists() and not _marked_temporary_dirs(sessions_dir):
        remember_empty()
        return None
    evaluated_at = temp.read_state(config_dir).get("evaluated_at")
    if isinstance(evaluated_at, (int, float)) and time.time() - evaluated_at < TEMPORARY_FRESH_S:
        return None
    from local_operator.procstate import O_BINARY
    from local_operator.wakes.lock import _try_lock, _unlock

    fd = os.open(config_dir / TEMPORARY_LOCK_NAME, os.O_CREAT | os.O_RDWR | O_BINARY, 0o600)
    try:
        if not _try_lock(fd):
            return None
        try:
            result = run_temporary_pass(config_dir, policy, actor=actor)
            if result.skipped == TEMPORARY_NOTHING_MARKED:
                remember_empty()
            return result
        finally:
            try:
                _unlock(fd)
            except OSError:
                pass
    finally:
        os.close(fd)


def _machine_slept(wall_elapsed: float, mono_elapsed: float, cadence: float) -> bool:
    """Whether the wall clock ran ahead of the monotonic clock by > 2 cadences.

    The monotonic clock does not advance while the machine sleeps (Linux
    ``CLOCK_MONOTONIC``, macOS ``mach_absolute_time``), so the gap is the sleep.
    """
    return wall_elapsed > mono_elapsed + 2 * cadence


def start_temporary_sweeper(
    config_manager: Any, config_dir: Path, *, actor: str = "temporary-sweeper"
) -> bool:
    """Start this process's temporary-chat sweeper; idempotent. Returns whether it started.

    Every host runs one — session processes, the HTTP server and the phone
    daemon — so a chat still expires when no runtime is left. The cross-process
    lock and the state stamp keep that to one pass a minute per store.

    THE SUSPEND GUARD: when the wall clock moved more than the monotonic clock
    plus two cadences, the machine slept, and display presence (45 s TTL) has
    not had a chance to re-beat. That tick is skipped, so a chat on screen when
    the lid closed is not deleted on wake.
    """
    with _TEMPORARY_SWEEPER_LOCK:
        thread = _TEMPORARY_SWEEPER.get("thread")
        if thread is not None and thread.is_alive():
            return False
        from local_operator.session.delegated_retention import live_policy_provider
        from local_operator.session.temporary import TEMPORARY_SWEEP_S

        provider = live_policy_provider(config_manager, Path(config_dir))
        stop = threading.Event()

        def loop() -> None:
            serve_qos = sys.modules.get("local_operator.server.serve_qos")
            promote = getattr(serve_qos, "prioritize_worker_thread", None)
            if callable(promote):
                promote()
            last_wall, last_mono = time.time(), time.monotonic()
            while not stop.wait(TEMPORARY_SWEEP_S):
                wall, mono = time.time(), time.monotonic()
                slept = _machine_slept(wall - last_wall, mono - last_mono, TEMPORARY_SWEEP_S)
                last_wall, last_mono = wall, mono
                if slept:
                    logger.info("temporary sweeper: the machine slept; skipping one pass")
                    continue
                try:
                    _temporary_tick(Path(config_dir), provider, actor=actor)
                except Exception:  # noqa: BLE001 — a failed pass keeps everything
                    logger.warning("temporary sweeper: pass failed", exc_info=True)

        thread = threading.Thread(target=loop, name="lop-temporary-sweeper", daemon=True)
        _TEMPORARY_SWEEPER.update(thread=thread, stop=stop)
        thread.start()
        return True


def stop_temporary_sweeper(timeout: float = 2.0) -> None:
    """Stop this process's sweeper (shutdown and tests)."""
    with _TEMPORARY_SWEEPER_LOCK:
        stop = _TEMPORARY_SWEEPER.pop("stop", None)
        thread = _TEMPORARY_SWEEPER.pop("thread", None)
    if stop is not None:
        stop.set()
    if thread is not None and thread is not threading.current_thread():
        thread.join(timeout)
