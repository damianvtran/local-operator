"""A detached session process: ``python -m local_operator.session.runtime.process``.

The daemon spawns one of these per phone-started session instead of hosting
the session in-process, for one reason: **lifetime**. The daemon is
supervised state — launchd restarts it on crash and on ``lop mobile
restart`` — and a session living inside it would die with every restart,
taking an in-flight turn with it. A child with its own pid has terminal
session lifetime: the daemon going away costs the phone its view, never the
session its work.

The child builds a session with the CLI's composition root, wraps it in the
owned-session handle (approval/ask gates resolved from the phone), registers
it through the normal record + control socket path, and idles until a signal
arrives or the residency predicate (:func:`_should_exit`) holds for one
sustained drain. Environment variables are the spawn contract
(``LOP_MOBILE_CHILD_CWD``, ``_PROVIDER``, ``_MODEL``) — argv would be
ps-readable. The ONE thing that rides in argv is ``--operator-fd <n>``, the
NUMBER of the descriptor the operator capability arrives on: a descriptor
number is not a secret and is useless without the 32 bytes written through it
(issue #1310, see ``harness/approval.py``).

**Residency (design §6.1).** The runtime is a unit of WORK, not of state; it
runs its trajectory to completion and exits when idle, so a closed terminal
costs nothing and a wake fires in a fresh process later. It stays resident
while any of three things holds — see :func:`_should_exit` for each term and
the reasoning behind it.

**Self-refresh (design-runtime-autorefresh §3.2).** Independently of the
quiet exit, an idle runtime whose install on disk has moved under it
(``lop-update`` ran) ANNOUNCES ``retiring`` to its viewers and exits, so the
next engage runs the new build. An attached viewer does not hold this — it
re-engages a successor itself — which is what keeps a five-hour-stale
runtime from staying resident because someone was looking at it. See
:func:`_should_refresh` and :func:`_refresh_for`.

This was ``mobile/child.py``. Only the phone spawns one today, but nothing in
it is phone-specific: it is the generic "a session running with no interface
owner" process, which is what later work needs for wakes and background
automations. The ``LOP_MOBILE_CHILD_*`` environment names keep their spelling
for the same reason ``RUN_DIRNAME`` does — they are a cross-process contract,
and during an upgrade a daemon of one version spawns a child of another.
``local_operator.mobile.child`` still resolves and still runs this ``main``.

**Work-aware termination.** A termination signal is no longer an exemption
from the residency rule above. When SIGTERM or SIGINT arrives with work in
flight, the runtime COMMITS to leaving through the same seam a replaced build
uses (:func:`_commit_to_leaving`) — announced as it commits, so the operator is
told before anything is refused, and latched so no new work is admitted — then
leaves at the next boundary at which nothing would be lost, bounded by
``types.SIGNAL_DRAIN_S`` of SILENCE — a turn that keeps making progress is
never cut by it (see :func:`_drain_for_signal` for the
three properties and why each is load-bearing). A signal with nothing in
flight is byte-for-byte the old behaviour, and SIGKILL remains unrefusable.
The graceful paths were always idle-gated; the signal path was the gap, and it
is the one an unnamed outside sweep can actually reach.
"""

from __future__ import annotations

import asyncio
import faulthandler
import importlib
import inspect
import logging
import os
import random
import signal
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Awaitable, Callable, TypedDict, cast

from local_operator import buildwatch as _buildwatch
from local_operator import loaded_tree as _loaded_tree
from local_operator import macos_disclaim, procstate, siginfo
from local_operator.procstate import install_loop_signal_handlers
from local_operator.session.runtime import stall_watchdog
from local_operator.session.runtime.types import (
    BUILD_DRAIN_DWELL_S,
    BUILD_DRAIN_PROGRESS_S,
    DEFAULT_KEEP_ALIVE_SECONDS,
    GONE_INSTALL_DRAIN_S,
    HEARTBEAT_INTERVAL_S,
    LEAVING_FOR_BUILD,
    LEAVING_ON_SIGNAL,
    RUNTIME_RECORD_KIND,
    SIGNAL_DRAIN_CAUSE,
    SIGNAL_DRAIN_S,
    UPDATE_UNNAMED_PAIR,
)

if TYPE_CHECKING:
    from local_operator.session.runtime import journal
    from local_operator.update import BuildStamp

logger = logging.getLogger(__name__)

#: Fine polling makes the 3-second drain predictable while remaining cheap for
#: one event loop. Viewer TRAFFIC is not an input to this loop (a chatty
#: viewer does not reset the drain); viewer PRESENCE is, through term 3 of
#: the predicate.
REAP_CHECK_S = 0.25

#: Slower outer-loop cadence used in :func:`_reaper` while a runtime is healthy
#: and neither draining for retirement nor accumulating probe-defer failures.
#: Keeps the frozen :data:`REAP_CHECK_S` literal (and the 3.0 s shutdown grace
#: countdown resolution) intact while cutting idle wakeups from 4 Hz to 1 Hz.
_IDLE_REAP_CHECK_S = 1.0

#: Idle runtimes are disposable once their durable session state is
#: quiescent. This is a drain for newly arriving work, not a reconnect grace.
DEFAULT_GRACE_S = 3.0

#: HOW LONG A RUNTIME A PERSON IS INVOLVED WITH STAYS RESIDENT after the last
#: thing they did, in either of the two ways that can happen
#: (``runtime.keep_alive_seconds``).
#:
#: The 3 s drain above is deliberately NOT a reconnect grace, and that is the gap
#: this fills: closing a conversation and opening it a minute later paid a cold
#: spawn (measured 1.1-1.5 s of wall time and ~0.9-1.0 s of CPU on this fleet)
#: for session state that was already in a live process's memory. With this
#: window the re-open is a live attach (measured 16/22 ms p50/p95 on a 0.56 MB
#: session and 55/101 ms on a 48 MB one at load ~98). The policy it states: a
#: runtime that has been LOOKED AT is a runtime that will be looked at again.
#:
#: ITS SIBLING STATEMENT, and the second way in: a runtime that has been ASKED
#: FOR is one somebody is on their way to. That is what an engage is
#: (``net_session_engage`` over the mesh, a draft's first keystroke locally —
#: both ``launch.WarmErrand``), and the runtime knows it was asked for from the
#: spawn (``types.ENGAGED_ENV`` → ``SessionRecord.engaged_at``). WITHOUT THAT
#: TERM A WARM WAS WASTED: the warmed runtime had no viewer to hold it, so it
#: took the ordinary drain and left about 3 s after the engage answered, which
#: left the peer's ``--engage`` promising a runtime that had already gone and
#: made the next attach pay the cold start the warm existed to avoid.
#:
#: IT APPLIES TO A RUNTIME HOLDING A CLAIM, and to no other — neither of the two
#: statements above is true of an ``exec``, a wake delivery or a phone-only
#: session, which is exactly the population the 3 s drain was written for. That
#: is why the window is keyed on the record's claims (``_claim_stamp``) rather
#: than on "is this runtime idle": the two are the same question only for a
#: runtime a person is involved with.
#:
#: 0 DISABLES IT. That is the escape hatch for an operator who would rather pay a
#: cold start than hold memory, and it is not a special case in the arithmetic: a
#: window of 0 simply leaves the ordinary drain. It declines held engaged
#: runtimes too, which is the reading of the preference an operator who set it
#: meant: hold nothing warm.
#:
#: ``DEFAULT_KEEP_ALIVE_SECONDS`` (300) is imported from ``session.runtime.types``
#: above and re-exported from here unchanged: the mesh relay reads the same window
#: and may not import this module (it owns sessions).

#: HOW MANY IDLE CLIENTLESS RUNTIMES ONE INSTALL KEEPS WARM
#: (``runtime.keep_alive_max``).
#:
#: The window above is per process and unbounded in aggregate, so a user who
#: visits eight conversations would hold eight resident processes for five
#: minutes each. This is the machine-wide bound: a runtime inside its keep-alive
#: window that is NOT among the ``keep_alive_max`` most recently CLAIMED idle
#: records leaves at once, so the fleet settles at the cap rather than at
#: "however many the user happened to open". The cost it bounds is measured at
#: ~73-130 MB of RSS per idle runtime, in ``test_runtime_keep_alive``. Both ways
#: of claiming a slot are charged — a departed viewer and an engage — because the
#: bound has to see every process the window can hold, and an engage is the one
#: way a peer can make them in bulk.
#:
#: WHY AN LRU AND NOT A CLOCK OR A QUEUE. The runtime cannot know which
#: conversation the user will open next, but claim ORDER is the best proxy
#: available: the session just left (or just asked for) is the one most likely to
#: be returned to, and the one from twenty minutes ago is the least. Oldest-first
#: or FIFO would evict exactly the wrong one, which is why the record carries
#: WHICH MOMENT a runtime acquired its claim (``SessionRecord.detached_at``,
#: ``SessionRecord.engaged_at``) and not merely that it holds one.
#:
#: ONLY IDLE, CLIENTLESS RECORDS COUNT — "no attach client is connected", the
#: same term the reaper's own viewer predicate is built on — and that is the
#: cap's scope rather than an oversight: a runtime someone is looking at, or one
#: held by work in flight, is not kept alive by this policy and must not be
#: charged to it, or a busy fleet would evict the very windows this exists to
#: create. (A record's ``detached`` bit is *visibility*, not attachment, so it is
#: deliberately NOT the test: see ``_keep_alive_candidates``.)
#:
#: A RACE LEAVES N±1 BRIEFLY, deliberately: two runtimes can each scan before
#: either sees the other's decision, so one extra idle process can exist for one
#: scan interval. It is self-correcting on the next tick and costs at most the
#: memory of one idle runtime on a host that can hold it.
DEFAULT_KEEP_ALIVE_MAX = 4

#: How often a runtime inside its keep-alive window re-reads the registry to
#: check its own place in the LRU above. Chosen against the 0.25 s reaper tick,
#: not against the window: a bound that lands a few seconds late still bounds the
#: fleet, while a scan on every tick would put a directory read plus a JSON parse
#: per record on a loop that is otherwise sleeping.
KEEP_ALIVE_SCAN_S = 5.0

#: HOW LONG A BUSY PROBE THAT CANNOT BE EVALUATED MAY PIN A RUNTIME.
#:
#: Deliberately a linear COUNT and not a deadline: the reaper samples
#: ``_should_exit`` once per :data:`REAP_CHECK_S`, so counting the samples counts
#: the wall clock at the one cadence that exists, and a count cannot be warped
#: by a clock jump (the same reason ``_buildwatch`` counts checks). At 0.25 s
#: per sample this is ~60 s.
#:
#: THE STATE THIS BOUNDS is the one term that can pin a runtime BY
#: CONSTRUCTION: ``_work_in_flight`` answers "work is in flight, stay resident"
#: for every sample whose probe raises, and nothing else in the predicate can ever
#: contradict it — so a handle that has come apart keeps the process resident for
#: the life of the machine, invisible to every reader in the product, because they
#: all resolve a runtime through a record (or a boot record, or an environment)
#: that a broken handle stops maintaining. A probe that has answered nothing for a
#: minute is not evidence of work; it is a broken instrument, and a broken
#: instrument must not be able to keep a process alive for the life of the
#: machine.
#:
#: HOW MANY RUNTIMES ARE ACTUALLY IN THAT STATE IS NOT KNOWN, and the honest
#: figure matters more than the alarming one: the fleet on this machine on
#: 2026-09-17 was first counted as 34 of 57 runtimes with no record — but a second
#: census, asking each process for the config root it ACTUALLY uses, found every
#: one of them holding a fresh record in its OWN root (a sibling QA store), so that
#: population was a root-scoping artifact rather than a set of pinned corpses. What
#: this bound answers is the state that cannot be counted from outside at all: a
#: runtime whose own instrumentation has failed. The census, the refusals and the
#: sweep that can end such a process from outside are in ``reclaim``.
#:
#: WHY THE BOUND IS SO MUCH LONGER THAN THE DRAIN (3 s). The grace exists to
#: absorb work that ARRIVES; this bound exists to absorb a probe that is
#: TRANSIENTLY unevaluable, and it is chosen an order of magnitude beyond any
#: transient this module has a record of. Both errors are recoverable in the safe
#: direction: leaving early loses at most the turn the transcript resumes on the
#: next engage, while pinning forever costs a resident process that no surface in
#: the product can even see.
PROBE_DEFER_BOUND = 240

# The build-watch timings, the env readers that shorten them for the e2e stage,
# and the changed-and-settled comparison `_build_changed` live in ONE module that
# the ``serve`` daemon (`server/retire.py`) imports too — a second copy of a
# settle rule would be free to disagree with this one about the same torn
# install (see that module's docstring).
#
# Bound here under the private names this module has always published
# (`_build_changed`, `_build_settle_seconds`, …) because `session.runtime.server`
# and this module's own tests reach for them HERE; a definition moving does not
# move its name. Assignments rather than `import ... as`, because they are
# re-exports of a module whose own names are public: the alias is this module's
# historical spelling, not a second definition.
BUILD_CHECK_S = _buildwatch.BUILD_CHECK_S
BUILD_SETTLE_S = _buildwatch.BUILD_SETTLE_S
BUILD_STAGGER_S = _buildwatch.BUILD_STAGGER_S
# The warm-window term of the residency predicate moved there too, and for a
# sharper reason than tidiness: this module is RUN as ``__main__``, so an import
# of it is answered from DISK rather than from ``sys.modules`` — which is the
# one moment the file may already be gone. ``may_refresh`` reached the helper
# that way and raised ``ImportError`` exactly when the drain needed it, so the
# exit was unreachable (QA round 1, Q-1). See that module's docstring.
WARM_WINDOW_S = _buildwatch.WARM_WINDOW_S
_wake_within_window = _buildwatch.wake_within_window
_monitor_within_window = _buildwatch.monitor_within_window
_build_changed = _buildwatch.build_changed
_build_pair = _buildwatch.build_pair
_build_prefix = _buildwatch.build_prefix
_build_check_seconds = _buildwatch.build_check_seconds
_build_settle_seconds = _buildwatch.build_settle_seconds
_build_stagger_seconds = _buildwatch.build_stagger_seconds
#: Added with the exit-time build pair (2026-09-17): the same reading the drain
#: uses to detect a move, asked again at the EXIT so the reason names the build
#: the process is actually leaving for. Aliased here rather than reached through
#: ``_buildwatch`` for the reason the block above exists — this module is RUN as
#: ``__main__``, so its own names are the stable seam for tests and for any
#: reader, and the call site should not depend on the attribute being reachable.
_handover_build = _buildwatch.handover_build
#: The update window's bounds are read through ``_buildwatch`` at the CALL SITE
#: rather than re-exported as names here, unlike the timings above: the tests and
#: the e2e stage shorten them with ``monkeypatch.setattr(buildwatch, ...)``, and a
#: module-level alias captured at import would keep applying the shipped bound
#: while the test believed it had moved it. The two constants are re-exported
#: because they are VALUES (nothing patches a value through this module).
UPDATE_LOCK_S = _buildwatch.UPDATE_LOCK_S
UPDATE_LOCK_HEARTBEAT_S = _buildwatch.UPDATE_LOCK_HEARTBEAT_S

#: A runtime must not refuse the same newer build FOREVER. ``_should_refresh``
#: only acts on an instant where nothing would be lost, so a session busy for
#: hours never reaches one — and while it is busy ``lop-update`` replaces the
#: install tree WHOLESALE (``uv tool install --force`` writes all 929 files
#: with the new install time; nothing older survives). Measured on this host:
#: eight runtimes still executing 0.54.33 and two on 0.54.35 while the install
#: had moved to 0.54.39 across six generations, with no retire line for the
#: last replacement because those runtimes were never idle.
#:
#: So a declined newer stamp is COUNTED, and the runtime that keeps declining
#: it becomes hard-stale: it stops admitting new work and leaves at the first
#: instant its own work is done (:class:`_BuildWatch` / :func:`_drain_for`).
#: Nothing in flight is aborted, and the bound is keyed on the BUILD, never on
#: how long a turn has run: a turn or a wake that lands mid-count is
#: unaffected.
#:
#: Both bounds are deliberate and both are needed. The count bounds the common
#: shape (one install lands under a runtime that stays busy); measured against
#: the observation cadence rather than in the abstract, three checks is ~15 s
#: of ``BUILD_CHECK_S``, so a runtime that is STILL busy three checks after an
#: install has landed commits to leaving then — eager on purpose, because the
#: alternative is paying for turns executed against a build whose files are
#: gone. The clock is the belt for the shape the count cannot see: a stamp that
#: keeps MOVING under the counter (six generations in four hours), where every
#: change would otherwise reset the count back to one.
#:
#: The bound is the one piece of the build watch the ``serve`` daemon does NOT
#: share, and the asymmetry is argued rather than incidental. The daemon
#: (``server/retire.py``) refuses new work and leaves when its own in-flight
#: terms clear, unbounded — each of its terms names live work, and it has no
#: viewer to re-engage a successor. A session runtime can be busy for hours
#: with nothing but a turn, and the process that would run its next engage is
#: waiting on THIS one leaving; that is what needs a bound.
BUILD_MAX_STALE_GENERATIONS = 3
BUILD_MAX_STALENESS_S = 30 * 60.0


def _grace_seconds() -> float:
    raw = os.environ.get("LOP_SESSION_GRACE_S", "")
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_GRACE_S
    return value if value > 0 else DEFAULT_GRACE_S


def _keep_alive_seconds() -> float:
    """``runtime.keep_alive_seconds``: the post-viewer residency window.

    A value at or below 0 — or one this process cannot read at all — means NO
    keep-alive, which leaves the ordinary drain in charge. Zero is therefore a
    real answer rather than a bad one (see :data:`DEFAULT_KEEP_ALIVE_SECONDS`),
    and an unreadable setting resolves the same way as an explicit 0 because the
    alternative is holding a process on the strength of a config file nobody can
    parse.

    Read through ``get_nested_value`` on the registry's OWN tuple: that is the
    accessor ``settings_io``'s declared path pairs with, and a consumer reading
    the flat dotted key instead is the #576 failure (a key nothing ever writes,
    looking like success from every angle).
    """
    try:
        from local_operator.config import ConfigManager
        from local_operator.paths import config_dir

        raw = ConfigManager(config_dir()).get_nested_value(
            ("runtime", "keep_alive_seconds"), DEFAULT_KEEP_ALIVE_SECONDS
        )
        seconds = float(raw)
    except Exception:  # noqa: BLE001 — an unreadable setting must not pin a runtime
        logger.debug("could not read runtime.keep_alive_seconds", exc_info=True)
        return float(DEFAULT_KEEP_ALIVE_SECONDS)
    return seconds if seconds > 0 else 0.0


def _keep_alive_max() -> int:
    """``runtime.keep_alive_max``: the machine-wide LRU cap, floored at 1.

    A cap below 1 would evict every runtime the instant it detached — the
    keep-alive window would exist and never be usable — so 0 (and any
    unusable value) is read as the floor instead. An operator who wants today's
    residency sets ``keep_alive_seconds`` to 0, which is the honest spelling of
    "do not keep anything warm": it says so once, rather than making a count of
    zero silently mean the same thing.
    """
    try:
        from local_operator.config import ConfigManager
        from local_operator.paths import config_dir

        raw = ConfigManager(config_dir()).get_nested_value(
            ("runtime", "keep_alive_max"), DEFAULT_KEEP_ALIVE_MAX
        )
        cap = int(raw)
    except Exception:  # noqa: BLE001 — an unreadable setting must not pin a runtime
        logger.debug("could not read runtime.keep_alive_max", exc_info=True)
        return DEFAULT_KEEP_ALIVE_MAX
    return cap if cap > 0 else 1


def _idle_for_refresh(handle: object) -> bool:
    """Is this runtime free to act on a newer build RIGHT NOW?

    The idle GATE alone, split out of :func:`_should_refresh` because the
    staleness bound has to tell "nothing newer is on disk" apart from
    "something newer is, and this runtime declined it" — and a busy runtime and
    a broken probe answer the same way to the gate while meaning very
    different things. ``ServingSessionHandle.may_refresh`` is the one predicate
    for it, shared with the viewer-driven ``refresh_if_idle`` op so both sides
    agree on what idle means. A handle without the probe (an older host, a
    reduced test handle) is never idle for this purpose: unknown state is not
    an invitation to leave. Probe failures read the same way — which is also
    why the drain path re-checks through :func:`_idle_for_refresh` rather than
    trusting an earlier sample.
    """
    may_refresh = getattr(handle, "may_refresh", None)
    if not callable(may_refresh):
        return False
    try:
        return not may_refresh()
    except Exception:  # noqa: BLE001 — uncertainty keeps the runtime
        logger.debug("refresh predicate failed; keeping runtime", exc_info=True)
        return False


def _should_refresh(handle: object, boot: "BuildStamp | None") -> "BuildStamp | None":
    """Retire so the next engage spawns from the build now on disk?

    Returns the NEW stamp when yes, ``None`` when no. Not a fourth term of
    :func:`_should_exit`: that predicate answers "may I exit *quietly*", and a
    refresh must ANNOUNCE (the ``retiring`` frame) so a viewer re-engages
    rather than reading the exit as owner death. Only when the runtime is
    doing NOTHING it would lose — ``ServingSessionHandle.may_refresh`` is the
    one predicate for that, shared with the viewer-driven ``refresh_if_idle``
    op so both sides agree what idle means. An attached viewer does NOT hold
    (the operator's rule; the viewer re-engages on its own), and neither does
    pristineness — a pristine stale runtime is the cheapest refresh there is.
    A handle without the probe (an older host, a reduced test handle) never
    refreshes: unknown state is not an invitation to exit.

    This is the SOFT rung, and it keeps its refusal: a busy runtime is left
    exactly as it is, because a refresh can wait. What no longer waits forever
    is the whole question — see :data:`BUILD_MAX_STALE_GENERATIONS` and
    :class:`_BuildWatch` for the bound on how long the refusal may repeat.
    """
    if not _idle_for_refresh(handle):
        return None
    return _build_changed(boot)


async def _recheck_refresh(
    handle: object, boot: "BuildStamp | None", read: _buildwatch.OffLoopBuildRead
) -> "BuildStamp | None":
    """:func:`_should_refresh` for a COROUTINE: the same answer, read off the loop.

    WHY A TWIN rather than calling the sync predicate. ``_build_changed`` ends in
    ``importlib.metadata`` reads, and a blocked one is what wedged a loop for
    145 s on 2026-11-17 (``buildwatch.OffLoopBuildRead``). The reaper's first
    read of a tick already went off the loop; the re-checks inside
    :func:`_refresh_for` read the same disk again AFTER the stagger, so leaving
    them on the loop kept the stall one await later (review round 1, M1).

    An unanswered read is ``None`` — KEEP. It is no evidence the build moved,
    and a refresh is the rung that can always wait for the next check. The idle
    gate stays first and stays synchronous: it reads memory, not disk.
    """
    if not _idle_for_refresh(handle):
        return None
    newer = await read(_build_changed, boot)
    _buildwatch.note_session_build(boot, newer, settled=True)
    if newer is _buildwatch.READ_UNKNOWN:
        return None
    return newer


@dataclass(frozen=True, slots=True)
class _BuildPoll:
    """One build check's verdict, so the reaper acts on ONE read of the disk.

    ``newer`` is the settled build on disk when it differs from what this
    process loaded, else ``None``. ``idle`` is whether the runtime is free to
    act on it right now. ``hard_stale`` is the bound having tripped — a newer
    build this runtime has repeatedly declined. ``files_gone`` is the tree the
    process loaded having disappeared from disk, sustained past the install
    settle (which is a different fact from "a newer build is available", and a
    stronger one: a runtime whose tree is gone cannot import anything at all).
    """

    newer: "BuildStamp | None" = None
    idle: bool = False
    declines: int = 0
    hard_stale: bool = False
    files_gone: bool = False

    def refreshable(self) -> bool:
        """Does the ordinary idle refresh own this poll?"""
        return self.idle and self.newer is not None

    def draining(self) -> bool:
        """Must the runtime commit to leaving even though it is not idle?"""
        return self.hard_stale or self.files_gone


class _BuildWatch:
    """How long this runtime has been serving a build that is no longer the
    one on disk, and whether the tree it loaded still exists.

    Two independent answers, because they cover different shapes:

    * **The bound.** ``poll`` counts each observation of a newer settled stamp
      that the idle gate declined (see :data:`BUILD_MAX_STALE_GENERATIONS`),
      and trips :attr:`_BuildPoll.hard_stale` once that count or the age of the
      decline crosses the limit. The soft rung above still decides first: an
      idle runtime retires on its very first observation, which is why the
      count only ever grows for a runtime with work in flight.
    * **The files-gone probe.** Three stats of the paths this process actually
      loaded. A tree that is GONE answers no build stamp at all, so no amount
      of stamp comparison can see it: ``installed_build`` degrades to an empty
      version and ``build_marker_age_s`` to ``None``, and ``_build_changed``
      then answers "nothing to do" forever while the process serves a tree that
      is no longer there. Never mtime — see :meth:`_files_gone`.

    Both read the disk through :mod:`local_operator.buildwatch`, the one
    definition of the build-watch timings and the changed-and-settled rule
    shared with the ``serve`` daemon (``server/retire.py``): a second copy of
    the settle window would be free to disagree with this one about the same
    torn install.

    State is per-reaper-run (one instance, one process) and deliberately thin:
    the counters exist to bound a refusal, not to record history.
    """

    def __init__(
        self,
        boot: "BuildStamp | None",
        *,
        paths: "tuple[Path, ...] | None" = None,
        armed: bool | None = None,
    ) -> None:
        self.boot = boot
        #: The probe's two inputs are injectable so a test can STATE the tree
        #: it means (a real install is not arrangeable in a unit test) rather
        #: than arrange one. ``None`` reads them from the running process, which
        #: is what every production caller does.
        self._paths = _loaded_tree_paths() if paths is None else tuple(paths)
        #: The arming verdict is NOT read here: ``_tree_is_replaceable`` pulls
        #: in the update module, and the reaper's start path is timed by the
        #: idle-exit tests (a one-off import there showed up as an extra ~80 ms
        #: on the first run). It is read on the first probe, which is either the
        #: first build check or never — a runtime that exits quietly never pays
        #: it at all.
        self._armed = armed
        self._arm_read = armed is not None
        self._declined: "BuildStamp | None" = None
        self._declines = 0
        self._stale_since: float | None = None
        self._missing_since: float | None = None

    def poll(self, handle: object, *, now: float | None = None) -> _BuildPoll:
        """One check of the disk against what this process loaded.

        NOTHING HERE EVER CLEARS THE BOUND, and that is deliberate (review
        round 1, MINOR 1). An observation that cannot establish the build's
        identity — the ~2 checks per install where ``build_changed`` answers
        ``None`` because ``.lop-source`` is younger than the settle — used to
        reset both counters. That made the belt the age of the last
        uninterrupted run of declines rather than the age of the first one, and
        because an install is exactly what produces those ``None``
        observations, the event the belt bounds was also the event that reset
        it: the "stamp that keeps moving" shape was left to the per-stamp count
        alone. Reproduced on the previous head — 40 checks, a fresh stamp
        every other check, one decline each, ``hard_stale`` False forever.

        There is nothing to reset TO. The count is per stamp (a different newer
        build restarts it in :meth:`_count_decline`), and the belt is monotone
        for the life of the process, which is what "must not refuse the same
        newer build forever" means. Neither is consulted unless a settled newer
        stamp is on disk AND this runtime is not free to act on it, so a
        runtime that is on the current build never trips either — and the one
        way out of a trip is the process leaving.
        """
        return self.judge(handle, _build_changed(self.boot), now=now)

    def judge(
        self, handle: object, newer: "BuildStamp | None", *, now: float | None = None
    ) -> _BuildPoll:
        """:meth:`poll` with the disk read already taken — the async reaper's
        entry. It reads ``newer`` OFF the loop (``buildwatch.OffLoopBuildRead``;
        a blocking metadata read stalled a loop for 145 s) and hands only the
        answer here, so the counters below stay loop-confined and are never
        touched from the read's thread.
        """
        at = time.monotonic() if now is None else now
        idle = _idle_for_refresh(handle)
        files_gone = self._files_gone(at)
        if newer is None or idle:
            # Nothing to be hard-stale about: no settled newer build, or one the
            # soft rung will act on at its next check. The probe still stands on
            # its own — a tree that is gone is exactly the case that answers no
            # stamp at all.
            return _BuildPoll(newer=newer, idle=idle, files_gone=files_gone)
        return _BuildPoll(
            newer=newer,
            idle=False,
            declines=self._count_decline(newer, at),
            hard_stale=self._hard_stale(at),
            files_gone=files_gone,
        )

    def _count_decline(self, newer: "BuildStamp", at: float) -> int:
        """Record one observation of a newer stamp this runtime did not act on.

        Per stamp: a DIFFERENT newer build is a different fact (a fresh
        ``lop-update``) and restarts the count, while ``_stale_since`` — the
        belt — keeps the age of the FIRST decline this process ever recorded
        and is never cleared (see :meth:`poll`).

        TWO SHAPES THIS MUST NOT BE READ AS COVERING, both measured by QA
        round 1 rather than argued:

        * a stamp stream with no settle gap at all. ``build_changed`` answers
          ``None`` while ``.lop-source`` is younger than ``BUILD_SETTLE_S``, so
          installs closer together than that leave ``newer is None`` on every
          check, and neither bound can arm (Q-2: 40 polls, ``declines=0``,
          ``_stale_since=None``, ``hard_stale=False``). It is left that way on
          purpose: the settle is what makes an unreadable stamp mean "do not
          act", and acting on a persistently torn tree is the torn-tree race
          the settle exists to prevent — a successor booted out of a
          half-written site-packages. The precondition is installs faster than
          ``BUILD_SETTLE_S`` apart indefinitely, which ``lop-update`` does not
          do; the PR body states the bound rather than overstating it.
        * a marker that is GONE or blank (Q-3). ``installed_build`` then
          answers a stamp whose ``source_ref`` is empty, which differs from the
          boot stamp, so the count moves and a busy runtime retires ~15 s later
          announcing an empty ref. Self-healing — the successor boots the same
          build — and intended: an install whose identity cannot be read is not
          a build this runtime gets to keep declining to notice.
        """
        if self._declined != newer:
            self._declined = newer
            self._declines = 0
        self._declines += 1
        if self._stale_since is None:
            self._stale_since = at
        return self._declines

    def _hard_stale(self, at: float) -> bool:
        if self._declines >= BUILD_MAX_STALE_GENERATIONS:
            return True
        return self._stale_since is not None and at - self._stale_since >= BUILD_MAX_STALENESS_S

    @property
    def _probe_armed(self) -> bool:
        """Is the files-gone probe armed for this runtime? Read once, lazily."""
        if not self._arm_read:
            # The boot answer first: ``_tree_is_replaceable`` reads the install's
            # own metadata, which leaves WITH the install, so asking it late about
            # a tree that has already gone answers "unknown" and disarms the probe
            # for the life of the process.
            self._armed = _install_watch is not None or _tree_is_replaceable()
            self._arm_read = True
        return bool(self._armed)

    def _files_gone(self, at: float) -> bool:
        """Has the module tree this process loaded disappeared from disk, and
        STAYED gone past the install settle?

        Armed only for a tree an updater can replace wholesale
        (:func:`_tree_is_replaceable`) — an editable worktree is the negative
        control and must never trip this, however its files are touched.

        Existence, never mtime. An editor's atomic save gives a source file a
        new mtime and a new inode while the build is exactly the same one, and
        a developer's checkout legitimately looks stale by either clock; a file
        that is no longer there is not a judgement call.

        SUSTAINED, not sampled, and the settle is the same constant the stamp
        path uses. An installer rewrites site-packages over several seconds, so
        a single missing-path observation is the expected shape of a NORMAL
        in-place upgrade rather than evidence of a dead tree — and a runtime
        that retired inside that window would have its viewer spawn a successor
        against a half-written install, which is the torn-tree race
        ``BUILD_SETTLE_S`` exists to prevent. Waiting it out costs one more
        check; a tree that is genuinely gone stays gone.
        """
        if not self._probe_armed or not self._paths:
            return False
        try:
            present = all(path.exists() for path in self._paths)
        except OSError:  # noqa: BLE001 — an unstattable path is not a missing tree
            return False
        if present:
            self._missing_since = None
            return False
        if self._missing_since is None:
            self._missing_since = at
            logger.warning(
                "session runtime: the module tree this process loaded (%d paths probed) is "
                "missing from disk; waiting out the install settle before retiring",
                len(self._paths),
            )
            return False
        return at - self._missing_since >= _build_settle_seconds()


def _loaded_tree_paths() -> "tuple[Path, ...]":
    """The module paths whose disappearance means "my files are gone".

    A SAMPLE, captured once at boot from the running tree: this module's own
    file, the package ``__init__`` when the package can name it, and the PARENT
    of the first of those that resolved — the package root in the ordinary
    case, and merely this module's own directory when
    ``local_operator.__file__`` is unavailable. That difference is harmless on
    purpose: any one of the sampled paths missing means the tree is gone, so
    the sample is a probe and never a claim about the tree's shape. Three stats
    on the existing ``BUILD_CHECK_S`` cadence spanning the top-level package
    and a subpackage. Deliberately not a walk of the ~930 installed files: this
    runs on the runtime's own loop, and a dirty-flag storm on a busy filesystem
    is a failure mode of its own.
    """
    import local_operator

    paths: list[Path] = []
    for candidate in (getattr(local_operator, "__file__", None), __file__):
        if not candidate:
            continue
        try:
            resolved = Path(candidate).resolve()
        except OSError:  # noqa: BLE001 — an unresolvable path cannot be probed
            continue
        paths.append(resolved)
    if paths:
        paths.append(paths[0].parent)
    return tuple(dict.fromkeys(paths))


def _tree_is_replaceable() -> bool:
    """Is the tree this process loaded one an updater REPLACES underneath it?

    THE ARMING RULE of the files-gone probe, and it is the negative control
    rather than a precaution. An editable checkout — every development
    worktree, including the one this suite runs in — has no install of its own:
    its "build" is the working tree, where files legitimately appear, vanish
    and change under a long-lived runtime (a branch switch, an editor's atomic
    rename, a ``git checkout``). Retiring on that would kill sessions for doing
    nothing wrong.

    Asked of the installer's own metadata (``update.install_kind``) rather than
    by looking for a marker file, because a PyPI wheel installed by ``lop
    update`` is replaced wholesale just the same while carrying no git ref. An
    ``unknown`` layout — a vendored tree, a distro package, the fake prefix the
    e2e stage points at — keeps today's behaviour: no probe. Any failure to
    read the kind disarms it, because the cost of a wrong retire is a cold
    start the user did not ask for.
    """
    try:
        from local_operator import update as update_mod

        kind = update_mod.install_kind(prefix=_build_prefix())
    except Exception:  # noqa: BLE001 — an unreadable install kind disarms the probe
        logger.debug("install kind unreadable; files-gone probe disarmed", exc_info=True)
        return False
    return kind not in (update_mod.InstallKind.EDITABLE, update_mod.InstallKind.UNKNOWN)


#: The watch on this process's own install (:func:`_watch_loaded_install`), or
#: ``None`` for a tree nothing replaces and for hosts that never ran ``amain``.
_install_watch: "_loaded_tree.TreeWatch | None" = None

#: What LEAVING imports on first use, loaded while the install is still there
#: (:func:`_load_departure_modules`). The handover off a removed install is the one
#: path that must not need that install: measured without this, the disposal died
#: half way on ``browser_bridge.handoff`` and skipped every step after it. The e2e
#: cell for a vanished install fails when a module is missing from this list, by
#: name, so it cannot go stale quietly.
_DEPARTURE_MODULES = (
    "local_operator.browser_bridge.handoff",
    "local_operator.session.bulk_resume",
    "local_operator.session.runtime.inbox",
    "local_operator.wakes.install",
    "local_operator.wakes.spooled",
)


def _watch_loaded_install() -> None:
    """Get ready to lose this process's install, WHILE it is still on disk.

    Everything the loss needs is read here and kept: whether the install is one an
    updater removes at all, and the sentences a person sees (their catalogue leaves
    with the install too). Called once from ``amain``, before anything is served.
    """
    global _install_watch
    if _install_watch is not None or not _tree_is_replaceable():
        return
    from local_operator import update  # noqa: F401 — held for _successor_install_ready
    from local_operator.i18n.keys import session_loaded_install as copy
    from local_operator.i18n.messages import render_resolved
    from local_operator.session.runtime import launch  # noqa: F401 — as above

    _install_watch = _loaded_tree.watch(
        _loaded_tree_paths(),
        can_move=_successor_install_ready,
        moving=render_resolved(copy.moving()),
        missing=render_resolved(copy.missing()),
    )


def _load_departure_modules() -> None:
    """Import :data:`_DEPARTURE_MODULES`; run off the loop, once, during boot."""
    for name in _DEPARTURE_MODULES:
        try:
            importlib.import_module(name)
        except Exception:  # noqa: BLE001 — a departure step that cannot load is skipped there
            logger.warning("could not load %s ahead of a departure", name, exc_info=True)


def _successor_install_ready() -> bool:
    """Is there an install that the next runtime for this session can start from?

    Asked of the SAME function the engage path spawns with, and then of the disk:
    that function falls back to this process's own interpreter, which is exactly
    the one that may be gone. Needs both modules already loaded, because it runs
    inside a failing import (:func:`_watch_loaded_install`).
    """
    from local_operator import update
    from local_operator.session.runtime.launch import _spawn_interpreter

    try:
        interpreter = Path(_spawn_interpreter())
        site = update._site_packages(interpreter.parent.parent)
        return (
            os.access(interpreter, os.X_OK)
            and site is not None
            and (site / "local_operator" / "__init__.py").is_file()
        )
    except OSError:
        return False


def _drain_reasons(poll: _BuildPoll) -> tuple[str, ...]:
    """WHY NOW, as the phrases the retirement's why-now carries.

    Split out of :func:`_drain_detail` because the reason it names is a fact
    about the LATCH — this runtime was declining a settled newer build, or its
    tree was gone — and it stays true of the exit however long the work in
    between took. The build PAIR is the half that can go stale, so the two are
    composed separately (see :func:`_drain_detail_at_exit`).

    EACH PHRASE NAMES ITS SUBJECT. ``declined 3x`` was read against the build
    it followed ("a newer build ... declined", i.e. refused) when the runtime
    was the party declining to hand over — and it was read by the operator, so
    the ambiguity cost something (design round 1, D2).
    """
    reasons: list[str] = []
    if poll.files_gone:
        reasons.append("the loaded module tree is gone")
    if poll.declines:
        reasons.append(f"the runtime declined to hand over {poll.declines}x")
    if not reasons:
        reasons.append("hard-stale")
    return tuple(reasons)


def _drain_detail(
    reasons: "tuple[str, ...]", boot: "BuildStamp | None", newer: "BuildStamp | None"
) -> str:
    """The why-now riding with the retirement, for the runtime LOG.

    Names WHICH build the runtime left for and WHY NOW, because "the runtime
    retired" alone is not actionable to whoever reads the log later, and the
    why-now is the part an investigation cannot reconstruct after the fact: a
    build pair says what changed, the trigger says whether this runtime was
    still working or had lost its tree.

    IT IS NOT A TURN'S REASON, and that is the round-1 correction: a retirement
    that latched through :meth:`ServingSessionHandle.begin_retire` proved nothing
    was in flight, so there is no cut for it to label — the string is logged at
    the exit (``serving.ServingSessionHandle.begin_retire``) and nowhere else.
    See ``process._drain_detail_at_exit`` for the pair's own re-read.

    ``newer`` is the build on disk at the moment the pair is being read, so a
    caller that has one in hand from a poll and a caller re-reading the disk at
    its exit both come through here — one spelling of the pair, and therefore
    one sentence shape, whichever moment it describes.
    """
    pair = _build_pair(boot, newer) if newer is not None else ""
    return f"{', '.join(reasons)}{pair}"


async def _drain_detail_at_exit(drain: "_Drain", read: _buildwatch.OffLoopBuildRead) -> str:
    """The why-now the EXIT logs, with its build pair RE-READ.

    WHY NOT ``drain.detail``. That string was composed at the latch, and the
    gap between the latch and the exit is exactly the wait this runtime's work
    buys — hours, on a busy session. Two ``lop-update`` runs fit in that gap,
    and replaying the latch's pair then asserts a transition the process has
    already left: measured on the reporting host, five latches at 01:58 named
    ``(0.56.2 → 0.56.6)`` and the record that replayed one of them at 09:56
    named that same pair while 0.56.9 was the install on disk (2026-09-17). A
    log line naming a build that has not been on disk for hours is its own
    false report, and the operator's request was to stop backend updates from
    producing false traces.

    The honest pair at the exit is boot → whatever the install names NOW, which
    is what :func:`local_operator.buildwatch.handover_build` answers. ``None``
    from it asserts no transition at all — the install is back to the boot
    stamp, the stamp cannot be resolved into a build, or there is no install to
    compare against (:func:`handover_build`'s own three shapes, one of which is
    a build strictly OLDER than the boot stamp) — and that is the same rule the
    drain already follows before it acts on a move. ANSWERING THE ROLLBACK EDGE
    (QA round 1, Q3): with the pair dropped, the exit keeps only the reasons,
    which is a statement about what this runtime declined and not a promise
    that a newer build is on disk; the exit's own log line carries it, and the
    durable row this used to feed no longer exists (a retirement that proved
    nothing was in flight brands no turn — see
    ``ServingSessionHandle._note_retirement_cut_off``).

    The REASONS are deliberately still the latch's: this runtime was declining
    three settled builds, or its tree was gone, and neither fact expires. See
    :func:`_drain_reasons`.
    """
    # OFF THE LOOP (review round 1, M1): ``handover_build`` is the same
    # ``importlib.metadata`` read that stalled a loop for 145 s, and this runs at
    # the drain's exit, on the loop. A boot-less drain (the signal trigger) reads
    # nothing — ``handover_build(None)`` is ``None`` without touching the disk —
    # so it skips the thread hop. An unanswered read DROPS the pair, the same
    # direction as ``None`` above: the exit still happens on the latch's reasons,
    # it just asserts no transition it could not read. Never raises: the reader
    # turns every failure into ``READ_UNKNOWN`` (caller cancellation aside).
    if drain.boot is None:
        return _drain_detail(drain.reasons, None, None)
    standing = await read(_handover_build, drain.boot)
    _buildwatch.note_session_build(drain.boot, standing, settled=False)
    if standing is _buildwatch.READ_UNKNOWN:
        standing = None
    return _drain_detail(drain.reasons, drain.boot, standing)


def _viewer_attached(runtime: object) -> bool:
    """Term 3 of the predicate: is an INTERACTIVE viewer connected?

    Only ``ClientKind == "attach"`` counts — a TUI following this session, or
    the phone's interactive attach while the user has the session open.
    ``"daemon"`` clients (the mobile daemon's adoption dial, ``lop send``,
    ``lop stop``, the future supervisor) deliberately do not: the daemon
    adopts EVERY session on the machine, so if its connection held runtimes
    warm nothing would ever exit. ``RuntimeServer.attach_clients()`` already
    computes exactly this count for the attach cap; it is probed rather than
    required so the reduced handles in tests keep working.
    """
    count = getattr(runtime, "attach_clients", None)
    if not callable(count):
        return False
    try:
        live = count()
    except Exception:  # noqa: BLE001 — uncertainty here must not pin the runtime
        logger.debug("attach_clients failed; treating as no viewer", exc_info=True)
        return False
    return isinstance(live, int) and live > 0


def _detached_at(runtime: object) -> float | None:
    """When this runtime's LAST viewer left, or ``None`` if none ever has.

    Term 3 above asks whether a viewer is attached NOW; this asks whether one
    ever was, which is half of the question the keep-alive window is keyed on.
    The stamp is written by ``RuntimeServer._republish_detached`` at the 1->0
    transition and cleared at 0->1, so it is NOT "when this runtime last became
    idle": a runtime nobody has watched carries ``None`` for its whole life.

    THE OTHER HALF IS THE ENGAGE CLAIM (``SessionRecord.engaged_at``, set once at
    boot from the spawn), and the two are
    read together by :func:`_claim_stamp` — the window is drawn for a runtime
    holding either one, and the ordinary 3 s drain is written for the population
    holding neither.

    Read off the server's own record object, which is where the stamp is
    written; a reduced runtime (an older host, a test double) has no record and
    reads as "no viewer ever", which is the conservative direction — it keeps
    the existing residency behaviour rather than inventing a five-minute window
    for a process nobody looked at. A non-numeric value is read the same way,
    for the reason the record's own readers refuse foreign types: arithmetic on
    a field a foreign writer filled is where cosmetic damage stops being
    cosmetic.
    """
    stamp = getattr(getattr(runtime, "_record", None), "detached_at", None)
    if isinstance(stamp, bool) or not isinstance(stamp, (int, float)):
        return None
    return float(stamp)


def _claim_stamp(record: object) -> float | None:
    """The newest warm-window claim a RECORD carries, or ``None``.

    ONE DEFINITION OF THE CLAIM, and it is a function of the record rather than
    of the running runtime because the reaper both asks about ITSELF
    (:func:`_warm_claim_at`, off the server's live record) and about every OTHER
    record on the install (``registry.scan``, in ``_keep_alive_candidates``). Two
    readings of "does this runtime hold a claim" would drift exactly where the
    LRU's arithmetic is load-bearing, so both come from here.

    THE NEWER OF THE TWO WINS, and the two claims are the same fact stated at
    different moments: a person is involved with this runtime, and the window runs
    from when they were last known to be. A viewer who left at T is a fresher
    statement than an engage at T-n, and a runtime with both is held from the
    later one rather than from whichever field happens to be read first.
    """
    stamps: list[float] = []
    for name in ("detached_at", "engaged_at"):
        stamp = getattr(record, name, None)
        if isinstance(stamp, bool) or not isinstance(stamp, (int, float)):
            continue
        stamps.append(float(stamp))
    return max(stamps) if stamps else None


def _warm_claim_at(runtime: object) -> float | None:
    """The claim THIS runtime holds on the warm window, or ``None`` (see
    :func:`_claim_stamp`; this is the same question asked of the live record).
    """
    return _claim_stamp(getattr(runtime, "_record", None))


def _keep_alive_candidates() -> list[tuple[float, int]]:
    """This install's idle, clientless runtimes as ``(claim_stamp, pid)`` pairs.

    THE POPULATION IS THE REAPER'S OWN, and the ``watching`` term is what makes
    it so (review round 1, F1). A record used to be charged on ``detached``
    alone, which is *visibility*: a multiplexing TUI that has switched to
    another session emits ``viewer_watch displaying=False``, so its runtime read
    as detached while still holding a viewer — a slot charged to a runtime the
    policy can never evict, and therefore a cap that a machine with more
    switched-away sessions than the cap can spend entirely. ``watching`` is "no
    attach client is connected", the fact term 3 of ``_should_exit`` is built
    on, so a chargeable record is now one the policy could also have let go.

    ``detached`` STAYS BESIDE IT rather than being replaced, and the pair is not
    redundant: visible always implies attached, so for a record this build wrote
    the two agree, but ``watching`` defaults to False on a record an OLDER
    runtime published — and such a record with a viewer on screen would be
    charged without the visibility term. Both, then: a slot is charged only to a
    record that is neither visible nor attached.

    THE STAMP IS THE CLAIM, not the detach alone (``_claim_stamp``): a runtime a
    viewer has LEFT and one somebody ENGAGED and has not yet attached to are both
    holding the same window, so both are charged for it. Charging only the
    detached half would let an engaged runtime hold a window the LRU cannot see —
    i.e. the memory bound this cap exists to be would stop bounding exactly the
    population a warm engage can create in bulk.

    THE SCOPE IS ONE CONFIG ROOT, not the host (QA round 1, Q-5): this scans
    ``registry.scan()`` with the default root, i.e. the store the runtime itself
    belongs to. Every isolated install — a test rig, a second config dir — gets
    its own cap, which is what makes the bound a bound on *this* install's
    memory. Two installs on one machine hold up to two caps between them.

    The one reader of the registry this policy needs, kept separate from the
    comparison so a test can hand :func:`_keep_alive_victim` a population
    without a run directory full of live pids.

    ``reap=False`` ON PURPOSE: this runs at 5 s cadence inside every keep-alive
    runtime, and a sweep would delete another process's unparseable record and
    move its dead one aside — a READER has no business doing either (the same
    reason the desktop feed passes ``False``). The classification is still
    asked for and still used: a record whose owner is gone is not resident and
    must not hold a slot in the cap.

    ``wedged`` records COUNT. The verdict says the owner is not ANSWERING, not
    that it is gone (a long turn or a starved scheduler reads the same way), and
    the process is still resident holding the memory this cap exists to bound —
    so counting it is the reading that keeps the bound honest. Only ``stale``,
    where the pid is proven gone, is dropped.
    """
    from local_operator.session.runtime import registry

    out: list[tuple[float, int]] = []
    for record, state in registry.scan(reap=False):
        if state == "stale" or getattr(record, "watching", False):
            continue
        if not getattr(record, "detached", False):
            continue
        if getattr(record, "busy", False):
            continue
        stamp = _claim_stamp(record)
        if stamp is None:
            continue
        out.append((stamp, record.pid))
    return out


#: HOW LONG AN EXIT REQUEST MAY ACT, in seconds (review round 2, R2-2/R2-5).
#:
#: The write and the withdrawal are not atomic with this reader, and the
#: requester's bound is ``cleanup.KEEP_ALIVE_PREEMPT_WAIT_S`` = 2 s. So a file can
#: be read here a moment BEFORE it is withdrawn — the runtime then leaves after
#: the delete has already given up, which is a lost optimisation rather than a
#: wrong exit — and a requester that dies between the two leaves its file behind
#: for good. Both are bounded by age: past this window a request is a statement
#: about an act that is over, and the NEXT runtime for that conversation ignores
#: it. Sixty seconds is 30x the tolerance the requester needs (its own wait, plus
#: a reaper tick) and short enough that a leftover stops mattering within one
#: user-visible minute.
_EXIT_REQUEST_FRESH_S = 60.0

#: Clock tolerance for a request whose stamp reads slightly in the future. Same
#: clock, so this only has to absorb microsecond jitter; anything beyond it is a
#: junk stamp, and ``registry``'s own readers treat a future stamp as expired
#: rather than immortal (``_unreadable_expired``, review round 3 MINOR 1).
_EXIT_REQUEST_SKEW_S = 5.0


def _exit_requested(runtime: object) -> bool:
    """Has an EXPLICIT DELETE asked THIS run to leave?

    WHO ASKS: ``cleanup.delete_session``, when the only thing keeping a
    conversation's directory alive is a runtime this policy itself is holding
    warm (QA round 1, Q-1 — a user who closes a conversation and deletes it was
    refused for up to ``keep_alive_seconds`` with a sentence telling them to
    stop a session they had just closed).

    WHY IT IS HONOURED ONLY HERE, in the drain loop: the loop is reached only
    with ``_should_exit`` holding, i.e. with no work, no viewer and no wake due,
    so honouring the request cannot cut anything. That is the whole safety
    property, and it is why this is a request the runtime grants rather than a
    signal it obeys — see ``registry.EXIT_REQUEST_NAME`` for what the signal
    alternatives cost.

    ADDRESSED TO THIS RUN **AND TO THIS MOMENT**, like ``control``'s stop marker:
    a request naming another pid or another conversation is not ours to honour,
    and one older than ``_EXIT_REQUEST_FRESH_S`` is a statement about an act that
    is over — so neither a leftover from a failed attempt nor the 2 s race
    between the requester's withdrawal and this read can end a runtime that has
    no claim to it. A request with no readable stamp is ignored for the same
    reason.
    A malformed or unreadable file reads as no request at all, because a failed
    read on a 250 ms tick must not be a decision.
    """
    record = getattr(runtime, "_record", None)
    session_id = str(getattr(record, "session_id", "") or "")
    pid = getattr(record, "pid", None)
    if not session_id or not isinstance(pid, int):
        return False
    try:
        from local_operator.paths import config_dir
        from local_operator.session.runtime import registry

        request = registry.read_exit_request(config_dir() / "sessions" / session_id)
    except Exception:  # noqa: BLE001 — a read that fails is not a request
        logger.debug("could not read the exit request", exc_info=True)
        return False
    if not isinstance(request, dict):
        return False
    if request.get("session_id") != session_id or request.get("pid") != pid:
        return False
    requested_at = request.get("requested_at")
    if isinstance(requested_at, bool) or not isinstance(requested_at, (int, float)):
        return False  # unattributable in time: not a request this reader acts on
    age = time.time() - float(requested_at)
    return -_EXIT_REQUEST_SKEW_S <= age <= _EXIT_REQUEST_FRESH_S


def _keep_alive_victim(runtime: object, cap: int) -> bool:
    """Is this runtime outside the machine-wide keep-alive LRU?

    True means: another ``cap`` runtimes acquired their claim on a window more
    recently than this one, so this one gives up its window and exits now. A
    claim is acquired by having a viewer LEAVE or by being ENGAGED (see
    ``_claim_stamp``), and both are compared on the same stamp, descending, with
    the pid breaking ties so the ordering is total — a tie at the boundary
    therefore resolves by pid, which is arbitrary but STABLE, and the design
    accepts the resulting N±1 (see :data:`DEFAULT_KEEP_ALIVE_MAX`).

    EVERY FAILURE TO ANSWER KEEPS THE RUNTIME, including the important one: a
    scan that does not contain OUR OWN record cannot say we are outside the cap,
    so it says nothing and we stay. The instrument being blind is not evidence of
    guilt, and the cost of that direction is bounded — the peers that can see
    themselves still preempt themselves — while the other direction is a runtime
    exiting because its record was momentarily unreadable.
    """
    mine = _warm_claim_at(runtime)
    if mine is None:
        return False
    try:
        candidates = _keep_alive_candidates()
    except Exception:  # noqa: BLE001 — a registry that will not read keeps the runtime
        logger.debug("keep-alive LRU scan failed; keeping runtime", exc_info=True)
        return False
    own_pid = getattr(getattr(runtime, "_record", None), "pid", None)
    if own_pid is None or all(pid != own_pid for _stamp, pid in candidates):
        # We are not in the population we just read, so it is not a population we
        # can be placed in. See the docstring.
        return False
    candidates.sort(reverse=True)
    return own_pid not in {pid for _stamp, pid in candidates[:cap]}


async def _keep_alive_victim_off_loop(runtime: object, cap: int) -> bool:
    """Run the keep-alive LRU scan without holding the serving loop.

    ``_keep_alive_victim`` reads and JSON-parses every ``run/mobile/*.json``
    record, classifies each with a liveness probe, and on a quiet/stale record
    can run a batched ``ps`` fork. The audit measured 3.4 ms CPU and 11.7 ms
    median / 79 ms p95 wall per scan on a 29-record run dir (and the tree's own
    loaded-host measurement was 119.6 ms) — synchronously inside the reaper
    coroutine every 5 s per warming runtime. That pause delays this runtime's
    heartbeat, RPC answers and stream frames for the whole scan.

    The scan is filesystem/process inspection only and mutates nothing
    (``reap=False``); move it to the default executor, like the other blocking
    reads in this file. ``_keep_alive_victim`` stays synchronous for its direct
    callers and tests.
    """
    return await asyncio.to_thread(_keep_alive_victim, runtime, cap)


def _drain_window_s(base_s: float, runtime: object) -> tuple[float, int]:
    """``(window_seconds, lru_cap)`` for a drain that is about to start.

    ``base_s`` is the ordinary drain (``DEFAULT_GRACE_S``, or the operator's
    ``LOP_SESSION_GRACE_S``). It is replaced by the keep-alive window for a
    runtime that HOLDS A CLAIM — a viewer has LEFT it, or somebody ENGAGED it
    (see ``_claim_stamp``) — and never shortened by it: an operator who widened
    the drain gets the wider of the two, because the runtime a person is involved
    with is the LAST one that should leave sooner than one nobody is.

    ``lru_cap`` of 0 means "no LRU check" and is returned exactly when the
    keep-alive does not apply (no claim, or the window is disabled), which is what
    keeps the registry scan off every runtime that has no claim to a window in the
    first place — an ``exec``, a wake delivery, a phone-only session: the ordinary
    3 s drain's own population, unchanged.

    THE POLICY IS READ HERE, AT THE MOMENT THE WINDOW IS DRAWN, and that is the
    whole reason this is a function rather than a value captured at reaper
    start: the DETACH half of the claim does not exist until a viewer leaves, so a
    policy read at boot would be a policy about a runtime nobody had looked at
    yet. (The engage half is known at boot — that is the point of it — but it is
    read through the same call so one place answers "does this runtime hold a
    claim".)
    """
    if _warm_claim_at(runtime) is None:
        return base_s, 0
    keep_alive_s = _keep_alive_seconds()
    if keep_alive_s <= 0:
        return base_s, 0
    return max(base_s, keep_alive_s), _keep_alive_max()


class _ProbeDefers:
    """Consecutive samples whose busy probe RAISED, and the last failure's text.

    Process-scoped rather than per-handle for the same reason
    ``_boot_record_pid`` is: one runtime per process, so this is the runtime's
    own state and a handle that is replaced mid-life (``/new``) must not hand a
    fresh probe a fresh sixty seconds.

    A HEALTHY SAMPLE RESETS THE STREAK, whatever it answered. The count is of
    CONSECUTIVE failures, so a probe that answers ``True`` (real work) or
    ``False`` (idle) between two failures clears it: the runtime is not being
    pinned by an unusable probe, and a later streak starts from zero.
    """

    def __init__(self) -> None:
        self.streak = 0
        self.detail = ""

    def evaluated(self) -> None:
        """The probe answered (either way). Clears the streak."""
        self.streak = 0
        self.detail = ""

    def unevaluable(self, detail: str) -> int:
        """Record one failure and return the new streak length."""
        self.streak += 1
        self.detail = detail
        return self.streak

    def reset(self) -> None:
        """Forget the streak. For tests, which share this module's state."""
        self.evaluated()


#: The one instance, at the scope of the one runtime each process hosts.
_probe_defers = _ProbeDefers()


def _busy_verdict(handle: object) -> tuple[bool, str]:
    """``(busy, unevaluable_detail)`` — the probe's answer AND its usability.

    SEPARATES "THE PROBE SAID YES" FROM "THE PROBE DID NOT ANSWER", which the
    ``bool`` return cannot express and which the residency bound has to
    distinguish: the first is work and pins the runtime forever by design, the
    second is a broken instrument and may pin it only for
    :data:`PROBE_DEFER_BOUND` samples. ``detail`` is empty exactly when the probe
    answered, and it is what the log line and the exit reason quote — a bound
    that fires without naming what was wrong with the probe is an unattributable
    exit, the failure mode this module's whole instrumentation exists to remove.
    """
    probe = getattr(handle, "is_busy", None)
    if not callable(probe):
        return False, ""
    try:
        return bool(probe()), ""
    except Exception as exc:  # noqa: BLE001 — uncertainty must keep the runtime working
        logger.debug("busy probe failed; treating work as in flight", exc_info=True)
        return True, f"{type(exc).__name__}: {exc}"


def _work_in_flight(handle: object) -> bool:
    """Is there work in flight that disposing NOW would destroy?

    THE one work predicate of this module, and the reason it is a function
    rather than two inline ``handle.is_busy()`` calls: the reaper's residency
    predicate (:func:`_should_exit`, term 1) and the signal drain
    (:func:`_drain_for_signal`) must agree on what "would lose nothing" means.
    They did not — the reaper sampled the handle, the signal handler never
    asked and disposed on the spot — and that asymmetry is what cut 32 turns
    off in the 2026-09-14 sweep: the same event the reaper would have deferred
    to a safe boundary was fatal when it arrived as a signal instead of as an
    idle tick.

    ``is_busy`` is the authority (never the record's derived ``busy`` bit): it
    covers a live turn, a parked approval, a running goal loop, live subagents,
    background jobs and a queued prompt.

    Absent probe -> ``False``, matching the long-standing treatment of reduced
    test handles and older implementations that never grew the accessor. A
    RAISING probe -> ``True``, and the direction is deliberate: ``is_busy``
    documents itself as failing closed, and a predicate that cannot be
    evaluated must never be the thing that ends a turn. (Letting it propagate,
    which the inline form did, also took the reaper down with it.)
    """
    return _busy_verdict(handle)[0]


def _monitor_holds(handle: object) -> bool:
    """Term 2's monitor leg, under the drain latch.

    A session's monitors tick only inside its own runtime, so a runtime that
    idle-exits between ticks leaves the watch dark until something else
    engages the session — the measured miss was 260 minutes. An armed monitor
    due within ``MONITOR_WARM_WINDOW_S`` therefore holds residency the way an
    imminent wake does. ``_draining`` wins over it: a rollover or lop-update
    drain is a committed departure, and the successor (re-engaged by the wake
    supervisor's monitors pass) inherits the watch from its counters file.
    Read through ``getattr`` like serving.py's latch reads, so a reduced test
    handle without the latch behaves as "not draining".
    """
    if getattr(handle, "_draining", False):
        return False
    return _monitor_within_window(handle)


def _release_dead_keep_alive(handle: Any, runtime: Any) -> bool:
    """May we give up *only* the extra warmth for a broken local runtime?

    Normal residency can ignore expired desktop leases, phone observers and
    unreadable probes. An early departure must instead prove detached idleness;
    the existing begin_retire latch still owns the final admission decision.
    """
    if not macos_disclaim.bootstrap_port_dead():
        return False
    try:
        record = runtime._record
        if (
            record.detached is not True
            or record.watching is not False
            or record.pending is not None
            or record.updating
            or handle._updating
            or handle._disposing
            or handle._draining
            or handle._retiring_cause
            or handle._queued_asks_open is not False
            or handle._session._deferred_job_results
            or not callable(handle.begin_retire)
            or not callable(runtime._try_retire_unobserved)
            or handle.is_busy() is not False
        ):
            return False
        # The ordinary wake/monitor wrappers intentionally swallow errors.
        # Read the same windows without losing the unknown case here.
        for due, window in (
            (handle.next_wake_due_at(strict=True), WARM_WINDOW_S),
            (handle.next_monitor_due_at(strict=True), _buildwatch.MONITOR_WARM_WINDOW_S),
        ):
            if due is not None and (
                type(due) is not int or due <= int(time.time() * 1000) + window * 1000
            ):
                return False
        counts = runtime.attach_clients(), runtime._other_observers(), runtime.phone_watchers
        return all(type(count) is int and count == 0 for count in counts)
    except Exception:  # noqa: BLE001 — unknown state keeps the normal window
        return False


def _should_exit(handle: object, runtime: object) -> bool:
    """The residency predicate (design §6.1): exit when ALL three hold.

    1. :func:`_work_in_flight` is False (``handle.is_busy()``) — no turn,
       compaction, subagents, jobs, queued prompts, or gate parked on a user's
       answer. Work is authoritative: nothing below can end a turn early. That
       predicate is shared with the signal drain, so "would lose nothing" has
       exactly one definition on this process.
    2. No wake is due within :data:`WARM_WINDOW_S` — a runtime about to fire
       its own wake is cheaper kept than re-spawned (see the constant) — and
       no armed monitor is due within ``MONITOR_WARM_WINDOW_S``
       (:func:`_monitor_holds`; a drain overrides that leg).
    3. No interactive viewer is attached — a user looking at the session is
       about to type, and holding the process warm turns "every message after
       a 3 s pause costs a cold start" into "the first message of a
       conversation costs one".

    AND THE FIRST TERM IS NOT ALLOWED TO PIN FOREVER BY FAILING. When the probe
    RAISES, the immediate answer stays fail-closed (``True`` — see
    :func:`_busy_verdict`: uncertainty must never be what ends a turn), but the
    failures are COUNTED, and a streak of :data:`PROBE_DEFER_BOUND` of them with
    nothing else holding the runtime is itself the verdict: a probe that has
    answered nothing for a minute is broken, not busy, and it may not keep a
    process alive for the life of the machine. Terms 2 and 3 must be consulted
    before that verdict is taken — a viewer or an imminent wake is a reason to
    stay that has nothing to do with the probe, and a streak measured through
    one would spend the bound on a runtime that was legitimately wanted — so
    this is the one path where the order is term 1, then 2 and 3, then the
    count. The exit is announced (WARNING at the first failure of a streak, and
    again with the reason at the bound) because an unattributable exit is the
    failure the whole of this module's instrumentation exists to remove.

    ORDER IS OTHERWISE UNCHANGED: for a probe that ANSWERS, this is the three
    terms in the order above and nothing else.

    Reconciling term 3 with the older rule "watchers and replicas observe
    work; they do not own it": both are still true, and they are about
    different things. OWNERSHIP of the work is the turn's — a viewer leaving
    does not abort a turn (term 1 is checked first and alone decides that),
    and a daemon-class client never holds anything. Term 3 is about
    READINESS: an attached interactive viewer is the one signal that the
    next message is imminent, so residency follows it. The phone's SSE
    watcher count (``phone_watchers``) stays out of the predicate — the
    daemon's connection is not the user's attention, and the phone's
    interactive attach dials as ``"attach"`` when it wants warmth.
    """
    busy, unevaluable = _busy_verdict(handle)
    if not unevaluable:
        # The ordinary path, byte for byte: the probe answered, so "would lose
        # nothing" has exactly one meaning here and in the signal drain.
        _probe_defers.evaluated()
        if busy:
            return False
        if _wake_within_window(handle) or _monitor_holds(handle):
            return False
        if _viewer_attached(runtime):
            return False
        return True
    # FAIL-CLOSED, COUNTED. A probe that raises pins for the immediate decision
    # (`_busy_verdict`), but only while nothing else is holding this runtime:
    # a viewer or an imminent wake is a reason to stay of its own, and counting
    # through one would spend the bound on a runtime whose residency was never
    # the probe's doing.
    if _wake_within_window(handle) or _monitor_holds(handle) or _viewer_attached(runtime):
        _probe_defers.reset()
        return False
    streak = _probe_defers.unevaluable(unevaluable)
    if streak == 1:
        logger.warning(
            "session runtime: the busy probe is unusable (%s); deferring, and leaving "
            "if it is still unusable after %d consecutive samples (~%.0fs)",
            unevaluable,
            PROBE_DEFER_BOUND,
            PROBE_DEFER_BOUND * REAP_CHECK_S,
        )
    if streak < PROBE_DEFER_BOUND:
        return False
    logger.warning(
        "session runtime: the busy probe has been unusable for %d consecutive samples "
        "(%s); work that cannot be read is not work still in flight, so leaving",
        streak,
        unevaluable,
    )
    return True


async def _clean_exit(
    handle: object,
    runtime: object,
    *,
    reason: str = "idle-exit",
    detail: str = "",
    requested: bool | None = None,
) -> None:
    """Dispose the quiescent session, then unpublish its owner record.

    The reaper reaches this only after ordinary gate timeouts and all resumed
    work have drained, so injecting a shutdown denial here would violate the
    same no-interruption invariant that selected this state.

    ``reason`` names WHY this runtime is leaving, and it is logged here rather
    than by the caller because this is the one place every planned exit
    converges. That line is not decoration: the reference investigation could
    not tell a refresh retirement from a SIGTERM from a torn install, because an
    exiting runtime logged nothing about itself and no exit record survived
    (design §1.6/§5.3).

    ``detail`` is the human sentence the calling path already computed — "no
    work, no viewer, no wake within 90s", the retirement's why-now, the signal
    that drained to the end of its turn. It is PASSED IN rather than re-derived
    here because the caller is the only place that knows it, and a second
    derivation in this module would be a second vocabulary for the same fact.
    It is durable now (``journal.write_exit_record``) as well as logged, which is
    what answers "when did it stop, and was it asked to" after the process is
    gone: the boot record's withdrawal can only say the exit ordering ran, not
    why it ran (2026-10-21 idle-exit left a session indistinguishable from a
    crash).

    The turn journal is told the same fact before the boot record is withdrawn,
    and in that order: a row left OPEN by a runtime that leaves anyway is the
    evidence a successor reads, and withdrawing the boot record first would
    strip the half that says which build the row's pid was running.

    THE EXIT RECORD IS WRITTEN BEFORE THE DISPOSE, not after it. Dispose is the
    step that can take minutes (it awaits every viewer's writer), so a runtime
    killed during it would otherwise leave a surviving boot record and nothing
    saying it was already on its way out — the exact ambiguity this record
    exists to remove. It is best-effort and never raises, like every instrument
    here.

    ``requested`` IS THE CALLER'S OWN VERDICT when it has one; ``None`` means
    "ask the durable evidence" (``_deliberate_stop_covers``). The socket ``stop``
    rung needs that override: the ladder deliberately stages its stop marker
    AFTER the target's ack (``control._graceful_stop``), so a runtime reading the
    marker at the instant it starts exiting races the write and reports
    ``requested: false`` for a stop a client demonstrably asked for — measured
    3/3 before this parameter existed. A signal keeps ``None``: its marker IS
    staged before the signal, and an unattributed SIGTERM must stay False.
    """
    boot = getattr(runtime, "_boot_build", None)
    logger.info(
        "session runtime: exiting (%s, pid %d, %s)",
        reason,
        os.getpid(),
        boot.label() if boot is not None else "<unknown>",
    )
    _note_journal_exit(handle, reason)
    wrote = _note_exit_record(handle, runtime, reason=reason, detail=detail, requested=requested)
    # THE RUN RECORD GOES NOW, while this run still owns the lease (dispose
    # releases it below). An absent run record and a written exit record are the
    # pair that says "this session's latest run left through its own exit path";
    # clearing first would let a kill before the write leave neither. AND IT GOES
    # ONLY IF THE RECORD LANDED (review round 2, MINOR-2): a failed write leaves
    # the previous run's record on disk, and a cleared marker would make the
    # listing present it as this departure's — the borrowed-history verdict the
    # fence exists to stop. Keeping the marker turns that case into "unknown".
    if wrote:
        _clear_run_record(handle, runtime)
    try:
        await handle.dispose()  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 — dispose is best-effort at exit
        logger.warning("child session dispose failed", exc_info=True)
    try:
        # ``aclose`` RAISES off the runtime's owning loop by design, and this
        # exit path runs on the SESSION's loop — after the serving plane moved
        # to its own thread, that is every daemon and exec teardown. The raise
        # here is swallowed by the ``except`` below, so the failure was quiet:
        # teardown still STARTED (``aclose`` requests the close before raising),
        # but nothing waited for it and the process could exit mid-teardown.
        # ``aclose_remote`` is the same teardown awaited across the thread hop;
        # a reduced test double that has only the owner-loop form falls back to
        # it, which is the behaviour that double was written against.
        remote = getattr(runtime, "aclose_remote", None)
        if callable(remote):
            await cast(Callable[[], Awaitable[None]], remote)()
        else:
            await runtime.aclose()  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        logger.debug("child runtime aclose failed", exc_info=True)
    _clear_boot_record()


#: The pid whose boot record THIS process published, or ``None``.
#:
#: Process-level rather than per-handle because the artifact is: one boot record
#: per process, written once at boot. It exists so the exit path can answer "do I
#: have a record to withdraw?" with a comparison instead of a filesystem call
#: (see :func:`_clear_boot_record` for why that matters).
_boot_record_pid: int | None = None


def _bind_boot_instrumentation(
    handle: object, *, session_id: str = "", cwd: str = ""
) -> "journal.TurnJournal | None":
    """Write this runtime's boot record and attach its turn journal.

    Both halves are INSTRUMENTS (design-session-survival §5) and both are
    therefore best-effort: a runtime that cannot write its own account must
    still run its turns, so every failure degrades to "no evidence" and is
    logged. The failure that would be worse than the incident they exist to
    diagnose is a session that cannot boot because an observability write
    failed.

    The build is read with ``LOP_BUILD_PREFIX`` exactly as ``server.py`` reads
    it for the session record — the same seam, read the same way, so the two
    artifacts cannot disagree about the build a comparison between them rests
    on.
    """
    global _boot_record_pid
    try:
        from local_operator import update as update_mod
        from local_operator.macos_disclaim import spawn_chain_facts
        from local_operator.session.runtime import journal

        session = getattr(handle, "_session", None)
        identity = str(getattr(session, "session_id", "") or session_id)
        directory = getattr(getattr(session, "_transcript", None), "directory", None)
        build = update_mod.installed_build(os.environ.get("LOP_BUILD_PREFIX") or None)
    except Exception:  # noqa: BLE001 — no identity, no artifacts; the turn still runs
        logger.warning("session runtime: boot instrumentation unavailable", exc_info=True)
        return None

    try:
        # The spawn chain rides the boot record too (not just the signal
        # receipt): the record is the artifact attribution readers already
        # prefer, and a chain recorded only at signal time would be missing for
        # every clean exit. Read from this process's environment — see
        # ``macos_disclaim`` for who writes it and why (2026-10-09 incident).
        journal.write_boot_record(identity, build, cwd=cwd, spawn_chain=spawn_chain_facts())
        _boot_record_pid = os.getpid()
        # THIS BOOT IS THE ONE MOMENT A NEW WRITER JOINS THE NAMESPACE, so it is
        # where the namespace is bounded: nothing else reaps ``run/host`` (see
        # ``journal.prune_boot_records``), and a directory that only ever grows
        # is what makes a recycled pid's stale record reachable.
        journal.prune_boot_records()
    except OSError:
        logger.warning("session runtime: could not write its boot record", exc_info=True)

    if directory is None:
        # A session with no transcript directory has nothing to attach a ROW to
        # (the record above still stands). Reachable only through a reduced
        # handle in a test, never through ``spawn_owned_session``.
        return None
    try:
        writer = journal.TurnJournal(directory, identity, build)
        attach = getattr(handle, "attach_turn_journal", None)
        if callable(attach):
            attach(writer)
        return writer
    except Exception:  # noqa: BLE001
        logger.warning("session runtime: could not attach its turn journal", exc_info=True)
        return None


@dataclass(frozen=True)
class _Arrival:
    """One terminating signal: the pairing entry AND the run key it was paired for.

    Both halves are produced by ONE read of the stop marker, which is why they travel
    together. The entry is the receipt ``signals``/``refusals`` row (name, number,
    time, sender, pairing, spawn chain); the run key is the receipt's identity
    (kind, session, pid, start time) and is NOT put inside the entry, because an
    entry carrying its own run key would be a second, divergent copy of the field
    ``covers_run`` pairs on.
    """

    entry: dict[str, Any]
    run_key: dict[str, Any]


def _stop_signal_routes(
    route: Callable[[signal.Signals], None],
) -> dict[int, Callable[[], None]]:
    """Every signal a sender can END this runtime with, mapped to ONE router.

    THE LIST IS EXPLICIT, AND THAT IS THE POINT. ``SIGTERM`` and ``SIGINT`` are the two
    a sender has always used. ``SIGQUIT``, ``SIGUSR2`` and ``SIGALRM`` are the residual
    levers a sender that knows the pids would otherwise still hold: all three are
    default-fatal, and NOTHING in-tree sends them to a runtime — so routing them costs
    no functionality and closes the lever. Installing a handler is what makes a signal
    non-fatal; taking the same route is what makes it obey the sanction gate.

    THREE SIGNALS ARE ABSENT ON PURPOSE, and each for a different reason:

    * ``SIGKILL`` cannot be handled at all. It is the escape hatch, every ladder's last
      rung, and ``lop stop --force``. Adding it would be a category error.
    * ``SIGUSR1`` is the task-stack EVIDENCE DUMP (``_install_usr1_dump``). It is
      non-fatal precisely BECAUSE that handler is installed, so the dump must keep its
      own route; folding it into the stop path would trade a diagnostic for a stop.
    * ``SIGHUP`` is already a no-op for a detached runtime (``_install_sighup_ignore``),
      so it needs no gate: it cannot end anything.

    Absent platform members are dropped rather than named: ``signal.SIGALRM`` does not
    exist on Windows and a bare attribute reference would be a NameError at boot.
    """
    routes: dict[int, Callable[[], None]] = {
        signal.SIGTERM: lambda: route(signal.SIGTERM),
        signal.SIGINT: lambda: route(signal.SIGINT),
    }
    for name in ("SIGQUIT", "SIGUSR2", "SIGALRM"):
        member = getattr(signal, name, None)
        if member is not None:
            routes[int(member)] = lambda _sig=member: route(_sig)
    return routes


def _signal_arrival(
    handle: object, runtime: object, sig: signal.Signals, *, draining: bool
) -> _Arrival | None:
    """OBSERVE a terminating arrival — pair it with any marker — writing nothing.

    ONE PAIRING PASS FOR THE DECISION AND THE ROW. The gate (:func:`_route_signal`)
    has to know whether a marker covers this run BEFORE it writes anything, because
    a refused arrival must not enter the receipt's ``signals`` list (see
    ``signal_receipt.merge_refusal``), and the row it does write must come from the
    same evaluation the decision used — a second marker read a few statements later
    could disagree with it.

    Runs on the loop thread as a loop callback, not in the C-level handler, so one
    read is legal here. BEST-EFFORT AND NEVER RAISES: a signal path must not be
    delayed or failed by an instrument. ``draining`` says a drain was already in
    force, which is how a REPEAT signal is told from the first.
    """
    try:
        from local_operator.session.runtime import signal_receipt

        session = getattr(handle, "_session", None)
        directory = getattr(getattr(session, "_transcript", None), "directory", None)
        server_record = getattr(runtime, "_record", None)
        session_id = str(
            getattr(session, "session_id", "") or getattr(server_record, "session_id", "") or ""
        )
        raw_started = getattr(server_record, "started_at", None)
        started_at = raw_started if isinstance(raw_started, (int, float)) else None
        in_flight = _work_in_flight(handle)
        action = "repeat-absorbed" if draining else ("drain" if in_flight else "stop")
        entry = signal_receipt.observe(
            Path(directory) if directory is not None else None,
            session_id=session_id,
            pid=os.getpid(),
            started_at=started_at,
            name=sig.name,
            number=int(sig.value),
            in_flight=in_flight,
            action=action,
        )
        return _Arrival(
            entry=entry,
            run_key={
                "kind": "runtime",
                "session_id": session_id,
                "pid": os.getpid(),
                "started_at": started_at,
            },
        )
    except Exception:  # noqa: BLE001 — see the docstring: never fail a signal path
        logger.debug("signal receipt unavailable", exc_info=True)
        return None


def _note_signal_cut_off(handle: object, receipt: dict[str, Any] | None) -> None:
    """Say, BEFORE anything else acts on a signal, what that signal is doing to a live turn.

    RUNS ON BOTH BRANCHES OF THE ROUTING, and that widening is the wave-B fix
    (2026-09-30 20:00). The turn's end event is published by whoever ends the
    turn, and that is not always this runtime's disposal: a tool the signal
    interrupts returns "aborted", the harness ends the turn, and the end event
    — aborted, no error, no cause — reaches ``_publish_attention_outcome``
    BEFORE any dispose rung gets to note anything. The taxonomy's default for
    that shape is the USER's own stop, which is how eleven sessions that only
    ever received an external SIGTERM were recorded as "stopped by the user".
    Evidence for that shape, from one of the victims (session
    ``b0cde841f189``, 2026-09-30): rows 251-253 at 20:00:11.545 are the
    assistant's ``send``/``wait`` batch and the ``wait`` result ``aborted``, and
    row 254 at 20:00:11.716 is ``interrupted``/``user-stop`` — 171 ms after the
    signal, with the drain still waiting for its boundary and no marker anywhere.

    WHY IT IS NOT LEFT TO THE DISPOSAL. The disposal's own note
    (``serving._note_retirement_cut_off``) is gated on ``disposal_cuts_a_turn``
    and runs at the END of the drain; everything published in between carries
    whatever cause is armed, and arming it at arrival is what makes the row
    honest for the whole window.

    WHY THAT IS SAFE, and the constraint any change here must respect: the
    cause is per-RUN state, cleared at the head of EVERY turn
    (``Session._run_turn``), and consumed only by an end event that says
    ``aborted`` — ``Session._classify_cut_off`` returns a normally-completed
    turn untouched. So an armed cause can brand only the turn that was live when
    the signal arrived, and cannot leak into a later run; the 2026-09-17
    incident the neighbouring comments cite came from arming at a retirement
    LATCH, which can run hours before the exit and while the process keeps
    serving. This arms at the signal, and the turns it can affect are the ones
    live at that instant.

    It stays gated on a live turn this exit would cut (``disposal_cuts_a_turn``):
    a signal arriving at a quiescent session arms nothing, because there is no
    turn whose end could be branded. And it stays SILENT for a sanctioned
    deliberate stop (``cut_off_verdict`` returns ``None`` there), so the socket
    op and the ladder's own stop read exactly as they always have.

    Scoped as narrowly as the evidence, and never raising: it runs inside a
    signal callback.
    """
    try:
        from local_operator.session.runtime import signal_receipt

        if not receipt or not receipt.get("signals"):
            return
        verdict = signal_receipt.cut_off_verdict(
            receipt["signals"][-1], count=int(receipt.get("count") or 1)
        )
        if verdict is None:
            return
        session = getattr(handle, "_session", None)
        cuts = getattr(session, "disposal_cuts_a_turn", None)
        note = getattr(session, "note_cut_off", None)
        if callable(cuts) and callable(note) and cuts():
            note(*verdict)
    except Exception:  # noqa: BLE001 — a signal path must never fail on bookkeeping
        logger.debug("could not note the signal's cut-off cause", exc_info=True)


def _note_journal_exit(handle: object, cause: str) -> None:
    """Tell the turn journal why this runtime is leaving. Best-effort.

    Only a turn still OPEN when this runs is affected — a quiescent exit says
    nothing, which is correct: there is no unfinished turn to attribute.
    """
    writer = getattr(handle, "_turn_journal", None)
    note = getattr(writer, "note_exit", None)
    if callable(note):
        note(cause)


def _run_identity(handle: object, runtime: object) -> "tuple[str, Path, int, float] | None":
    """``(session_id, conversation_dir, pid, started_at)`` for THIS run, or ``None``.

    ONE SPELLING of the run key, because three artifacts now have to agree about
    it: the exit record (what happened), the run record it clears (which run was
    the latest), and the boot-time run record the listing compares against. The
    cheap ``getattr`` chain is the same one ``_note_exit_record`` always used.

    ``None`` means this handle has no conversation to report about — an
    in-process session, a reduced test double, a runtime whose transcript has no
    directory. That guard is also what keeps the 40 ms exit-path timing tests
    untouched: they run against handles with no ``_session`` at all.
    """
    session = getattr(handle, "_session", None)
    directory = getattr(getattr(session, "_transcript", None), "directory", None)
    record = getattr(runtime, "_record", None)
    session_id = str(getattr(session, "session_id", "") or getattr(record, "session_id", "") or "")
    if not session_id or directory is None:
        return None
    started_raw = getattr(record, "started_at", 0.0)
    started_at = float(started_raw) if isinstance(started_raw, (int, float)) else 0.0
    return session_id, Path(directory), os.getpid(), started_at


def _note_exit_record(
    handle: object,
    runtime: object,
    *,
    reason: str,
    detail: str,
    requested: bool | None = None,
) -> bool:
    """Write this run's durable exit record. Best-effort, never raises.

    Returns whether a record LANDED. The caller needs that answer to decide
    whether it may also retire the run marker (``_clear_run_record``): the
    listing reads "run marker absent" as the clean-exit pair and will then show
    whatever exit record it finds, so clearing the marker after a FAILED write
    would let the PREVIOUS run's record explain this departure (review round 2,
    MINOR-2). A missing marker is honest only when the record beside it is
    this run's own.

    THE SAME SHAPE AS ``_note_journal_exit``, one rung stronger: the journal is
    the statement about the TURN, this is the statement about the PROCESS, and
    it is the one that answers the question a ``stored`` row raises — when did it
    stop, and did anybody ask. ``journal.write_exit_record`` owns the artifact,
    its staging and its schema; this function only collects the facts the
    runtime itself holds and refuses to write a record it cannot qualify.

    ``requested`` IS READ HERE rather than in the writer, because only this
    process holds the run key (its own pid and its record's start), and the
    marker's coverage rule is a session-plane rule this module already lives on
    the far side of. A marker naming a PREVIOUS run of the same session must not
    brand this departure as the user's own act — the wrong-verdict hole QA round
    1 found in the attribution path.

    THE ``requested`` PARAMETER IS THE CALLER'S OWN VERDICT (review round 1,
    BLOCKER). The socket ``stop`` rung asks the target to stop and stages its
    marker only after the target's ack (argued in ``control._graceful_stop``), so
    a runtime that reads the marker while starting its exit — the same tick —
    finds nothing and reports ``requested: false`` for a stop a client
    demonstrably requested. Measured 3/3 before this parameter existed. The
    caller that knows (the amain trigger naming ``socket-stop``) states it; every
    other path passes ``None`` and gets the durable-evidence answer, which is
    what keeps an unattributed SIGTERM at False.
    """
    try:
        from local_operator.session.runtime import journal

        identity = _run_identity(handle, runtime)
        if identity is None:
            return False
        session_id, directory, _pid, started_at = identity
        boot = getattr(runtime, "_boot_build", None)
        landed = journal.write_exit_record(
            session_id,
            conversation_dir=directory,
            pid=_pid,
            started_at=started_at,
            reason=reason,
            detail=detail,
            requested=(
                _deliberate_stop_covers(directory, started_at) if requested is None else requested
            ),
            build=boot.label() if boot is not None else "",
        )
        return landed is not None
    except Exception:  # noqa: BLE001 — an exit path never fails over an instrument
        logger.debug("session runtime: could not write its exit record", exc_info=True)
        return False


def _boot_cost() -> dict[str, Any] | None:
    """What getting to "addressable" cost THIS boot, for the run record.

    WHY: a cold start's wall can be 150 s while its stages attribute to ~2-4 s of
    CPU; this says where the rest went. ``session.runtime.boot_cost`` owns the
    sources and the reasoning; the fields, as a person debugging a slow boot reads
    them:

    * ``window`` — what the numbers below cover: ``"since-exec"`` for a cold
      spawn (process start, including interpreter start-up and imports, to this
      record), ``"since-adoption"`` for an adopted standby (the instant the spare
      became this session's runtime, to this record). An adopted spare may have
      idled for up to its 900 s idle window first; that is never charged here.
    * ``wall_s`` — elapsed time over the window.
    * ``cpu_s`` — CPU this process spent over the window.
    * ``waited_for_cpu_s`` — ready to run but not on a core: starvation.
    * ``blocked_s`` — not ready to run at all: waiting on I/O, a lock, a timer,
      a socket or another process.
      For a boot doing its work on one thread the three add up to ``wall_s``;
      CPU and ready time are summed over threads, so parallel threads can push
      ``cpu_s`` past ``wall_s`` (``boot_cost.window`` says why that is allowed).
      BOTH ARE ``null`` when the split cannot be trusted: the ready-to-run time
      is unreadable, or (Linux) the kernel reports zero run-queue wait while wall
      materially exceeds CPU (schedstats off, sandboxed ``/proc``). Then no bucket
      absorbs the gap — ``wall_s - cpu_s`` is simply unattributed. On Linux a
      thread that exits during the scan is skipped, so ``waited_for_cpu_s`` can
      read low by that thread's share rather than vanish.
    * ``voluntary_switches`` / ``involuntary_switches`` — raw ``getrusage``
      counts over the window. Evidence only: on macOS blocking waits are booked as
      involuntary too, so their ratio does NOT distinguish starved from blocked.
    * ``load_1m`` — the host's 1-minute load at this instant.
    * ``standby`` — ``true`` when a pre-warmed spare (``session.runtime.standby``)
      was adopted, ``false`` for a cold spawn. When true, ``before_adoption``
      holds the same breakdown for the spare's own life (exec to adoption: its
      warm-up plus however long it idled), so the warm is visible but separate.

    COST, measured on this Mac (macOS 27, arm64, load 28-31; #3226 round 1): ~6 us
    per call steady state. The FIRST call in a cold child is ~1 ms (median of 9,
    range 0.4-6.9 ms: building the ctypes struct and resolving ``proc_pid_rusage``);
    after the standby warm-up's own ``boot_cost.sample()`` it is ~0.04 ms. Not
    counted here: importing ``journal`` (5-22 ms on a loaded host), which this
    call site already paid before ``boot`` existed. No subprocess, lock or
    directory walk on macOS (Linux lists ``/proc/self/task``). Never raises —
    the record is written without it.
    """
    try:
        from local_operator.session.runtime import boot_cost, journal

        now = boot_cost.sample()
        if now is None:
            return None
        adopted = journal.adoption_snapshot()
        cost: dict[str, Any] = {
            "window": "since-adoption" if adopted is not None else "since-exec",
            **boot_cost.window(now, adopted),
            "load_1m": None,
            "standby": adopted is not None,
        }
        try:
            cost["load_1m"] = round(os.getloadavg()[0], 2)
        except OSError:
            pass
        if adopted is not None:
            cost["before_adoption"] = boot_cost.window(adopted)
        return cost
    except Exception:  # noqa: BLE001 — boot must not fail over an instrument
        logger.debug("session runtime: could not measure its boot cost", exc_info=True)
        return None


def _note_run_start(handle: object, runtime: object) -> None:
    """Announce this run in the conversation directory. Best-effort, never raises.

    Called the moment the run has an identity (``RuntimeServer`` constructed) and
    before the serving plane can make the process addressable. It is the boot half
    of the pair the listing reads: a stored row is only allowed to show the exit
    record when THIS marker names the same run (see ``info.collect._stored_lines``),
    so a run that was killed instead of exiting leaves its marker behind and the
    row reads unknown rather than borrowing the previous run's departure.

    The bound is the window between process entry and ``RuntimeServer``'s
    construction: a kill there leaves no marker for that attempt, so a listing in
    that instant can still show an older record. Nothing above that line holds the
    run's ``started_at``, so writing earlier is not possible.

    A FAILED WRITE HERE IS THE SECOND BOUND, and it is stated at the call site
    because no reader can see it (review round 2, MINOR-2): with no marker on
    disk, the listing takes the absent-marker/record pair as a clean exit and can
    surface an OLDER run's record. It is the same degraded-store class as a
    failed exit-record write (disk full, read-only config root) and no positive
    marker is cheap here — a second durable write would fail on exactly the store
    that just refused the first. The alternative — degrading every listing by
    requiring a marker that legitimately never exists on a store that predates
    this build — would turn history into permanent unknowns to cover a store that
    is already broken.
    """
    try:
        from local_operator.session.runtime import journal

        identity = _run_identity(handle, runtime)
        if identity is None:
            return
        session_id, directory, pid, started_at = identity
        journal.write_run_record(
            session_id,
            conversation_dir=directory,
            pid=pid,
            started_at=started_at,
            # Measured here because this is the latest point that still precedes
            # the serving plane: it is the cost of getting to "addressable".
            boot=_boot_cost(),
        )
    except Exception:  # noqa: BLE001 — boot must not fail over an instrument
        logger.debug("session runtime: could not write its run record", exc_info=True)


def _clear_run_record(handle: object, runtime: object) -> None:
    """Remove THIS run's boot-time run record on a clean exit. Best-effort.

    Called BETWEEN the exit record's write and the dispose, while the lease is
    still this process's: the pair "record written, run record gone" is what a
    later listing reads as a completed departure, and a process killed before the
    unlink still matches the record's run key (same pid, same start), so it is
    never mistaken for an unexplained death.
    """
    try:
        from local_operator.session.runtime import journal

        identity = _run_identity(handle, runtime)
        if identity is None:
            return
        _session_id, directory, pid, started_at = identity
        journal.clear_run_record(directory, pid=pid, started_at=started_at)
    except Exception:  # noqa: BLE001 — an exit path never fails over an instrument
        logger.debug("session runtime: could not clear its run record", exc_info=True)


def _deliberate_stop_covers(directory: Path, started_at: float) -> bool:
    """Whether a durable stop marker attests to THIS run of this session.

    The coverage RULE is ``attention._stop_marker_covers_run``'s, imported
    lazily rather than restated: it is the rule that decides whether a stop
    marker may narrate a death as deliberate, and a second copy here is free to
    drift into the wrong-verdict direction. The carrier is a plain namespace
    because that function reads exactly ``pid`` and ``started_at``.
    """
    from types import SimpleNamespace

    from local_operator.session.attention import _stop_marker_covers_run
    from local_operator.session.runtime import registry

    marker = registry.read_stop_marker(directory)
    if marker is None:
        return False
    return _stop_marker_covers_run(
        marker, directory, SimpleNamespace(pid=os.getpid(), started_at=started_at)
    )


def _clear_boot_record() -> None:
    """Withdraw this pid's boot record on a CLEAN exit. Best-effort.

    The asymmetry is the evidence: a record that survives its process says the
    process stopped without running its own exit ordering, which is the fact
    the 2026-09-15 fleet could not establish about itself. Withdrawing here is
    also what keeps ``run/host`` bounded — one record per unaccounted death,
    not one per runtime ever spawned.

    THE GUARD IS NOT AN OPTIMISATION. Nothing is attempted when this process
    never published a record, and the exit path is TIMED by the reaper's own tests
    (``test_process_reaper`` measures the spread of ``_clean_exit`` elapsed times
    to 40 ms), so an instrument must not add work to it for a host that has no
    record to withdraw — an in-process session, a reduced handle, every test that
    never binds instrumentation. (The other half of this reasoning is gone: the
    withdrawal used to resolve ``run_dir()``, which MKDIRS the namespace, so an
    unconditional call also created a directory it had nothing to put in. Since
    #1666's review round 1, R1-1 the resolvers are pure and only the WRITERS'
    ``ensure_*`` spellings create, so the call is now free of that side effect.)
    """
    if _boot_record_pid != os.getpid():
        return
    try:
        from local_operator.session.runtime import journal

        journal.clear_boot_record()
    except Exception:  # noqa: BLE001 — an exit path never fails over an instrument
        logger.debug("session runtime: could not withdraw its boot record", exc_info=True)


def _idle_exit_reason() -> str:
    """The cause string a quiet exit reports, naming the term that actually held.

    Two quiet exits reach ``_clean_exit`` from the same branch and they mean very
    different things, so the cause distinguishes them: an ordinary idle exit was
    PROVEN idle (no work, no viewer, no wake), while an exit on
    :data:`PROBE_DEFER_BOUND` was never proven anything — it was proven
    UNREADABLE. Folding the second into the first would put the most informative
    departure in this module's history behind the same word as a routine one,
    which is exactly the ambiguity ``_clean_exit``'s ``reason`` argument exists to
    remove (design §1.6/§5.3: an exit that says nothing about itself).

    A function rather than an expression at the call site because the streak, the
    bound and the last failure are three separate pieces of module state and the
    ONE place that reads them together is here.
    """
    if _probe_defers.streak < PROBE_DEFER_BOUND:
        return "idle-exit"
    return (
        f"idle-exit (busy probe unusable for {_probe_defers.streak} samples: "
        f"{_probe_defers.detail})"
    )


async def _reaper(handle: object, runtime: object, stop: asyncio.Event) -> bool:
    """Exit the disposable session runtime after one uninterrupted idle drain.

    The drain is re-checked every ``REAP_CHECK_S`` against the full predicate,
    so any term flipping back — work arriving, a viewer attaching, a wake
    entering the warm window — cancels it and the clock restarts from the
    next fully-idle tick. A wake that fires during the drain starts a turn,
    which flips ``is_busy()``: that is how "due within the drain" fires once,
    in-process, with no supervisor involvement.

    TWO WAYS TO LEAVE, and the difference between them is the whole point of
    :class:`_BuildWatch`. The QUIET exit above is the residency policy: it waits
    for a fully idle runtime and is cancelled by anything that comes back. The
    BUILD exit is an obligation: once a runtime has been observed declining a
    replaced build past the bound — or has lost the tree it loaded — it stops
    admitting work and leaves at the first instant its OWN work is done, viewer
    or no viewer. Nothing in flight is ever aborted by either path.

    IT RETURNS WHETHER IT RAN THE CLEAN ORDERING, and that is not decoration:
    there are TWO normal returns and they mean opposite things to ``amain``.
    ``True`` is the exit leg — ``_clean_exit`` has run (deny → dispose →
    aclose) and the caller owes nothing. ``False`` is the empty-hands return,
    taken when ``stop`` was set by a task OTHER than this one: the signal
    drain's bound expiry or its no-latch fallback (``_drain_for_signal``),
    ``_on_signal``'s nothing-in-flight rung, the socket ``stop`` op
    (``_on_socket_stop``), or a drain another task ran to its own end. Nothing
    was disposed HERE, so the caller still owes the whole ordering. A caller
    that cannot tell the two apart skips an exit it owes — see
    :func:`_clean_ordering_already_ran` and issue #1250.
    """
    try:
        return await _reap_until_stopped(handle, runtime, stop)
    finally:
        _buildwatch.session_upgrade = None


async def _reap_until_stopped(handle: object, runtime: object, stop: asyncio.Event) -> bool:
    grace_s = _grace_seconds()
    boot: BuildStamp | None = getattr(runtime, "_boot_build", None)
    watch = _BuildWatch(boot)
    read_build = _buildwatch.OffLoopBuildRead("session runtime")
    next_build_check = time.monotonic() + _build_check_seconds(BUILD_CHECK_S)
    #: Set once this runtime has committed to leaving for the build on disk.
    #: Non-local to the tick: the exit is re-attempted on both loop levels.
    drain: _Drain | None = None
    #: Whether a failed import has already cut one wait short (below).
    hurried = False
    #: Whether "no install to move to" has been logged for the current outage.
    stranded = False

    async def refresh_check() -> bool:
        """The build branch on its own slower cadence. True once the
        runtime has retired (the caller returns). Runs on BOTH loop levels
        below: outside the drain — where an attached viewer, which holds the
        quiet exit, must not hold this — and inside it, because a grace of
        minutes (``LOP_SESSION_GRACE_S``) would otherwise starve the check
        for an unwatched runtime that is exactly the one nobody else will
        ever refresh."""
        nonlocal next_build_check, drain, hurried, stranded
        # An import that failed for want of the install is a person already looking
        # at the consequence, so the first one does not wait for the cadence.
        needed = _install_watch is not None and bool(_install_watch.needed)
        if time.monotonic() < next_build_check and (hurried or not needed):
            return False
        hurried = hurried or needed
        next_build_check = time.monotonic() + _build_check_seconds(BUILD_CHECK_S)
        newer = await read_build(_build_changed, watch.boot)
        _buildwatch.note_session_build(watch.boot, newer, settled=True)
        unread = newer is _buildwatch.READ_UNKNOWN
        # A read that did not answer counts no decline, but it must not hide a
        # missing tree: that is the install the read was asking about.
        poll = watch.judge(handle, None if unread else newer)
        if poll.files_gone and (drain is None or not drain.files_gone):
            if not _successor_install_ready():
                # NOWHERE TO GO, so no departure is announced: leaving would hand the
                # session to a process that cannot start, and be retried for ever.
                # The runtime keeps what it has in memory, a command that needs more
                # is told to reinstall (``_watch_loaded_install``), and this check
                # keeps asking, so a reinstall is noticed without anyone restarting.
                if not stranded:
                    stranded = True
                    logger.error(
                        "session runtime: the install this process loaded is gone and there is "
                        "no current install to move to; reinstall Local Operator"
                    )
                return False
            stranded = False
            # THE LOSS OUTRANKS WHATEVER WAS UNDER WAY. An ordinary build handover
            # may be waiting for an idle instant, or may have given up and gone back
            # to serving (``_abandon_move``); neither is open to a runtime that can
            # no longer import. A latch that is still held is kept and its clock
            # restarted, one that was released is taken again.
            if drain is not None and getattr(handle, "_draining", False):
                drain.files_gone = True
                drain.progress = None
            else:
                drain = await _begin_drain(poll, handle, runtime, stop) or drain
        if unread:
            # The disk did not answer this tick: judge nothing (no decline
            # counted, no refresh, no new drain). A drain ALREADY latched keeps
            # its departure — it acts on the commitment, not on this read.
            if drain is not None:
                return await _drain_for(drain, handle, runtime, stop, read=read_build)
            return False
        if drain is not None:
            # A LATCHED DRAIN WINS, and it is tested FIRST (review round 1,
            # MINOR 2). The drain latches while the runtime is busy by
            # construction, so the first build check after the work ends finds
            # it idle-and-newer; taking the soft rung there would draw a SECOND
            # ``BUILD_STAGGER_S`` slice at the exit — the exact delay
            # ``_Drain.stagger_until`` is drawn at drain start to avoid — and
            # announce ``retiring`` a second time for one departure.
            #
            # A drain whose bound expired stays HERE too, with its latch released
            # (``_abandon_move``): the commitment is what is being kept, not the
            # refusal, so the tick still retries the departure and the clean idle
            # exit is still what ends it.
            return await _drain_for(drain, handle, runtime, stop, read=read_build)
        if poll.files_gone:
            return False  # its own path, above, could not latch; ask again
        if poll.refreshable():
            return await _refresh_for(
                cast("BuildStamp", poll.newer), handle, runtime, stop, read=read_build
            )
        if not poll.draining():
            return False
        drain = await _begin_drain(poll, handle, runtime, stop)
        if drain is None:
            return False
        return await _drain_for(drain, handle, runtime, stop, read=read_build)

    while not stop.is_set():
        # Sleep at 1 Hz only while healthy and idle (not draining for retirement
        # and not counting a probe-defer streak toward PROBE_DEFER_BOUND). Keep
        # monkeypatched fast REAP_CHECK_S (< 0.25 s) verbatim for unit tests.
        idle_sleep_s = (
            _IDLE_REAP_CHECK_S
            if drain is None and _probe_defers.streak == 0 and REAP_CHECK_S >= 0.25
            else REAP_CHECK_S
        )
        await asyncio.sleep(idle_sleep_s)
        if stop.is_set():
            continue
        if await refresh_check():
            return True
        if stop.is_set():
            continue
        if drain is not None:
            # Committed to leaving. Neither the quiet-exit grace nor term 3 of
            # ``_should_exit`` applies here: a viewer that is looking at this
            # session is re-engaging it (the ``retiring`` frame went out at
            # drain start at the latest, and often minutes ago), and a grace
            # window is for a runtime that might still be wanted — this one has
            # already stopped taking work.
            retired = await _drain_for(drain, handle, runtime, stop, read=read_build)
            if retired:
                return True
            continue
        if not _should_exit(handle, runtime):
            continue
        # THE WINDOW IS DRAWN HERE, not once at reaper start, because the
        # question it answers can change while this runtime lives: a keep-alive
        # claim is acquired by a viewer LEAVING (``detached_at`` does not exist
        # until then) or by being ENGAGED at boot, and it can be re-drawn from a
        # later departure inside one drain. See ``_drain_window_s`` and
        # ``_claim_stamp``. A runtime holding neither claim gets the old grace
        # and an ``lru_cap`` of 0, which keeps the registry scan off it entirely.
        window_s, lru_cap = _drain_window_s(grace_s, runtime)
        deadline = time.monotonic() + window_s
        next_lru_check = time.monotonic() + KEEP_ALIVE_SCAN_S if lru_cap > 0 else None
        drained = False
        preempted = False
        dead_bootstrap = False
        requested = False
        idle_since = time.monotonic()
        #: The CLAIM this window was drawn from — the same value
        #: ``_drain_window_s`` keyed it on (``_claim_stamp``), so the two cannot
        #: disagree about what the window is anchored to. A DIFFERENT one means the
        #: claim MOVED inside this drain: a viewer attached and left again, which is
        #: a fresher statement than the engage the window may have been drawn from,
        #: and the window then has to be drawn again from that departure (see the
        #: tick). Watching the detach stamp alone was the same reading only while
        #: nothing else could move the claim — a fact that would stop being true the
        #: moment ``engaged_at`` acquired a second writer, and silently (agent review
        #: round 1, finding 4).
        drawn_from = _warm_claim_at(runtime)
        while time.monotonic() < deadline:
            await asyncio.sleep(REAP_CHECK_S)
            if await refresh_check():
                return True
            if stop.is_set() or not _should_exit(handle, runtime):
                break  # a predicate term flipped back (or shutdown began)
            if _exit_requested(runtime):
                # AN EXPLICIT DELETE ASKED THIS RUNTIME TO GO (``cleanup``'s
                # preempt, QA round 1 Q-1). It is honoured HERE, inside the
                # drain, which is the one place that PROVES nothing is in
                # flight: the loop is reached only with ``_should_exit``
                # holding, so the exit cannot cut a turn, a job, a wake or a
                # viewer — the requester gets a runtime that leaves if it is
                # idle and a refusal if it is not, with no path to destruction.
                logger.info(
                    "session runtime: an explicit delete asked this runtime to leave; "
                    "exiting cleanly (idle-exit)"
                )
                # NOT ``drained``: this drain did not run its window to the end,
                # and the exit line below reports the SECONDS IT ACTUALLY IDLED —
                # the same misstatement review round 1 (F4) caught on the LRU's
                # path, which would otherwise print "idle for 300.0s" for a 0.15 s
                # stay (review round 2, R2-4).
                requested = True
                break
            stamp = _warm_claim_at(runtime)
            if stamp is not None and stamp != drawn_from:
                # THE CLAIM MOVED INSIDE ONE TICK: a viewer that came and went,
                # attach/detach later in the same drain, leaves this drain
                # holding a window drawn BEFORE the departure it is meant to
                # serve: the tick that would have cancelled the drain saw a
                # viewer, and by the next one the viewer is gone, so
                # ``_should_exit`` never went false and the window was never
                # drawn again. Measured: a bench whose viewer attaches and
                # disposes inside 0.25 s took the cold spawn ~1 run in 8, and QA
                # round 1 measured the second-detach case leaving on the FIRST
                # window instead of the newer one. The contract is about the
                # STATE ("a viewer was here and left"), so it must not depend on
                # a viewer outliving the sampling interval, nor on there being
                # only one departure per drain. Re-drawing only when the stamp
                # MOVED keeps the config read off every runtime that has no
                # claim to a window, and a drain that nothing touches pays
                # exactly what it paid before.
                drawn_from = stamp
                window_s, lru_cap = _drain_window_s(grace_s, runtime)
                deadline = time.monotonic() + window_s
                idle_since = time.monotonic()
                next_lru_check = time.monotonic() + KEEP_ALIVE_SCAN_S if lru_cap > 0 else None
            if next_lru_check is not None and time.monotonic() >= next_lru_check:
                next_lru_check = time.monotonic() + KEEP_ALIVE_SCAN_S
                if await _keep_alive_victim_off_loop(runtime, lru_cap):
                    # NOT A FAILURE AND NOT A DEADLINE: the machine has ``lru_cap``
                    # runtimes that acquired their claim more recently, so this window
                    # is the one to give up. The exit that follows is the ordinary
                    # idle exit (the predicate still holds and nothing is in flight);
                    # only the reason it stopped waiting is different.
                    logger.info(
                        "session runtime: not among the %d most recently claimed idle "
                        "runtimes; giving up the keep-alive window",
                        lru_cap,
                    )
                    preempted = True
                    break
            # Only give up EXTRA warmth. Keep the ordinary absolute deadline
            # on uncertainty, an undeliverable row or a refused early latch:
            # unlike delivered work none of those starts another idle window.
            now = time.monotonic()
            if idle_since + grace_s <= now < deadline and _release_dead_keep_alive(handle, runtime):
                queued = await _queued_work_arrived(handle, strict=True)
                if queued or stop.is_set() or not _should_exit(handle, runtime):
                    break
                stamp = _warm_claim_at(runtime)
                if stamp is not None and stamp != drawn_from:
                    break  # a viewer came and went during inbox delivery
                if queued is None:
                    continue
                # The inbox pass can yield, and admission runs on a separate
                # loop. Recheck under the server's reservation before latching.
                reserve = getattr(runtime, "_try_retire_unobserved")
                dead_bootstrap = reserve(
                    lambda: drawn_from == _warm_claim_at(runtime)
                    and _release_dead_keep_alive(handle, runtime)
                    and getattr(handle, "begin_retire")("idle-exit")
                )
                if dead_bootstrap:
                    break
        else:
            drained = True
        if not (drained or preempted or requested or dead_bootstrap):
            continue
        if not (requested or dead_bootstrap) and await _queued_work_arrived(handle):
            # A QUEUED MESSAGE IS WORK (PR #3447 QA Q1). An owner whose idle
            # clock ran out while it was stopped (SIGSTOP, a long system sleep)
            # wakes straight into this exit before its 1 s inbox watcher ticks,
            # and the rows senders were told "runs when free" would wait for the
            # next open. One live pass first: whatever it delivers starts work,
            # and the next tick re-reads the residency predicate.
            continue
        # The LAST instant before the exit, and the reason it is a latch rather
        # than another ``_should_exit`` sample: the grace loop's condition can
        # go false on the same tick that a ``prompt`` or ``peer_message`` opens
        # a turn, and this branch then disposes without re-reading the
        # predicate — aborting work it had just refused to wait for. The latch
        # commits the runtime to leaving in the same synchronous step that
        # checks it, so from here the admissions REFUSE and the claim is true by
        # construction (design §5.1).
        begin_retire = getattr(handle, "begin_retire", None)
        # THIS RUNG PROVES NOTHING WAS IN FLIGHT, and the cut-off note now says
        # so by construction rather than by an argument here: the note is
        # written only for a turn the disposal is about to ABORT
        # (``ServingSessionHandle._note_retirement_cut_off``), and the grace
        # loop above only falls through with the whole residency predicate
        # holding — no turn, no job, no gate parked on the user — while the
        # latch refuses admissions from the same instant, so no turn can appear
        # between them either. Arming a cause at the LATCH (what this branch did
        # until 2026-09-17) claimed the opposite, and the claim was not free:
        # the note is consumed by whichever run end comes next, and the teardown
        # synthesises one for a run whose outcome was never published — so a
        # quiet update that caught nothing published a durable "error" row for a
        # run that had already ended, rendered as an unexplained cut-off because
        # ``idle-exit`` is a retirement label and not a cause in
        # ``incidents.CUT_OFF_CAUSES``. Six such rows on the reporting host
        # (2026-09-17); the one read in full is session ``1ee642a5a098``, whose
        # last turn row is 09:57:24 and whose ``error`` row was published at
        # 09:59:31 against the run that had already ended. The retirement is
        # still latched — the refusal and the log line need it.
        if not dead_bootstrap and callable(begin_retire) and not begin_retire("idle-exit"):
            logger.info("session runtime: work arrived as the idle drain closed; keeping")
            continue
        # THE REASON NAMES THE TERM THAT ACTUALLY HELD; see ``_idle_exit_reason``.
        reason = _idle_exit_reason()
        # THE SENTENCE THE EXIT PATH ALREADY COMPUTES, hoisted to a name so the
        # log line and the durable exit record cannot drift: the record carries
        # what the runtime SAID, not a re-rendering of the reason token (agent's
        # rule — pass the detail in, never re-derive it in a reader).
        detail = f"no work, no viewer, no wake within {WARM_WINDOW_S:.0f}s"
        # WHAT WAS MEASURED, not what was allowed (review round 1, F4). On the
        # ordinary path the two agree — the drain ran its window to the end — so
        # this prints the window. On a preemption (the LRU gave the slot up) the
        # runtime idled for a fraction of it, and printing the window made a
        # reader sizing residency from the log off by 60x; the LRU line above
        # names the reason, and this line now names the elapsed time.
        logger.info(
            "session runtime: idle for %.1fs (no work, no viewer, no wake within %.0fs); "
            "exiting cleanly (%s)",
            # WHAT WAS MEASURED for EVERY reason the drain can end early — the
            # LRU giving the slot up and an explicit delete asking are both
            # "stopped waiting", and only a drain that expired may claim its
            # window (review round 1 F4, review round 2 R2-4).
            window_s if drained else time.monotonic() - idle_since,
            WARM_WINDOW_S,
            reason,
        )
        await _clean_exit(handle, runtime, reason=reason, detail=detail)
        stop.set()  # amain's wait() returns; exit code stays 0
        return True

    # THE EMPTY-HANDS RETURN. ``stop`` was set by another task while this loop
    # was parked — the signal drain's bound expiry (``_drain_for_signal``), that
    # drain's no-latch fallback for a reduced handle, ``_on_signal``'s
    # nothing-in-flight rung, the socket ``stop`` op (``_on_socket_stop``), or a
    # drain another task ran to its own end — so an exit is under way and this
    # loop is not the one running it. ``False`` is what tells ``amain`` that it
    # still owes the deny → dispose → aclose ordering, and the ordering is
    # exactly what a bare ``exception() is None`` at that call site used to
    # lose: both returns look identical to it, so a 0.25 s tick landing in the
    # same loop iteration as a drain bound skipped the whole exit block (#1250).
    #
    # NB a build rung the REAPER runs is NOT among those producers, and the
    # distinction is worth keeping straight: ``_refresh_for`` and ``_drain_for``
    # run ``_clean_exit`` in the task that calls them and then return ``True``, so
    # that rung is the exit leg, not this return. A drain that ran out
    # ``BUILD_DRAIN_PROGRESS_S`` with work in flight used to be such a producer too,
    # and no longer is: it ABANDONS the handover and keeps serving
    # (``_abandon_move``), so the only build rung that reaches this return is a
    # clean idle handover.
    return False


def _clean_ordering_already_ran(reaper: "asyncio.Task[bool]") -> bool:
    """Did a FINISHED reaper run the clean exit ordering itself?

    The one question ``amain`` has to answer after ``await stop.wait()``:
    whether the exit block below it — the ``exiting`` line, the turn journal's
    exit note, ``_deny_pending_gates`` and ``dispose`` — is owed or already
    done. It reads the reaper's own return value, because that is the only
    thing that separates the two normal returns: a reaper that woke to an
    already-set ``stop`` also finishes with no exception, and reading that as a
    completed exit is how the block got skipped.

    What the skip cost, measured on ``macos-latest`` and reproduced on this
    host: no exit note reached the turn journal, so its row kept
    ``exit_cause=''`` and the cell asserting
    ``signal_exit_token(row.exit_cause) == "SIGTERM"`` failed with
    ``'' == 'SIGTERM'`` (issue #1250: reported 10 occurrences over four days, all
    on ``macos-latest``) — the row was then closed by the teardown's own dispose
    instead, recording an aborted
    turn as ``completed``. The gate deny and the dispose were skipped with it;
    only ``aclose_remote`` still ran, which is why the process exited 0 and the
    boot record was withdrawn while none of the ordering had happened.

    ``cancelled()`` is tested BEFORE ``exception()`` deliberately:
    ``exception()`` RAISES ``CancelledError`` on a cancelled task rather than
    answering ``None``, so a reaper that is FINISHED *and* cancelled would make
    this function raise instead of answering. Nothing in the tree cancels the
    reaper but ``amain``'s own ``reaper.cancel()`` branch, and that branch never
    reaches this read — so the ordering is defence against a future caller, not
    a closed live escape. It is what makes the answer TOTAL, and that is the
    reason it cannot be simplified away: the moment something else cancels a
    finished reaper, the three-way answer below is the only one that still
    holds.
    """
    if not reaper.done() or reaper.cancelled():
        return False
    if reaper.exception() is not None:
        return False
    return reaper.result() is True


def _another_move_in_flight() -> "int | None":
    """The pid of ANOTHER live runtime inside its update window, or ``None``.

    THE FLEET-AWARE HALF OF THE STAGGER (2026-10-01, wave C). ``_refresh_for``
    spreads ONE runtime's exit with a random draw, which cannot serialise a
    FLEET: when a generation appears, sixteen runtimes draw from the same
    window and converge on "move now" — the wave that met the wave-C SIGTERM
    while the whole fleet sat latched. The registry is the existing namespace
    where a runtime already states what it is doing, and
    ``SessionRecord.updating`` is non-empty exactly while an update window is
    open (``RuntimeServer.note_updating`` writes it through in the same
    synchronous step ``begin_update`` takes the lock), so this gate needs no
    new file, lock or process that could leak: a candidate consults the
    population it is about to join and defers to its own next check while a
    sibling is mid-move. It is ADVISORY by construction — two runtimes that
    check in the same instant both proceed — and that is the intended weight:
    the worst it loses is one overlap, and it cannot wedge a move, because the
    state it reads is cleared by the mover's own completion, failure, or death
    (a stale pid is not ``live`` and does not hold the gate).

    READER MODE, and that is not decoration: ``reap=False`` leaves every file
    exactly where it is — this is a reader, and the sweep belongs to the
    callers that own the namespace. ``check_zombie=False`` keeps it fork-free
    (signal-0 liveness only), because this runs on a live fleet's own loop.

    A FAILED READ HOLDS NOBODY BACK: an unreadable registry answers ``None``
    ("no fleet evidence"), never an exception and never a phantom holder —
    the same fail-open direction ``_should_refresh``'s gates use, because a
    wrongly-deferred move leaves a runtime on a stale build for one more
    check, while a wrongly-taken one costs one overlap in an advisory.
    """
    try:
        # Late, like this module's other registry-adjacent imports: this file
        # is run as ``__main__`` and its import block is the child's boot path.
        from local_operator.paths import config_dir
        from local_operator.session.runtime import registry

        rows = registry.scan(config_dir(), reap=False, check_zombie=False)
    except Exception:  # noqa: BLE001 — a fleet read must never hold a move back
        logger.debug("could not read the session registry for the fleet gate", exc_info=True)
        return None
    me = os.getpid()
    for record, state in rows:
        if record.pid == me:
            continue
        if state == "live" and getattr(record, "updating", ""):
            return int(record.pid)
    return None


async def _refresh_for(
    newer: "BuildStamp",
    handle: object,
    runtime: object,
    stop: asyncio.Event,
    *,
    read: "_buildwatch.OffLoopBuildRead | None" = None,
) -> bool:
    """Announce and retire so the next engage runs ``newer``. True if exited.

    Three checks of the predicate, and each is load-bearing:

    1. Before the stagger (the caller's) — the cheap gate.
    2. After the stagger — work may have arrived while sixteen siblings
       spread their exits over ``BUILD_STAGGER_S``; a runtime that picked up
       a turn meanwhile keeps it and tries again next check.
    3. After the announce — ``announce_retiring`` is an await (it drains each
       viewer's writer), and a ``peer_message`` or ``prompt`` can open a turn
       in that gap. Same shape as ``RuntimeServer._retire_if_pristine``'s
       re-check after its ``stopping`` broadcast. A turn that starts between
       THIS re-check and ``_clean_exit`` is aborted by the dispose exactly as
       a ``stop`` op racing a turn is; the message is persisted and the
       sender's next engage runs the new build.

    ``retiring`` is announced AFTER the stagger, immediately before exit, so
    a viewer never waits on a runtime that is merely "about to" leave.

    THE UPDATE WINDOW (2026-09-19). An idle runtime leaving is exactly the
    runtime a person is typing into — the TUI has just told them it will switch
    to the new version when next idle — so this rung opens a window BEFORE the
    announce: ``SessionRecord.updating`` is published, the admission lock is
    taken, and every admission that arrives from then on is SPOOLED for the
    successor rather than refused (``serving.ServingSessionHandle.prompt``;
    ``types.UPDATING`` carries the incident). The window closes one of two ways:

    * the handover completes — the process exits, the marker stays, and the
      successor's boot consumes it into ``record.updated`` (``_refresh_for`` does
      NOT close the window on this arm, deliberately: an ``end_update`` before
      ``_clean_exit`` would clear the marker the successor needs);
    * the bound expires — ``UPDATE_LOCK_S`` with no heartbeat. The rung then
      ABANDONS the handover rather than waiting on it: the lock is released, the
      build this runtime loaded is KEPT, the failure is published with
      ``types.UPDATE_FAILED_CAUSE`` — the ONLY arm that publishes it, because a
      window that gave up has no departing commitment covering it, unlike the
      build drain's abandon (``_abandon_move``) — and the messages this window
      queued are drained back in and run HERE (``_abandon_update_window``). That
      last part is what makes the queue safe: a receipt for a successor that
      never comes would be the same broken promise, one layer down.

    The bound is on the window's OWN work, enforced by ``_await_live_window`` against the
    LOCK's dead-or-alive deadline rather than by a total-duration timeout — so a stalled
    viewer writer is the failure it holds, and a handover that keeps beating is not. The
    two legs are bounded on different terms for the reason that function's own docstring
    gives: the handover's awaits can beat, while the exit leg cannot.
    """
    boot: BuildStamp | None = getattr(runtime, "_boot_build", None)
    pair = _buildwatch.update_pair_text(boot.label() if boot is not None else "", newer.label())
    # THE PAIR IS NEVER EMPTY ONCE A WINDOW OPENS. ``""`` is the record's "no window"
    # sentinel and the admission gate both, so publishing it would open an invisible
    # window that queues nothing while the sender still got a receipt (agent review
    # round 1, NIT 2). A runtime whose own stamp is unreadable still moves to the
    # build on disk, and the copy says exactly that.
    pair = pair or UPDATE_UNNAMED_PAIR
    delay = random.uniform(0, _build_stagger_seconds())  # noqa: S311 — jitter, not security
    logger.info(
        "session runtime: build on disk is %s but this process loaded %s; idle, retiring in "
        "%.1fs so the next engage runs the new build",
        newer.label(),
        boot.label() if boot is not None else "<unknown>",
        delay,
    )
    try:
        await asyncio.wait_for(stop.wait(), timeout=delay)
        return False  # a stop landed during the stagger; its path owns the exit
    except asyncio.TimeoutError:
        pass
    # The reaper's own reader when it is the caller, so the one-in-flight bound
    # and the warn-once streak span its tick; a fresh one for direct callers.
    # A new non-optional name, because the closure below re-checks through it.
    build_read = read if read is not None else _buildwatch.OffLoopBuildRead("session runtime")
    if await _recheck_refresh(handle, boot, build_read) is None:
        logger.info("session runtime: work arrived during the refresh stagger; keeping")
        return False

    # THE FLEET GATE — the other half of the stagger, checked AFTER the work
    # re-check because a deferred move must still yield to work. The random
    # draw spreads ONE exit; this serialises the fleet's (see
    # ``_another_move_in_flight`` for the mechanism and its advisory limit).
    # Deferring here touches nothing — no window was opened, nothing was
    # announced — so the next check simply asks again.
    holder = _another_move_in_flight()
    if holder is not None:
        logger.info(
            "session runtime: another runtime (pid %d) is already inside its update "
            "window; keeping %s — the fleet moves one runtime at a time",
            holder,
            pair,
        )
        return False

    # THE WINDOW OPENS HERE — after the last cheap gate and BEFORE the announce,
    # which is the order ``process._begin_drain`` documents: a reader must learn
    # the runtime is moving before anything is deferred to its successor, or the
    # first queued receipt arrives under a notice that says nothing is happening.
    begin_update = getattr(handle, "begin_update", None)
    opened = False
    if callable(begin_update):
        opened = bool(begin_update(pair, "stale-build"))
        if not opened:
            # Either another rung already holds the window (its move owns this
            # rung's too) or this pair has already failed a window and the
            # automatic rung has stopped retrying it. Both answers are "keep
            # serving", and both are cheap: the next check asks again.
            logger.info("session runtime: not opening an update window for %s; keeping", pair)
            return False

    async def _announce_and_latch() -> bool:
        """The handover's awaits, so the window can be bounded around them.

        Returns False when work turned up and the runtime is therefore keeping:
        the caller closes the window on that arm too, because a window left open
        over a runtime that did not leave queues for nobody.
        """
        announce = getattr(runtime, "announce_retiring", None)
        if callable(announce):
            try:
                # The window's build pair reaches the frame through the RECORD
                # (``RuntimeServer._announce_retiring_on_loop``), which the window
                # published before this call — deliberately not as a keyword here:
                # a peer runtime, or a reduced host, whose ``announce_retiring``
                # predates the parameter would take a TypeError inside the guard
                # meant for a viewer's writer, and lose the announcement entirely.
                await cast(Callable[..., Awaitable[None]], announce)(
                    "stale-build", to=newer.label()
                )
            except Exception:  # noqa: BLE001 — a viewer that misses this goes cold the slow way
                logger.debug("retiring announcement failed", exc_info=True)
        if stop.is_set():
            return False
        # The final check is the LATCH, not another sample: a retirement that acted
        # on a sampled "idle" and then met a turn during the announce would abort
        # work it had just decided not to disturb. ``begin_retire`` commits the
        # runtime to leaving in one synchronous step, and from that instant the
        # admission paths refuse, so no turn can open between here and the dispose.
        begin_retire = getattr(handle, "begin_retire", None)
        if callable(begin_retire):
            if not begin_retire("runtime-retired", _build_pair(boot, newer)):
                logger.info("session runtime: work arrived while retiring was announced; keeping")
                return False
            _arm_held_job_result_handoff(handle)
        elif await _recheck_refresh(handle, boot, build_read) is None:
            # A handle without the latch (an older or reduced host, e.g. the tests'
            # stub handles): keep today's re-check rather than retiring unguarded.
            # Refusing AFTER announcing is safe for the same reason it is for
            # ``stopping``: ``retiring`` only latches the disconnect REASON in an
            # attach client, and does nothing unless the socket then closes.
            logger.info("session runtime: work arrived while retiring was announced; keeping")
            return False
        return True

    bound = _buildwatch.update_lock_seconds()
    pump = asyncio.ensure_future(
        _pump_update_heartbeat(handle, interval=_buildwatch.update_lock_heartbeat_seconds())
    )
    handover = asyncio.ensure_future(_announce_and_latch())
    # THE PUMP IS REAPED ON EVERY PATH, including the early returns below: it is a task
    # on this runtime's loop, and one left running beats a released lock for the life
    # of the process (``UpdateLock.heartbeat`` is a no-op with nothing held, so the
    # leak is silent — a timer per second, forever).
    try:
        try:
            latched = await _await_live_window(handover, handle, bound)
        except asyncio.TimeoutError:
            handover.cancel()
            # AWAITED, not merely cancelled (agent review round 2, NIT A). The old
            # ``asyncio.wait_for`` both cancelled and consumed the task; ``cancel()``
            # alone leaves anything raised on its way out — a collaborator's error
            # rather than the ``CancelledError`` — as an unretrieved task exception.
            await asyncio.gather(handover, return_exceptions=True)
            await _abandon_update_window(handle, runtime, pair, bound)
            return False

        if not latched:
            if opened:
                # TWO DIFFERENT FACTS RETURN False FROM THE HANDOVER, AND THEY NEED
                # OPPOSITE ANSWERS (agent review round 1, MAJOR 1). ``stop`` set means
                # this process is EXITING: the spool must be LEFT ALONE, because the
                # next boot's drain is the only reader that will deliver it, and
                # draining it here moved the owner's message into the queue of a dying
                # process (measured: the row is consumed from ``inbox.jsonl``,
                # ``dispose`` rejects the prompt, and the text then exists NOWHERE
                # while the receipt told the user the successor would run it).
                # Anything else means work arrived and the runtime is KEEPING — the one
                # case where the spool belongs back inside the runtime that stayed,
                # because it is the only writer that owes those messages a turn now.
                await _close_update_window(handle, drain_back=not stop.is_set())
            return False

        logger.info("session runtime: retiring for %s", newer.label())
        # THE EXIT LEG IS BOUNDED TOO (agent review round 1, MINOR 1). ``_clean_exit``
        # awaits the turn abort and every viewer's writer — the stage that measured at
        # MINUTES in the incident — and the window used to stay open, beating for
        # nobody, across all of it: admissions kept getting receipts for a successor
        # that had not been spawned yet, with no bound at all. So the pump outlives the
        # latch and the exit is raced against the bound; the exit itself is NEVER
        # cancelled (a dispose cut in half is worse than a slow one), and the window's
        # promise is what gets withdrawn instead. Its own docstring says why this leg
        # takes the total-duration form rather than the heartbeat's.
        exit_task = asyncio.ensure_future(
            _clean_exit(
                handle,
                runtime,
                reason="retiring for " + newer.label(),
                # THE WHY-NOW, composed once here from the pair this path is
                # acting on (``_build_pair``) and carried into the durable
                # record: a retirement that says only "retiring for 0.85.0"
                # leaves the reader unable to tell a moved install from a
                # deleted tree, and this path knew which at the latch.
                detail=_build_pair(boot, newer),
            )
        )
        try:
            await _await_live_window(exit_task, handle, bound, heartbeated=False)
        except asyncio.TimeoutError:
            await _retract_update_window(handle, pair, bound)
            await exit_task
    finally:
        pump.cancel()
    stop.set()
    return True


#: How often the handover is re-examined for liveness. Well under
#: ``UPDATE_LOCK_HEARTBEAT_S`` (1 s), so a window that has stopped beating is
#: noticed at the bound rather than a poll later; each pass is one ``asyncio.wait``
#: on the loop, so the cost of a 5 s window is on the order of a hundred turns.
_UPDATE_WINDOW_POLL_S = 0.05


async def _await_live_window(
    task: "asyncio.Future[Any]", handle: object, bound: float, *, heartbeated: bool = True
) -> bool:
    """Wait for a handover step while the window keeps proving it is ALIVE.

    THE BOUND IS THE HEARTBEAT'S, and that is the difference this function exists
    for (agent review round 1, MINOR 2). The previous shape was
    ``asyncio.wait_for(coro, timeout=UPDATE_LOCK_S)`` — a TOTAL-DURATION bound, so
    the lock's expiry, its beats and ``update_lock_remaining`` decided nothing: the
    reviewer removed the pump entirely and all 29 cells stayed green, because the
    timeout was not the mechanism being described. Here the deadline moves only when
    a beat arrives, so:

    * a handover that keeps beating may take as long as it needs (a slow-but-live
      announce is not a failure, and bounding it in total was the wrong promise);
    * a handover whose beats STOP — a blocked event loop, the one way a cooperating
      holder can silently die — expires at ``UPDATE_LOCK_S`` after the last beat;
    * deleting the pump now changes behaviour, which is what makes it load-bearing
      or wrong rather than decorative.

    ``heartbeated=False`` IS THE EXIT LEG, and the flag is not a convenience: the
    handover's awaits are the ones a beat can speak for, while ``_clean_exit`` is a
    DISPOSE, which has no progress to report and no collaborator that beats for it.
    So that leg gets the total-duration bound — 5 s from the commit to the process
    being gone — because "is it still making progress" has no honest answer there,
    and the failure it bounds is the real one: a successor that has not been spawned
    inside the bound is not one an admission may be told is coming (agent review
    round 1, MINOR 1). The pump still runs across it, so the record's ``updating``
    keeps being proven live for the surfaces reading it.

    RAISES ``asyncio.TimeoutError``. The caller owns the task; a hostile peer that
    never returns its writer is what the bound is for, so the caller cancels it.

    A HANDLE WITHOUT THE LOCK still gets a bound: the total-duration deadline is kept
    for the reduced hosts (the tests' stub handles, an older host wiring this rung to
    a handle that predates the window), because "bounded" must not depend on a
    method being there.
    """
    probed = getattr(handle, "update_lock_remaining", None)
    # AND THE LOCK HAS TO BE HELD, not merely readable (agent review round 2, R2-2).
    # The reader returns ``0.0`` when nothing is held, so gating on "the method is
    # there" handed a half-wired host — one that exposes the reader but never acquired
    # — a ZERO-second bound: immediate expiry, ``_abandon_update_window``, and an
    # ``update failed`` row for a window that never opened. The window string is the
    # second half of the question and the honest one: ``updating`` is non-empty exactly
    # while a window is open (``serving.ServingSessionHandle``), so a handle that says
    # nothing about a window gets the total-duration bound this function also
    # implements rather than a bound of zero.
    held = bool(getattr(handle, "updating", ""))
    remaining = (
        cast(Callable[[], float], probed) if heartbeated and held and callable(probed) else None
    )
    deadline = None if remaining is not None else time.monotonic() + bound
    # A shortened bound in a test must still be noticed promptly, so the poll
    # follows it down; the shipped pair (5 s / 1 s) leaves this at its constant.
    poll = max(0.001, min(_UPDATE_WINDOW_POLL_S, bound / 4))
    while True:
        done, _ = await asyncio.wait({task}, timeout=poll)
        if done:
            return bool(task.result())
        if remaining is not None:
            if remaining() <= 0:
                raise asyncio.TimeoutError
        elif deadline is not None and time.monotonic() >= deadline:
            raise asyncio.TimeoutError


async def _pump_update_heartbeat(handle: object, *, interval: float) -> None:
    """Beat an open update window while the handover runs. Never raises.

    A TASK RATHER THAN A BEAT BEFORE EACH AWAIT, and the reason is the awaits'
    shape rather than taste: the window's long await is inside
    ``RuntimeServer.announce_retiring``, which drains one writer per attached
    viewer — a count this rung cannot see and would have to guess at to place
    beats between. The pump is driven by the event loop's own turns, so if the
    loop is BLOCKED the beats stop, the deadline passes, and the bound fires.
    That is the intended failure mode: a loop that cannot turn is a runtime a
    front end must stop waiting on.
    """
    beat = getattr(handle, "heartbeat_update", None)
    if not callable(beat):
        return
    try:
        while True:
            await asyncio.sleep(interval)
            beat()
    except asyncio.CancelledError:
        # The window closed; a cancelled pump is the normal exit. Returning (as
        # opposed to re-raising) keeps the caller's ``cancel()`` from surfacing
        # as a task exception nobody awaits.
        return


async def _keep_loaded_build(
    handle: object, runtime: object, pair: str, bound: float, *, publish_failure: bool = True
) -> None:
    """The half every arm that KEEPS the build this runtime loaded has in common.

    Two steps, and the SECOND is the same wherever a handover gives up: the messages the
    departure queued come back IN — they run here, on the build the operator still has,
    rather than leaving a receipt for a successor that is not coming. The FIRST step, the
    PUBLICATION of a failure (on the record and as an incident row carrying
    ``types.UPDATE_FAILED_CAUSE``), is conditional, and ``publish_failure`` is the switch.

    WHY IT IS CONDITIONAL AT ALL (operator ask, 2026-10-15; this supersedes the earlier
    reading that both give-up arms publish). The two callers are NOT two shapes of one
    decision, which the first cut of this function assumed:

    * the update WINDOW (:func:`_abandon_update_window`) has NOTHING covering its
      departure. It gave up on a handover and left the runtime idle on the build it
      loaded, so the failure is real and reportable, and it calls this with the default;
    * the build DRAIN (:func:`_abandon_move`) KEEPS its commitment: the drain object
      stays latched, the record deliberately keeps ``LEAVING_FOR_BUILD``, and the
      departure is retried every tick and lands at the first idle instant. Nothing
      failed — the runtime is healthy and still on its way to the newer build — so a
      published failure is a FALSE ALARM, which is what busy runtimes showed (11
      sessions, 2026-10-15: an error-like notice for a session that was working and
      would switch builds when its turn ended). It calls this with ``publish_failure=
      False``; the ``leaving`` phrase the record already carries is the true, neutral
      story, and no reader needs a second token that contradicts it.

    PUBLISH FIRST, AND THAT ORDER IS THE REPAIR RATHER THAN A TIDY (QA round 1, Q-2), on
    every call that publishes. The re-admission can run the spooled owner prompts — real
    turns, measured at 27-37 s — and the reaper may find the work done ONE TICK after it
    lands (``REAP_CHECK_S``), at which point this runtime exits and the record is
    withdrawn with it. Published second, the failure was therefore observable on the fleet
    row for as little as a second, or not at all, which is the operator's requirement
    failing in exactly the state it was written for. The two steps touch DISJOINT state —
    one delivers the inbox, the other writes the record and an incident row — so neither
    can read the other's output, no invariant is ordered by it, and the publish is
    strictly more reliable here: it no longer depends on the drain returning at all
    (:func:`_drain_inbox_into` is best-effort per row and swallows its own failures, but
    nothing about that should be able to take the record's account down with it).

    FACTORED OUT rather than written twice because the re-admission half is genuinely
    common — the publish is what is not, and a second copy of the re-admission is how the
    two arms would drift apart on what they give back to the session they keep.

    The runtime is never killed here. That is the whole contract of this module's
    give-up arms: a failed update leaves a working session on the build it loaded.
    """
    if publish_failure:
        note = getattr(runtime, "note_update_failed", None)
        if callable(note):
            try:
                await cast("Callable[..., Awaitable[None]]", note)(pair, bound)
            except Exception:  # noqa: BLE001 — an unpublished failure is not a reason to die
                logger.warning("could not publish the failed update", exc_info=True)
    await _drain_inbox_into(handle)
    await _reconcile_owed_asks(handle)


async def _reconcile_owed_asks(handle: object) -> None:
    """Deliver what the ask log owes, at runtime boot (design §2.2/§2.3).

    Called BESIDE :func:`_drain_inbox_into` at every boot that materialises a
    session, because it answers the same class of question: something happened
    while nothing was running. A queued ask can have been answered (or its
    deadline can have passed) with no runtime alive, and the durability the
    whole feature is built on is only real if a runtime that boots for ANY
    reason delivers it — which is also why no errand carries a payload.

    Best-effort, like the drain: a reconcile that faults must not stop a runtime
    from starting, and the next boot boundary (or the queue's own timer) retries.
    """
    session = getattr(handle, "_session", None)
    reconcile = getattr(session, "reconcile_asks", None)
    if not callable(reconcile):
        return
    try:
        # ``load_time=True`` because THIS is the reopen: it is the one caller that
        # arms the "lapsed while the session was stopped" annotation, and the
        # design scopes that sentence to the load-time reconcile (review round 2,
        # M1) — the deadline tick, the wake fire and every turn start run against
        # a session that is up, so a deadline lapsing there did not lapse while
        # anything was stopped.
        result = reconcile(load_time=True)
        if inspect.isawaitable(result):
            await result
    except Exception:  # noqa: BLE001 — a boot must not fail on a delivery
        logger.warning("ask: boot reconcile failed", exc_info=True)


async def _admit_bridge_host(handle: object) -> None:
    """Best-effort BOUNDARY admission for the bridge runtime (S1, §5.1).

    Called beside the boot drain/reconcile — a materialisation boundary, never a
    poll: there is no timer, no backoff loop and no process-life retry here, and
    the admission function itself is single-flight and returns immediately when
    the feature is off or native authority is missing (no runtime was built
    then — zero traffic). A failure must not stop a runtime from starting; the
    next boundary (or an op-edge, which refuses typed and schedules the same
    read) carries on.
    """
    session = getattr(handle, "_session", None)
    runtime = getattr(session, "bridge_runtime", None)
    if runtime is None:
        return
    try:
        from local_operator.team_bridge.host import admit_bridge_runtime

        await admit_bridge_runtime(runtime)
    except Exception:  # noqa: BLE001 — a boot must not fail on an admission read
        logger.warning("bridge: boot admission failed", exc_info=True)


async def _abandon_update_window(handle: object, runtime: object, pair: str, bound: float) -> None:
    """The bound expired: keep the build this runtime loaded, and say so.

    ORDER, and each step is one of the operator's requirements:

    1. the window CLOSES — the lock is released and the record's ``updating`` is
       cleared, so no admission is queued against a handover that is not coming
       and no surface keeps reading "updating";
    2. the handle REMEMBERS the pair, so the automatic rung does not re-open the
       same window on its next check and burn the bound again forever;
    3. the failure is PUBLISHED, on the record and as an incident row carrying
       ``types.UPDATE_FAILED_CAUSE``, which is what makes it reportable instead
       of silent (the operator's "so that it can be reported as an issue") —
       BEFORE the queued messages come back in, for the reason
       :func:`_keep_loaded_build` states: the re-admission can run real turns,
       and a runtime that exits a tick after it lands would take the record's
       account of the failure with it. THIS ARM IS THE ONLY PUBLISHER OF THAT
       TOKEN (operator ask, 2026-10-15): the build drain's abandon keeps its
       departing commitment, so it is a deferral rather than a failure, and it
       calls :func:`_keep_loaded_build` with ``publish_failure=False``;
    4. the messages the window QUEUED are drained back IN, so they run here, on
       the build the operator still has — the alternative is a receipt for a
       successor that never boots.

    The runtime is never killed here — that is the whole contract. A failed
    update leaves a working session on the build it loaded.
    """
    logger.warning(
        "session runtime: the update window for %s held no heartbeat for %.1fs "
        "(bound %.1fs); abandoning the handover and keeping %s",
        pair or "the build on disk",
        bound,
        bound,
        _loaded_build_label(runtime),
    )
    end = getattr(handle, "end_update", None)
    if callable(end):
        end()
    remember = getattr(handle, "note_update_failed", None)
    if callable(remember):
        remember(pair, bound)
    await _keep_loaded_build(handle, runtime, pair, bound)


async def _close_update_window(handle: object, *, drain_back: bool) -> None:
    """Close an open window whose runtime is KEEPING, and optionally re-admit its spool.

    The benign twin of :func:`_abandon_update_window`: work arrived, so the
    handover is not happening. Nothing is published — a window that closed
    because the runtime stayed is not a failure — and the marker goes, so a
    successor booting much later does not report an applied update that never
    happened (nor one that was abandoned when a stop landed).

    ``drain_back`` IS THE STOP ARM'S WHOLE POINT (agent review round 1, MAJOR 1).
    The spool belongs back inside the runtime that stayed, because it is the only
    writer that owes those messages a turn; on the arm where the process is
    EXITING, draining it here destroys the message — the row leaves the inbox for a
    queue that ``dispose`` then rejects — while the receipt the sender holds says
    the next runtime will run it. So the caller decides, from ``stop``, and the
    default is deliberately not a default: a caller that has not thought about
    which arm it is in cannot call this at all.
    """
    end = getattr(handle, "end_update", None)
    if callable(end) and not end():
        return
    if drain_back:
        await _drain_inbox_into(handle)
        await _reconcile_owed_asks(handle)


async def _retract_update_window(handle: object, pair: str, bound: float) -> None:
    """Stop ADVERTISING the window without calling the update failed.

    The exit leg's expiry (agent review round 1, MINOR 1): the handover is already
    applied and this process is going, so there is no failure to report and no
    spool to move — what changes is that new admissions stop being answered with a
    receipt. They are REFUSED instead, with the latch's own sentence and the draft
    back in the composer, which is the honest answer once no successor can be
    promised inside the bound.

    The spool is left exactly where it is: a ``SOURCE_USER`` row the window queued
    is delivered by the next boot's drain, which is the same guarantee the success
    arm gives.

    AND SO IS THE MARKER, WHICH IS THE ONE THING THIS ARM MUST NOT DO (agent review
    round 2, R2-1). ``begin_retire`` latched and ``_clean_exit`` completed, so the move
    genuinely happened: the successor boots the new build and the record owes the
    ``updated`` fact — the operator's own requirement, that the update be indicated as
    DONE. Clearing the marker here deleted that fact for exactly the case the incident
    measured at minutes (a dispose that outran its bound), and it is what separates this
    arm from the other two: on the STOP arm the move never happened (the next boot owes
    the operator their message, not an ``updated`` fact) and on the ABANDON arm the
    runtime kept the build it loaded. Both of those clear it, through ``end_update``'s
    default; this arm passes ``keep_marker=True``.
    """
    logger.warning(
        "session runtime: the update window for %s held no heartbeat for %.1fs (bound %.1fs) "
        "while this runtime was exiting; no longer advertising the move (new messages are "
        "refused until the successor is up)",
        pair,
        bound,
        bound,
    )
    end = getattr(handle, "end_update", None)
    if callable(end):
        end(keep_marker=True)


def _loaded_build_label(runtime: object) -> str:
    """The build label this runtime loaded, for the bound's log line. ``<unknown>``
    when the stamp is unreadable — the same fallback ``_refresh_for`` logs with, and
    the only honest answer for a process that cannot name its own install."""
    boot = getattr(runtime, "_boot_build", None)
    label = getattr(boot, "label", None)
    return str(label()) if callable(label) else "<unknown>"


def _session_dir_of(handle: object) -> "Path | None":
    """The session directory this handle serves, or ``None`` for a bare handle.

    The same two-hop read ``serving.ServingSessionHandle._session_directory``
    makes, duplicated here rather than reached through the handle because this
    runs at BOOT, before the handle is guaranteed to be the production one — and
    the marker's consumption must not depend on which handle a host built.
    """
    session = getattr(handle, "_session", None)
    transcript = getattr(session, "transcript", None) or getattr(session, "_transcript", None)
    directory = getattr(transcript, "directory", None)
    return directory if isinstance(directory, Path) else None


def _consume_update_marker(handle: object) -> str:
    """Read the handover marker and tell the handle an update APPLIED. ``""`` if none.

    The successor's half of the window, and the only place the "it worked" fact
    can be established: the predecessor is gone, and its record with it. Called
    from ``amain`` right after the inbox drain — the drain is what makes good on
    the queued messages, so the fact and the delivery are reported together, and
    a reader that saw "updated" before the messages ran would be reading a
    promise rather than a result.

    ONE-SHOT: the marker is cleared here, so a runtime that boots twice (a crash
    after the drain, before the socket) reports the update once. A marker that
    could not be cleared is corrected on the next boot rather than double-counted.
    """
    directory = _session_dir_of(handle)
    if directory is None:
        return ""
    from local_operator.session.runtime.inbox import (
        clear_update_window,
        read_update_window,
    )

    pair = read_update_window(directory)
    if not pair:
        return ""
    clear_update_window(directory)
    note = getattr(handle, "note_applied_update", None)
    if callable(note):
        note(pair)
    else:  # a reduced host: the fact lands on the attribute the record reads
        setattr(handle, "applied_update", pair)
    logger.info("session runtime: an update applied at boot (%s)", pair)
    return pair


@dataclass
class _Drain:
    """A departure already committed to, waiting only on this runtime's work.

    ``stagger_until`` is drawn ONCE, when the drain begins, and is the same
    ``BUILD_STAGGER_S`` slice :func:`_refresh_for` sleeps: sixteen runtimes that
    all become idle on one tick must not spawn sixteen successors together.
    Drawn at the START rather than at the exit, because the drain's exit is
    reached from a busy state by construction — the runtime was declining a
    build precisely because it had work — so the wait it implies has usually
    elapsed by the time the work is done, and a runtime that becomes idle
    immediately waits it out. Either way the exits are spread.
    """

    detail: str
    to: str
    reason: str
    stagger_until: float
    #: The reasons half of ``detail``, kept so the EXIT can render its own
    #: parenthetical (:func:`_drain_detail_at_exit`) without parsing the latch's
    #: string back apart: the phrases are the latch's facts and outlive it, the
    #: build pair in ``detail`` does not.
    reasons: "tuple[str, ...]" = ()
    #: The stamp this process booted from, so the exit can ask the disk what it
    #: has moved to SINCE — the pair the reason is allowed to assert. ``None``
    #: is a process that never had a comparable stamp, which asserts no pair.
    boot: "BuildStamp | None" = None
    #: The token this departure latches and names itself with at the exit. Two
    #: values, because the two triggers make different claims: ``runtime-retired``
    #: is the build vocabulary every viewer-driven retirement already carried
    #: ("this process left so the next engage runs the new build"), while a
    #: termination signal makes no claim about the build at all and says
    #: ``runtime-shutdown`` — the same token the dispose rung would have written
    #: had the signal been fatal on arrival, so a cut turn is classified
    #: identically whether the drain expired or never ran.
    cause: str = "runtime-retired"
    #: The progress clock (:class:`_DrainProgress`), created on the drain's FIRST
    #: tick rather than here, and the difference is not cosmetic: this dataclass is
    #: built by :func:`_commit_to_leaving`, whose callers have just announced a
    #: departure and know nothing about the work, while the tick is the one place
    #: that can observe it. A drain that never ticks never needs a clock, and the
    #: first tick is within ``REAP_CHECK_S`` of the latch.
    progress: "_DrainProgress | None" = None
    #: The tree this process loaded is gone, so there is no build to go back to:
    #: the drain ends in an exit (:func:`_leave_gone_install`), never in
    #: :func:`_abandon_move`.
    files_gone: bool = False
    #: Whether the latched-drain path has already said the successor install is
    #: missing (:func:`_drain_for`). One line per loss, not one per tick: the
    #: reaper's own ``stranded`` line only covers the pre-latch path.
    stranded_logged: bool = False


def _transcript_footprint(transcript: object) -> "tuple[Any, ...]":
    """The newest durable row of each transcript kind, or ``()`` unreadable.

    THE TURN'S DURABLE FOOTPRINT. The writer is the step's own pairing boundary:
    ``Transcript.append_messages`` commits the assistant message and every tool
    result of one step together, so a turn that is stepping moves this — and a
    step that has not finished yet does not, which is the whole of the bound's
    residual (see :func:`_work_motion`). Read through ``latest_entry``, which is
    O(1) per kind and says so ("without copying history") — this runs on every
    reaper tick, and ``entries()`` would copy the whole transcript four times a
    second. A compaction or prune row counts too: both REWRITE history, and both
    are work the runtime did.

    ``_note_turn_boundary`` is NOT this signal and used to be named here; it
    writes the TURN JOURNAL's ``last_boundary`` (``serving.py``), which is
    evidence for a successor about which step completed, de-duplicated by tool
    name — not a transcript row and not a movement marker (agent review round 1,
    R7).

    The kind constants are imported HERE rather than at module scope because this
    module is RUN as ``__main__`` and its import block is the child's boot path —
    the reason ``_drain_inbox_into`` imports its own the same way.
    """
    latest = getattr(transcript, "latest_entry", None)
    if not callable(latest):
        return ()
    from local_operator.session.transcript import (
        ENTRY_COMPACTION,
        ENTRY_CUSTOM,
        ENTRY_MESSAGE,
    )

    newest: list[Any] = []
    for kind in (ENTRY_MESSAGE, ENTRY_COMPACTION, ENTRY_CUSTOM):
        try:
            entry = latest(kind)
        except Exception:  # noqa: BLE001 — unreadable state is not movement
            entry = None
        newest.append((kind, getattr(entry, "id", ""), getattr(entry, "ts", 0.0)))
    return tuple(newest)


def _job_footprint(session: object) -> "tuple[Any, ...]":
    """Every job row as ``(id, status, output_seq, progress)``, or ``()``.

    FOUR FACTS PER ROW, because between them they are the only way a JOB that is
    genuinely working can be told from one that has stopped, and the difference is
    the whole finding (agent review round 1, R1):

    * ``id``/``status`` — a job settling, a queued job admitted, a subagent lane
      opening or closing. This is also where "the subagent count changed" is
      read, and it is read as ROWS rather than through ``running_subagents()``
      because that predicate is a count derived from these same rows: one lane
      finishing as another starts is invisible to a count and visible here. Sorted,
      so a reordered table is not read as movement.
    * ``output_seq`` — the LIVE OUTPUT OFFSET ``AsyncJobManager.append_output``
      keeps (``harness/jobs.py``: "counts every char ever appended and never
      rewinds"). This is the one field that separates a background job that is
      PRINTING (a build, a test run, a mirrored bash child) from one whose child is
      alive at 0.1% CPU and silent — the shape that was force-cut before this
      signal existed.
    * ``progress`` — the child relay's activity string for a lane
      (``report_progress`` -> ``latest_details["progress"]``): coarser than a step
      boundary, but written only when the lane's own event stream moves
      (``harness/subagent.py``), so it separates a lane that is THINKING or
      RESPONDING from one parked inside a tool.

    A DEAD CHILD CANNOT ADVANCE ANY OF THESE, which is what keeps them honest as
    motion rather than noise: ``append_output`` is called from a pipe reader that
    ends when its pipes close (and once, at backgrounding, to seed what the
    foreground phase already collected), ``latest_details`` is written by the
    child's own relay, and a settled row's status does not move again. A child that
    dies leaves all three frozen, so the clock keeps running toward the bound —
    which is the failure mode anyway, and the one that must not be silent.

    ``is_busy`` already builds this list on the same tick, so the cost is one list
    comprehension over a table that is small by construction (capacity is capped),
    and a manager that cannot list is not movement.
    """
    manager = getattr(session, "jobs", None)
    listing = getattr(manager, "list", None)
    if not callable(listing):
        return ()
    try:
        rows = cast("list[Any]", listing())
    except Exception:  # noqa: BLE001 — unreadable state is not movement
        return ()
    footprint: list[Any] = []
    for job in rows:
        details = getattr(job, "latest_details", None)
        progress = details.get("progress", "") if isinstance(details, dict) else ""
        footprint.append(
            (
                str(getattr(job, "id", "")),
                str(getattr(job, "status", "")),
                int(getattr(job, "output_seq", 0) or 0),
                str(progress),
            )
        )
    return tuple(sorted(footprint))


def _spool_footprint(transcript: object) -> int:
    """How much the successor's spool holds, in bytes; ``-1`` when there is none.

    WHAT IT PROVES, and what it does not: a spool row is written by the drain's
    OWN delivery path when a peer message or a fired wake arrives, so a change
    here means work reached this runtime and was preserved for its successor —
    not that the turn in flight advanced. That is why it is the one field an
    OUTSIDE actor can move, and it is stated rather than hidden: a peer that keeps
    sending extends the bound by another window each time. It belongs in the
    clock anyway, because the reading it replaces — "the work is stalled, so the
    messages queueing behind it are irrelevant" — would cut a session whose
    successor is being kept fed, and because the write is the drain's own hop
    rather than any timer's tick.

    Size rather than rows: it is one ``stat`` against a file the drain appends to
    (``inbox.append_inbox`` opens with ``O_APPEND``), and a reader that counted
    rows would have to parse the file on every tick.
    """
    directory = getattr(transcript, "directory", None)
    if directory is None:
        return -1
    from local_operator.session.runtime.inbox import inbox_path

    try:
        return inbox_path(Path(directory)).stat().st_size
    except OSError:
        return -1


def _work_motion(handle: object) -> "tuple[Any, ...]":
    """Every observable sign that the work a drain is holding for has MOVED.

    MOTION, NOT WORK — and the distinction is where this mechanism is honest and
    where it is blind (agent review round 1, R1). What this tuple can read is what
    REACHES this process: a step's committed rows, a lane's roster movement, a
    job's own live output and activity, a spool write. A step that is running but
    reports nothing — a foreground tool call, whose result (and therefore whose
    transcript row) lands only when it returns, and which mirrors nothing into a
    job row unless it was backgrounded — is invisible here for its whole duration.
    The runtime cannot tell that step from a hung one, so the clock it feeds says
    "no movement reported", and the phrase it publishes says exactly that rather
    than asserting a cause (``types.LEAVING_FOR_BUILD``'s history is the same shape of
    claim, and the overdue phrase it used to publish is no longer sent by any arm —
    see ``process._abandon_move``).

    NOT A LIVENESS PROBE EITHER. The record heartbeat, the reaper's own tick, a
    viewer's repaint and ``is_streaming`` all keep reporting for a session whose
    work has stopped — the incident's runtime answered ``busy`` and ``live`` for
    two hours while three subagent lanes sat behind a bash child that had not
    printed anything in 23 minutes. A field belongs in this tuple only if
    something OTHER than a clock changes it, only if a change means the work
    advanced, and only if a DEAD child cannot produce it (see
    :func:`_job_footprint` for the three job fields against that bar). Five are
    read:

    * the transcript's newest row per kind — the turn's durable footprint;
    * the subagent ROSTER GENERATION — the one LANE-level signal that reaches the
      parent: a lane's every completed assistant message, model change and
      lifecycle event bumps it (``Session._schedule_subagent_persist``, driven by
      the child relay in ``harness.subagent``), so a lane that is STEPPING keeps
      this moving while its parent's own transcript stays frozen for the whole
      lane. Read as a private attribute because there is no public seam for it,
      and because the durable rendering of the same fact (the roster sidecar) is
      a COALESCED, threaded write whose latency belongs to its own writer rather
      than to the work — the failure mode is the same one ``_idle_for_refresh``
      documents for a sampled predicate, on a signal that has a cheaper exact
      source in this very process;
    * the job rows, as ``(id, status, output_seq, progress)`` per row — a job that
      is PRINTING, or whose lane is stepping, is a job that is moving;
    * the spool, as the inbox file's own size (:func:`_spool_footprint`).

    UNREADABLE STATE IS NOT MOVEMENT: a probe that raises contributes a constant
    and the clock keeps running. The direction is deliberate, and it is the
    OPPOSITE of the fail-closed rule the residency predicates use — those answer
    "may I destroy this work?" and must say no when unsure, while this tuple only
    decides when to stop waiting for a session whose own work cannot tell anyone
    it is alive, which is the case the bound exists for.
    """
    session = getattr(handle, "_session", None)
    transcript = getattr(session, "transcript", None)
    return (
        _transcript_footprint(transcript),
        getattr(session, "_subagent_roster_generation", None),
        _job_footprint(session),
        _spool_footprint(transcript),
    )


@dataclass
class _DrainProgress:
    """Has the work a drain is holding for moved lately? ``_drain_for``'s clock.

    ``moved_at`` is the instant of the last observation that DIFFERED from the
    one before it, and it is what :data:`types.BUILD_DRAIN_PROGRESS_S` is
    measured against. Nothing here is advanced by the caller's own cadence, and
    that is what makes this a bound on the WORK rather than a second timeout: a
    runtime whose turn is stepping, whose lane is reporting, whose jobs are
    settling or whose spool is filling keeps pushing ``moved_at`` forward, so a hold
    that is moving is never cut BY THIS CLOCK, however long it runs — the hold has a
    second clock (``latched_at``, below) and that one is not moved by the work.

    ``abandoned`` is the drain's own record that its hold was ended by the bound —
    the runtime kept the build it loaded rather than being cut — and it is also the
    guard that keeps the give-up from running twice.

    ``latched_at`` is the instant this clock was opened, i.e. the drain's first
    tick, and it is deliberately NOT the movement clock: it advances only when the
    drain object is new, so it measures the HOLD while ``moved_at`` measures the
    work. It feeds :data:`types.BUILD_DRAIN_DWELL_S`, the bound that exists
    precisely because the movement clock can be pushed forward forever by a lane
    that keeps stepping (see that constant for the measurement). The first tick is
    used rather than the latch's own instant because the reaper is what owns the
    latch-to-tick gap (``REAP_CHECK_S``, quarter-second), and taking the clock the
    runtime actually reads keeps every assertion in the suite on one number instead
    of two that differ by up to a tick.
    """

    motion: "tuple[Any, ...]" = ()
    moved_at: float = 0.0
    abandoned: bool = False
    latched_at: float = 0.0

    @classmethod
    def started(cls, handle: object, at: float) -> "_DrainProgress":
        """Open the clock on the drain's first tick, already sampled."""
        return cls(motion=_work_motion(handle), moved_at=at, latched_at=at)

    def sample(self, handle: object, at: float) -> bool:
        """One observation. True when the work moved since the last one."""
        motion = _work_motion(handle)
        if motion == self.motion:
            return False
        self.motion = motion
        self.moved_at = at
        return True

    def stalled_s(self, at: float) -> float:
        """How long this drain's work has shown no movement, in seconds."""
        return at - self.moved_at

    def dwell_s(self, at: float) -> float:
        """How long this drain has been HELD, in seconds, movement or not.

        The other half of the pair, and the one the movement clock cannot answer:
        ``stalled_s`` is reset by anything the work reports, so a hold that keeps
        reporting is unbounded by it (``types.BUILD_DRAIN_DWELL_S``).
        """
        return at - self.latched_at


class _SignalDrainBound:
    """When a signalled runtime should stop waiting and dispose: SILENCE, not the clock.

    THE FIX (wave C, 2026-10-01). ``_drain_for_signal`` used to bound its wait
    by WALL CLOCK — ``deadline = monotonic() + SIGNAL_DRAIN_S``, expiry ->
    dispose — so a signal that arrived at a busy, unattached runtime cut the
    turn at the bound whenever the turn was longer than it: on wave C an
    install-adjacent SIGTERM cost nine fleet sessions their open turns, and the
    ~120 s gap between the signal and the ``disposed`` rows IS this bound. The
    bound's job is to keep a WEDGED runtime killable, not to cap honest work,
    so it is now progress-gated the way ``_await_live_window`` gates the build
    handover on the lock's heartbeat, and the way ``stall_watchdog`` gates its
    own bound — its progress leg "restarts the progress clock each time" a
    sample answers in flight, so a step OPEN at every sample is an ABSTENTION
    rather than a fire. The same rule, here:

    * PROGRESS is either movement the work reports (:func:`_work_motion` — the
      same footprint :class:`_DrainProgress` measures) or an EXECUTING STEP
      (:func:`_step_in_flight` — a tool batch, a compaction, a child lane's
      provider request). Either one restarts the clock.
    * A turn that keeps reporting either is NEVER cut by the bound, however
      long it runs; it leaves at its turn boundary. THE RESIDUAL IS A BLIND
      SPOT, stated rather than implied: the parent's own provider request is
      INVISIBLE to both probes, streamed or not — ``_step_in_flight``'s stream
      counter is CHILD-only (see its docstring), and none of ``_work_motion``'s
      four components move while a parent call is the only activity (transcript
      rows land at step boundaries) — so a signalled turn whose only activity
      is the parent's own provider call reports neither movement nor an
      executing step, is indistinguishable from a stall for the whole bound,
      and is reaped. That is the same blind spot ``_work_motion`` documents;
      it is named here so the next reader can widen the probes rather than
      discover it.
    * ONLY SILENCE AND IDLENESS TOGETHER REAP: no movement AND no step for
      ``SIGNAL_DRAIN_S`` disposes, byte for byte the old exit.
    * WHAT STILL KILLS A WEDGED-BUT-BEATING RUNTIME IS SIGKILL — the
      unrefusable stop every path already documents (``_on_signal``, the kill
      ladder) — and the stall watchdog keeps writing its evidence. There is
      deliberately NO second wall-clock ceiling for a progressing turn: it
      cannot tell "still working" from "never settles" (measured honest turns
      run 2h42m), and a ceiling that cannot tell the two apart would cut
      exactly the turns this drain exists to save.
    * OBSERVABLE, NOT SILENT: a hold with no MOVEMENT for a whole bound while
      a step is in flight returns :attr:`SPARE` once per bound's worth of
      silence, so a runtime that looks idle but is spared is a WARNING line in
      its own log rather than only an absence.

    A REDUCED HOST KEEPS THE OLD DEADLINE. A handle with no readable session
    (the tests' stubs, an older host) cannot answer either probe, and "bounded"
    must not depend on a seam being present — the same fallback
    ``_await_live_window`` keeps for a handle without the update lock. Such a
    handle gets the total-duration deadline, byte for byte the old behaviour.
    """

    #: What :meth:`sample` can answer.
    WAIT = ""
    REAP = "reap"
    SPARE = "spare"

    def __init__(self, handle: object, at: float) -> None:
        #: Whether the progress seam is readable at all; ``False`` keeps the
        #: deadline instead (see the docstring's reduced-host paragraph).
        self.gated = getattr(handle, "_session", None) is not None
        self.motion: "tuple[Any, ...]" = _work_motion(handle)
        #: Last instant of PROGRESS (movement OR a step in flight): the reap
        #: clock runs from here.
        self.progress_at = at
        #: Last instant of MOVEMENT alone, kept apart from ``progress_at`` for
        #: the observability line only: it is what makes "no movement for N
        #: seconds, held open only by a step" sayable.
        self.motion_at = at
        self.deadline = at + SIGNAL_DRAIN_S
        #: The no-movement age at which the next :attr:`SPARE` line is due.
        self.note_span = SIGNAL_DRAIN_S

    def sample(self, handle: object, at: float) -> str:
        """One tick: :attr:`WAIT`, :attr:`REAP` (dispose), or :attr:`SPARE` (say so).

        ORDER IS THE MECHANISM: movement is asked first (the cheaper read, and
        the clock the build drain also uses), the step second, and the reap is
        only reachable when BOTH answered empty at this tick and have answered
        empty for the whole bound.
        """
        if not self.gated:
            return self.REAP if at >= self.deadline else self.WAIT
        motion = _work_motion(handle)
        if motion != self.motion:
            self.motion = motion
            self.progress_at = at
            self.motion_at = at
            self.note_span = SIGNAL_DRAIN_S
            return self.WAIT
        if _step_in_flight(handle):
            self.progress_at = at
            if at - self.motion_at >= self.note_span:
                # Consume EVERY crossed multiple, so a starved loop cannot
                # return SPARE on several consecutive ticks for one silence.
                while at - self.motion_at >= self.note_span:
                    self.note_span += SIGNAL_DRAIN_S
                return self.SPARE
            return self.WAIT
        if at - self.progress_at >= SIGNAL_DRAIN_S:
            return self.REAP
        return self.WAIT

    def motion_age(self, at: float) -> float:
        """Seconds since the last MOVEMENT alone — a step does not reset it."""
        return at - self.motion_at


#: The handle of the runtime this process is currently running, for the stall
#: bound's progress leg — and for nothing else.
#:
#: MODULE STATE BECAUSE THE TWO SIDES CANNOT SEE EACH OTHER: ``arm`` runs in the
#: ``__main__`` branch, before ``amain`` has built a session, while the probe it
#: needs a handle for only exists once ``spawn_owned_session`` has returned. A
#: closure over the handle is therefore impossible at the one moment arming is
#: allowed (see ``stall_watchdog`` on why that site is load-bearing), so the
#: handle is published here and the probe reads it lazily. Set by ``amain``,
#: cleared by ``main``'s ``finally`` beside ``disarm``.
_live_handle: object | None = None


def _tool_batch_in_flight(session: object) -> bool:
    """Is a tool batch EXECUTING in this session right now?

    Reads the live context through ``protocol.unanswered_tail_call_ids``, which IS
    this rule and the one scan behind both display questions that ask it
    (``pending_display_tool_ids`` / ``executing_display_tool_ids``). Agent review
    round 1 caught the first revision re-deriving it by hand: that copy agreed on
    today's shapes and would have drifted, because the published rule also scopes
    to the latest group after the latest user boundary (so an old interrupted turn
    cannot be revived by a later turn's liveness) and steps over the
    ``CustomMessage`` rows an incident can land on top of an open batch. The
    property itself is the message tail's, not a session's — ``AgentLoop`` appends
    the assistant message when a model turn ends and the tool results only once
    ``_execute_tool_calls`` returns, so for the whole duration of every batch the
    live list ends in unanswered calls.

    An unreadable context answers ``False`` — "no batch" — deliberately: this
    feeds a predicate that ends the process, so a state we cannot read must not be
    the thing that fires it, and a session with no context has nothing running.
    (The opposite direction is right for :func:`_work_motion`, whose docstring
    argues it: that tuple decides when to stop WAITING.) The scan itself is
    :func:`_unanswered_tail_step`, which RAISES, so the callers that ask about
    different processes can answer the one rule in opposite directions instead of
    carrying a copy of it each.
    """
    try:
        return _unanswered_tail_step(session)
    except Exception:  # noqa: BLE001 — an unreadable tail must not fire a bound
        logger.debug("stall watchdog: could not read the tool-batch tail", exc_info=True)
        return False


def _unanswered_tail_step(session: object) -> bool:
    """The scan behind :func:`_tool_batch_in_flight`, RAISING on a failed read.

    ONE RULE, TWO DIRECTIONS, and which one applies is the CALLER's question
    because the callers ask about different processes: this session's own tail
    answers "no batch" when its read fails (:func:`_tool_batch_in_flight`, whose
    docstring argues that direction), while a CHILD LANE's answers "in flight"
    (:func:`_lane_step_in_flight`) — a lane whose state cannot be read is a lane
    whose work cannot be ruled out, and the standing preference in this module is
    to spare a process past a bound rather than cut one that is working.

    SPLIT RATHER THAN DUPLICATED deliberately: this module has already paid once
    for a hand-copied version of ``unanswered_tail_call_ids``' rule drifting from
    it (agent review round 1 on :func:`_tool_batch_in_flight`), and a second copy
    of the scan is how that gets paid for twice.

    AN ABSENT CONTEXT IS NOT A FAILED READ: a session with no context has nothing
    open, which is this function's ``False``. Only a RAISE means "unreadable".
    """
    context = getattr(session, "_context", None)
    messages = getattr(context, "messages", None)
    if not messages:
        return False
    # Function-local like every other import in this module: this file is the
    # child's boot path, and ``protocol`` pulls the session graph in.
    from local_operator.session.protocol import unanswered_tail_call_ids

    return bool(unanswered_tail_call_ids(messages))


#: The class ``record.child`` holds, resolved on FIRST USE rather than at import
#: time: this module is the child runtime's own boot path, and a lane read happens
#: long after any ``Session`` exists, so by then the import is a ``sys.modules``
#: lookup. Cached because ``_lane_step_in_flight`` runs once per live lane per
#: sample, where a repeated import statement is a real cost.
_LANE_CLASS: "type | None" = None


def _lane_step_in_flight(lane: object) -> bool:
    """Is one IN-PROCESS child lane executing a step of its own?

    THE SAME QUESTION :func:`_step_in_flight` ASKS THE PARENT, one layer out, and
    the parent's own terms cannot answer it: a lane's tool batch and a lane's
    on-demand compaction are the LANE's state, not this session's. The shape it
    closes is a manager whose own loop burns CPU walking the roster projection
    while its lanes hold steps — no motion (nothing bumps
    ``_subagent_roster_generation`` while a step is merely OPEN), nothing in
    flight by the parent's own reading, CPU advancing — so all three progress legs
    held and the process was cut while it was working (``stall_watchdog`` names
    that shape and the O(N^2) walk behind it).

    WHY THE LANE'S PROVIDER REQUEST IS NOT READ HERE: it does not need to be.
    Every in-process lane takes its stream from ``SessionStreamFn.fork``
    (``harness.subagent._construct_child_session``), the forks share ONE counter,
    and :func:`_step_in_flight` already reads that counter at O(1) for the whole
    tree. Reading each lane's own counter would read the same scalar N times.
    What no counter can express is a step OPEN with no provider call outstanding —
    a tool batch whose results have not landed, a compaction rewriting history —
    and that is exactly and only what this adds.

    THE NARROW QUESTION IS DELIBERATE. ``lane._is_streaming`` would be cheaper
    still and is refused: it is true for the whole of a lane's turn, so one lane
    parked in a gate, or in a provider call that never returns, would spare its
    parent's spin for as long as it lived — the maximally-inclusive trap
    :func:`_step_in_flight` refuses for ``is_busy``. ITS OWN RESIDUAL IS STATED in
    ``stall_watchdog``: a step that never CLOSES (a wedged in-process tool, a hung
    compaction) holds this answer "in flight" for the life of the lane, which is
    the same property reached through the narrow question.

    FAIL CLOSED ON A SHAPE IT CANNOT READ, and it is stated rather than implied
    because the alternative is silent. THE GATE IS AN ``isinstance``, ON THE CLASS,
    and what it excludes is precise: any object on ``record.child`` that is not a
    ``Session`` — a test double, a lane class built on another base — is HELD rather
    than judged idle, with the hold announced at WARNING. A ``Session`` SUBCLASS
    passes that gate and is then judged by its own flags and its tail, so a subclass
    whose ``_compacting`` reads a real ``False`` with no tail to scan is spent as
    "not in flight" — the same answer a settled lane gives. The flag itself is read
    as plain truthiness, not as a ``bool``. (Both clauses were stated more widely
    than the code does before agent review round 2, MINOR 1; nothing reachable
    changes, because ``Session`` sets ``_compacting`` from ``True``/``False`` only and
    ``attach`` is always handed a ``Session``.)

    Plain truthiness was the defect (agent review round 1, MINOR 3), in BOTH of its
    directions: a ``MagicMock``'s attribute
    is truthy for the life of the process, so it answered "in flight" forever with
    nothing recording that the read never worked, and a shape whose attribute read a
    real ``False`` while having no tail to scan was spent as "not in flight" — the
    same answer a settled lane gives. The consequence for the probe is stated so a
    reader does not have to infer it: while such a record is attached,
    ``_step_in_flight`` answers "in flight" at EVERY sample, so the progress leg
    DEFERS — it never closes a window (the three outcomes are named in
    ``stall_watchdog``) — and the liveness leg is the only one left that can end the
    run, on a frozen frame. That is this module's standing preference (spare rather
    than cut), and the warning is what keeps the deferral from being silent.

    UNREADABLE HOLDS, the opposite direction from the parent's own tail, and
    :func:`_unanswered_tail_step` states why the two differ.
    """
    try:
        global _LANE_CLASS
        lane_class = _LANE_CLASS
        if lane_class is None:
            from local_operator.session.session import Session

            lane_class = _LANE_CLASS = Session
        if not isinstance(lane, lane_class):
            logger.warning(
                "stall watchdog: a child lane of unrecognised shape (%s) cannot be read; "
                "holding the process rather than judging it idle",
                type(lane).__name__,
            )
            return True
        if getattr(lane, "_compacting", False):
            return True
        return _unanswered_tail_step(lane)
    except Exception:  # noqa: BLE001 — an unreadable lane must not authorise a cut
        logger.debug("stall watchdog: could not read a child lane's step", exc_info=True)
        return True


def _child_lanes_in_flight(session: object) -> bool:
    """Is any LIVE in-process child lane of this session executing a step?

    WHERE THE LANES COME FROM, and the private read is on purpose.
    ``SubagentComms`` keeps one record per lane and holds the live child session
    on ``record.child`` (set by ``attach``, cleared by ``detach``), and it
    publishes no reader for those sessions: ``roster``/``nodes`` are DISPLAY
    projections that sort, settle and describe every record, which is the
    O(N^2) walk this read must not pay per sample. The public
    ``session.subagent_comms`` property is refused for a sharper reason — it is
    MINTED ON FIRST USE and the mint SUBSCRIBES a frontend projector — so reading
    it from the sampler's foreign thread could construct comms state as a side
    effect of a diagnostic. ``_subagent_comms`` is the side-effect-free
    attribute, and ``serving.py`` reads it the same way.

    ONE FLAT SCAN IS THE WHOLE TREE, so this does not recurse: a lane's own lane
    is constructed against the comms instance it inherited from the root
    (``harness.subagent._construct_child_session`` hands the PARENT's
    ``subagent_comms`` down), so every lane in the process is a record on this one
    instance, with the lineage on ``parent_job_id``.

    FAILS CLOSED, and the asymmetry with this session's own tail is deliberate. A
    missing roster is the ordinary case — a session that never delegated, or a
    reduced host/double — and answers ``False``. A roster that EXISTS but cannot
    be read is a different fact and answers ``True``: the lanes are known to be
    there, so "I could not read them" must not be spent as "no lane holds work".
    The values are copied into a tuple before iterating because the event loop
    mutates this map while the sampler looks at it.

    COST, measured rather than assumed, because the module this feeds once refused
    this read as "not cheap" before there was a number for it: the cost table at
    N = 0/1/8/64/256 live lanes is in ``stall_watchdog``'s docstring (0.75-1.3 µs of
    CPU per lane, ~1.2 ms per minute at the width measured on this fleet), and the
    structural half of the claim is pinned in
    ``tests/unit/session/runtime/test_child_lane_progress.py``. Two facts keep the
    walk bounded: each live lane is asked once per sample, and a lane holding a
    step is answered by the FIRST message the tail scan reaches, so the in-flight
    case is the CHEAP one.

    N IS THE LIVE LANE COUNT, NOT ``MAX_RECORDS``. ``_evict_overflow`` evicts only
    records with no live child and no running job, so the cap bounds the map's
    evictable tail rather than lane concurrency (300 attached lanes measured 300
    records). The other half of the cost is the LANE's own tail length, because the
    scan is linear in the rows it walks: see ``stall_watchdog``'s cost section,
    which states that dependence with its figures rather than quoting one number.
    """
    try:
        records = getattr(getattr(session, "_subagent_comms", None), "_records", None)
        if not records:
            return False
        for record in tuple(records.values()):
            lane = getattr(record, "child", None)
            if lane is not None and _lane_step_in_flight(lane):
                return True
        return False
    except Exception:  # noqa: BLE001 — an unreadable roster must not fire a bound
        logger.debug("stall watchdog: could not read the child-lane roster", exc_info=True)
        return True


def _step_in_flight(handle: object) -> bool:
    """Is this process EXECUTING a step, i.e. is a spin not what we are seeing?

    The escape hatch that keeps the progress leg from cutting legitimate work,
    and it is deliberately two facts rather than ``handle.is_busy()``: that
    predicate is the RESIDENCY answer and is maximally inclusive by design — a
    running subagent lane or a detached background job makes it true — while the
    incident this leg exists for had four running lanes that had produced
    nothing for seven minutes. Reusing ``is_busy`` here would have spared the
    very state the leg is for, so what it asks is narrower and about THIS
    process: is a tool batch running, a compaction rewriting history, a
    delegated child stream awaiting its provider, or an in-process CHILD LANE
    holding any of those of its own. The stream's counter is child-only, so this
    does not mistake the manager's own provider request for child work. If
    reading the counter, the tail or the lane roster fails, preserve the process
    rather than letting an unreadable active-work signal trigger the watchdog.

    WHAT STILL IS NOT REPRESENTED, named so the next reader does not assume
    coverage: a step that is open in no sense this module can read — a lane (or
    the manager) burning CPU inside one synchronous call, with no tool batch
    open, no compaction and no provider request outstanding. For a LANE that is
    also invisible to the liveness leg's frame observation, which watches only
    the two threads that beat (the planes' own loops), so such a lane is cut with
    its parent. Closing that means reading a lane's frames, which is a different
    change from this one. THE MIRROR CASE, named in ``stall_watchdog``, is the
    price of this widening: a lane's step that never CLOSES makes this leg defer
    for as long as the lane lives, so a reader who finds a runtime alive past its
    bound with a lane holding a step is looking at the one leg that cannot see it
    and should stop the process by hand.
    """
    session = getattr(handle, "_session", None)
    if session is None:
        return True
    if getattr(session, "_compacting", False):
        return True
    try:
        stream = getattr(session, "_stream_fn", None)
        if bool(getattr(stream, "child_model_requests_in_flight", False)):
            return True
    except Exception:  # noqa: BLE001 — an unreadable child-work signal must not fire a bound
        logger.debug("stall watchdog: could not read child provider request state", exc_info=True)
        return True
    # THE PARENT'S OWN BATCH IS TESTED BEFORE THE LANES FOR COST, never for
    # precedence: it is one scan against the roster's N, and its failure
    # direction (``False`` on an unreadable context) must not be allowed to mask
    # a lane that holds a step, so it can only be an early return on a TRUE.
    if _tool_batch_in_flight(session):
        return True
    return _child_lanes_in_flight(session)


def _progress_probe() -> "tuple[object, bool]":
    """The stall bound's progress sample: ``(motion, in_flight)``.

    The seam between the two modules, and it is a plain callable rather than a
    handle so that ``stall_watchdog`` never imports this one — ``process`` is
    the module that imports IT, from the child's own entry point, and a cycle
    there would be paid by every runtime boot.

    NO HANDLE YET ANSWERS ``(no motion, in flight)``, i.e. "judge nothing". The
    arming happens before the session exists, so this is the ordinary state for
    the first seconds of every boot, and a probe that answered "not in flight"
    there would let a slow boot start a spin clock against a process that was
    still constructing itself. ``_work_motion`` is read through the same handle,
    so the two facts in the tuple are always about the same instant.
    """
    handle = _live_handle
    if handle is None:
        return (), True
    return _work_motion(handle), _step_in_flight(handle)


def _busy_probe() -> bool:
    """The stall bound's EXIT-LEG answer: does this process hold work in flight?

    ``ServingSessionHandle.is_busy`` is the runtime's one authority for it — the same
    predicate the reaper's WORK signal and ``may_refresh`` read, so "a turn, a
    subagent, a job or a parked gate" means one thing in this process rather than two
    — and it is supplied here rather than imported there because ``stall_watchdog``
    must never import this module (see :func:`_progress_probe`).

    NO HANDLE YET ANSWERS ``True``: the arming happens before the session exists, and
    a runtime still constructing itself is not idle in any sense this bound may act
    on. That is the deliberate asymmetry with :func:`_progress_probe`, which answers
    "judge nothing" in the same window: the progress leg decides when to STOP WAITING
    and must not start a clock against a boot, while this decides whether the timer
    may END THE PROCESS, and the boot is precisely the window in which nothing has
    been reported yet — the measured shape of the failures this exit leg exists to
    remove was a runtime killed while it was still doing its work.

    A handle without the probe — an older host, a reduced test double — reads the same
    way, and so does a probe that raises. Unknown is not an invitation to cut.
    """
    handle = _live_handle
    if handle is None:
        return True
    busy = getattr(handle, "is_busy", None)
    if not callable(busy):
        return True
    try:
        return bool(busy())
    except Exception:  # noqa: BLE001 — an unreadable state must not authorise a cut
        logger.debug("stall watchdog: the busy probe failed; holding the exit leg", exc_info=True)
        return True


async def _begin_drain(
    poll: _BuildPoll, handle: object, runtime: object, stop: asyncio.Event
) -> "_Drain | None":
    """Announce the departure, then stop admitting work. ``None``: not ours.

    ANNOUNCE FIRST, LATCH SECOND, and the order is invariant (iii): a viewer
    must learn the runtime is leaving BEFORE it starts refusing, or the first
    refused message reads as an error rather than as a handover. The latch
    (``ServingSessionHandle.begin_drain``) is the commit — from that instant no
    new work is admitted while the live turn, its subagents and its jobs run to
    completion, and the exit waits for exactly that.

    A handle without the latch (an older host, a reduced test double) does NOT
    drain. The bound's whole guarantee is that admissions stop; a runtime that
    kept accepting work it had already decided to walk away from would be
    serving the replaced build for longer, not less. It keeps the old behaviour
    — keep serving, ask again on the next check — which is the status quo rather
    than a regression.

    THE ANNOUNCEMENT PRECEDES THE LATCH. The daemon reaches the same order by a
    different route, and the difference is worth reading off rather than
    paraphrased: ``server/retire.py`` publishes ``retiring_from``/``retiring_to``
    into the RECORD the moment a settled change is detected, keeps serving
    while anything is attached, and latches its typed refusal only once the
    drain has emptied — with a jittered ``BUILD_STAGGER_S`` slice between the
    latch and the exit. Both serve the same goal, a reader must learn the
    process is leaving before it is refused, and each mechanism decides how much
    time that reader gets: a daemon's readers POLL its record, so announcing
    early costs it nothing and it can keep working until they let go, while this
    runtime's announcement is a FRAME on the very connection a prompt arrives
    on — and waiting for that viewer is precisely the failure being fixed here,
    because viewer presence is the term that kept five-hour-stale runtimes
    resident. So the runtime announces and latches in the SAME synchronous step
    and leaves when its own work is done, rather than waiting to be let go. See
    ``ServingSessionHandle.begin_drain`` for the runtime's half of the shape.
    """
    boot: BuildStamp | None = getattr(runtime, "_boot_build", None)
    to = poll.newer.label() if poll.newer is not None else ""
    reasons = _drain_reasons(poll)
    detail = _drain_detail(reasons, boot, poll.newer)
    if poll.files_gone:
        reason = "retiring: the build this process loaded is gone from disk"
    elif to:
        reason = "retiring for " + to
    else:
        reason = "retiring for a build replaced on disk"
    drain = await _commit_to_leaving(
        handle,
        runtime,
        stop,
        label="stale-build",
        reason=reason,
        detail=detail,
        to=to,
        loaded=boot.label() if boot is not None else "<unknown>",
        cause="runtime-retired",
        stagger_s=random.uniform(0, _build_stagger_seconds()),  # noqa: S311 — jitter, not security
        leaving=LEAVING_FOR_BUILD,
        reasons=reasons,
        boot=boot,
    )
    if drain is not None:
        drain.files_gone = poll.files_gone
    return drain


def _drain_loaded_label(runtime: object) -> str:
    """What the runtime loaded, for a departure's log line.

    One helper rather than the same inline ternary at every call site: the
    "<unknown>" fallback is what makes the line readable for a runtime whose
    boot stamp is unreadable (which is exactly the runtime an investigation
    wants to see named).
    """
    boot: BuildStamp | None = getattr(runtime, "_boot_build", None)
    return boot.label() if boot is not None else "<unknown>"


def _ask_store_maintenance_to_stop() -> None:
    """Ask this process's store-maintenance walk to leave at its next directory.

    THE PRODUCTION SETTER for the walk's stop event, called from
    :func:`_commit_to_leaving` — the one place a departure is committed to — so
    the request is the departure's own act rather than a re-badged test seam.
    The walk is a daemon thread no production path joins, so this can neither
    block nor fail a departure; what it changes is that a pass which would
    otherwise run to completion (3-7 minutes over a large store) leaves within
    one directory of its own work, which is what stops a runtime that has
    decided to leave from holding the disk — and, if it is unlucky enough to sit
    in the shared executor, the exit — while it does.

    Imported HERE rather than at module scope because ``session_factory`` is the
    session-construction module and this one is the runtime's entry point: the
    entry path pays for it only on an actual departure, and never on boot. A
    failure is swallowed: a departure is not the place to discover that
    housekeeping is unreachable, and the cost of losing this is only that the
    walk finishes the pass it was already running.
    """
    try:
        from local_operator.session_factory import request_store_maintenance_stop

        request_store_maintenance_stop()
    except Exception:  # noqa: BLE001 — a departure must not be failed by housekeeping
        logger.debug("could not ask store maintenance to stop", exc_info=True)


async def _commit_to_leaving(
    handle: object,
    runtime: object,
    stop: asyncio.Event,
    *,
    label: str,
    reason: str,
    detail: str,
    loaded: str,
    to: str = "",
    cause: str = "runtime-retired",
    stagger_s: float = 0.0,
    leaving: str = "",
    reasons: "tuple[str, ...]" = (),
    boot: "BuildStamp | None" = None,
) -> "_Drain | None":
    """Announce a departure, then stop admitting work. ``None``: not ours.

    THE ONE PLACE A DEPARTURE IS COMMITTED TO, whichever trigger asked for it —
    the build replaced on disk (:func:`_begin_drain`) or a termination signal
    (:func:`_drain_for_signal`). Two triggers, ONE state, and that is the point
    rather than tidiness: the ``retiring`` frame's ``draining`` flag and the
    phrase the fleet surfaces read (``SessionRecord.leaving``) are two
    renderings of this single commit, written by the one call below
    (``RuntimeServer.announce_retiring``), so no surface can report a drain that
    another surface does not, and the bound a caller imposes is the only thing
    the two triggers do differently.

    ANNOUNCE FIRST, LATCH SECOND, and the order is invariant (iii): a viewer
    must learn the runtime is leaving BEFORE it starts refusing, or the first
    refused message reads as an error rather than as a handover. The latch
    (``ServingSessionHandle.begin_drain``) is the commit — from that instant no
    new work is admitted while the live turn, its subagents and its jobs run to
    completion, and the exit waits for exactly that. It deliberately does NOT
    write the cut-off cause (that is ``begin_retire``, reached at the boundary
    by :func:`_drain_for`), which is what makes it safe to commit while a turn
    the drain exists to save is still running.

    ``leaving`` IS THE RECORD'S HALF OF THE SAME COMMIT, and passing it here
    rather than writing the record from the trigger is the reconciliation PR
    #1108 forced: that PR landed its own drain state, whose ``draining`` flag on
    the ``retiring`` frame is what the APP paints its notice from at frame
    receipt, while this branch had added ``SessionRecord.leaving`` for the fleet
    surfaces (``lop sessions``, ``/info``, the catalogue, the stop ladder's
    refusal). Two renderings of one fact, so ONE writer: the frame is
    authoritative for the app and the phrase is authoritative for the fleet,
    and ``announce_retiring`` writes the phrase and sends the frame in the same
    call — a trigger cannot publish one without the other, which is what makes
    a disagreement impossible rather than merely unlikely. A trigger passes its
    OWN words, because the two reasons are not interchangeable and either
    phrase would be a lie about the other trigger; the frame's ``reason`` label
    does the same job on the wire.

    A handle without the latch (an older host, a reduced test double) does NOT
    drain. The bound's whole guarantee is that admissions stop; a runtime that
    kept accepting work it had already decided to walk away from would be
    serving the replaced build for longer, not less. It keeps the old behaviour
    — keep serving, ask again on the next check — which is the status quo rather
    than a regression.

    A LATCHED DRAIN IS NEVER TAKEN TWICE. The signal path and the reaper can
    both reach here for one departure (a sweep arriving while a hard-stale
    runtime is already draining, or the reverse), and ``_drain_for`` is not
    written to be run twice for one exit: the first commit owns the exit, and
    the second trigger waits for it or bounds it.

    THE ANNOUNCEMENT PRECEDES THE LATCH. The daemon reaches the same order by a
    different route, and the difference is worth reading off rather than
    paraphrased: ``server/retire.py`` publishes ``retiring_from``/``retiring_to``
    into the RECORD the moment a settled change is detected, keeps serving
    while anything is attached, and latches its typed refusal only once the
    drain has emptied — with a jittered ``BUILD_STAGGER_S`` slice between the
    latch and the exit. Both serve the same goal, a reader must learn the
    process is leaving before it is refused, and each mechanism decides how much
    time that reader gets: a daemon's readers POLL its record, so announcing
    early costs it nothing and it can keep working until they let go, while this
    runtime's announcement is a FRAME on the very connection a prompt arrives
    on — and waiting for that viewer is precisely the failure being fixed here,
    because viewer presence is the term that kept five-hour-stale runtimes
    resident. So the runtime announces and latches in the SAME synchronous step
    and leaves when its own work is done, rather than waiting to be let go. See
    ``ServingSessionHandle.begin_drain`` for the runtime's half of the shape.
    """
    begin_drain = getattr(handle, "begin_drain", None)
    if not callable(begin_drain):
        return None
    if getattr(handle, "_disposing", False):
        # The disposal owns the exit already. Announcing a departure here would
        # invite a viewer to re-engage a session that is on its way out for a
        # reason the disposal has stated itself.
        return None
    if getattr(handle, "_draining", False):
        # A departure is already committed to and announced. Its own call site
        # owns the exit; a second ``_Drain`` would race it into ``_clean_exit``.
        return None
    # THE SUCCESSOR-SPREAD DELAY IS THE CALLER'S, because the two triggers do
    # not share the reason for it: a BUILD change retires a whole fleet within
    # seconds of itself (every runtime sees the same stamp), so the build path
    # draws a jittered ``BUILD_STAGGER_S`` slice here and the successors spawn
    # spread out. A signal retires only what it hit, and those exits are spread
    # by the work each one is finishing — so the signal path draws nothing, and
    # a signalled runtime leaves the moment its own turn ends instead of holding
    # its process (and its record) for up to ``BUILD_STAGGER_S`` afterwards.
    delay = stagger_s
    if stop.is_set():
        # BEFORE the log and before the announce, and both orders are the point:
        # the log line below says no new work will be admitted and the frame
        # says the same to the operator, and a stop that has already landed
        # means nothing will refuse — the row stays in the transcript and the
        # claim is false (review round 4, MINOR 3, and NIT 3 one surface down).
        #
        # This closes the COMMONEST of the two ways the latch can be denied, not
        # the class: a ``_disposing`` flip inside ``begin_drain`` still leaves
        # the frame sent with no latch taken (review round 5, NIT 1), which the
        # announce-first ordering — invariant (iii) — makes structurally
        # unavoidable rather than fixable here.
        return None  # its path owns the exit
    logger.info(
        "session runtime: %s (loaded %s; %s); no new work will be admitted, in-flight work "
        "finishes first (pid %d)",
        reason,
        loaded,
        detail,
        os.getpid(),
    )
    announce = getattr(runtime, "announce_retiring", None)
    if callable(announce):
        try:
            # ``draining=True``: this frame is the operator's ONLY warning
            # before admissions start being refused, so it must carry the fact
            # that refusals are in force from the latch below until the drain
            # empties. A viewer that inferred that from its own state inferred
            # "cold", which is true of every handover (QA round 3, Q-1).
            await cast(Callable[..., Awaitable[None]], announce)(
                label, to=to, draining=True, leaving=leaving
            )
        except Exception:  # noqa: BLE001 — a viewer that misses this goes cold the slow way
            logger.debug("retiring announcement failed", exc_info=True)
    if stop.is_set():
        return None  # a stop arrived during the announcement; its path owns the exit
    try:
        latched = begin_drain(cause, detail)
    except Exception:  # noqa: BLE001 — uncertainty keeps the runtime
        logger.warning("could not latch the drain; keeping runtime", exc_info=True)
        return None
    if not latched:
        return None
    # THE WALK IS ASKED TO STOP HERE, on the same commit that stopped admitting
    # work, and for the same reason: from this instant nothing new is served, so
    # every directory a store pass still walks is work done for a runtime that is
    # already gone. It is asked AFTER the latch because the latch is the commit —
    # a request sent before it could stop a walk that a runtime which then failed
    # to latch would still need. Fire and forget: the walk answers between
    # directories, and this path never waits for it.
    _ask_store_maintenance_to_stop()
    return _Drain(
        detail=detail,
        to=to,
        reason=reason,
        stagger_until=time.monotonic() + delay,
        cause=cause,
        reasons=reasons,
        boot=boot,
    )


async def _drain_for(
    drain: _Drain,
    handle: object,
    runtime: object,
    stop: asyncio.Event,
    *,
    now: float | None = None,
    read: "_buildwatch.OffLoopBuildRead | None" = None,
) -> bool:
    """Leave at the first instant this runtime's own work is done. True if exited.

    THE DIFFERENCE FROM :func:`_refresh_for` IS THE FIX. That path samples the
    idle predicate and acts only on an instant at which nothing would be lost —
    right for a refresh that can wait, and unusable for a runtime whose build
    has been replaced under it: a session busy for hours never reaches such an
    instant, which is how eight runtimes kept executing a tree that was gone.
    Here the runtime has ALREADY stopped admitting work
    (``ServingSessionHandle.begin_drain``), so the same predicate converges by
    itself — the running turn finishes, no successor turn can open, and the
    idle instant arrives. Nothing in flight is aborted: the wait is bounded by
    the work.

    AND ONLY BY THE WORK, OR BY THE HOLD ITSELF — see :func:`_abandon_move`, the
    one rung here that draws a bound at all, and it draws two. The FIRST is the
    staleness bound (:data:`types.BUILD_DRAIN_PROGRESS_S`): it reads no clock of
    the drain — the clock it reads is reset by every observable sign that the work
    advanced (:func:`_work_motion`), so it cannot fire on a turn that is merely
    long, and what it bounds is not the hold but STALENESS. The state it exists for
    has no other exit: ``is_busy()`` counts a gate parked on a user and a lane
    parked behind a child process, both of which can hold for hours, and a drain
    that holds forever takes its session with it (measured: 2 h and still refusing,
    ``state=wedged``, three lanes stalled behind a 23-minute bash child). And a
    stale hold that cannot be waited out is no longer cut, and no longer reported as an
    update failure either: the bound abandons the handover — it releases the latch so
    the session takes work again, keeps the departure committed so the newer build still
    lands at the first idle instant — and the ``LEAVING_FOR_BUILD`` phrase on the record
    is the whole account, because nothing failed (the operator's ask of 2026-10-15).

    THE SECOND BOUND IS THE DWELL, and it exists because the first one cannot be
    reached by the state that wedged this host: ``_work_motion`` is reset by the
    very reports a stepping lane makes, so work that KEEPS reporting bounds nothing
    at all and the drain holds for the runtime's whole life (measured: EIGHT HOURS
    on the reporting session, and the staleness bound only fired once the lanes
    stopped). The dwell
    (:data:`types.BUILD_DRAIN_DWELL_S`) is measured from the drain's first tick and
    ignores the work entirely, so it is the arm that ends a handover which is
    progressing and merely long; it is checked SECOND, because an expired staleness
    clock is the sharper observation of the two and 15 min is inside 30, so a silent
    hold never reaches it.

    The viewer term of :func:`_should_exit` is deliberately absent, exactly as
    it is absent from ``may_refresh``. The ``retiring`` frame went out at drain
    start, so a viewer re-engages onto the new build instead of holding this
    one — and holding for it is what kept five-hour-stale runtimes resident.
    PINNED BY TEST (``test_buildwatch_progress``): with an interactive attach
    client connected, the exit still happens at the first idle instant, and a
    viewer's presence resets no clock either.

    The exit commits through ``begin_retire``, so the last instant still says
    "idle" by construction and the cut-off note a retirement owes is written by
    the rung that owns it. Retried every ``REAP_CHECK_S`` until it lands.

    THE DETAIL IS RE-READ HERE rather than replayed from the latch
    (:func:`_drain_detail_at_exit`): this path's whole shape is that the exit
    waits for hours of work, and a reason that names the build pair of the
    latch asserts a transition the install left long ago.

    ``now`` is the caller's clock, injectable for the tests that have to cross a
    fifteen-minute bound — or the half-hour dwell above it — without waiting it
    out: the same convention ``_BuildWatch.poll`` uses.
    """
    at = time.monotonic() if now is None else now
    if drain.progress is None:
        drain.progress = _DrainProgress.started(handle, at)
    else:
        drain.progress.sample(handle, at)
    # The stagger is respected before ANY exit, the forced one included: sixteen
    # runtimes that all went stale at once must not spawn sixteen successors
    # together, which is the only reason this line is above the backstop rather
    # than below it.
    if at < drain.stagger_until:
        return False
    if drain.files_gone:
        if not _successor_install_ready():
            # The install this was moving to went too. Stay latched and ask again on
            # the next tick: an exit now would leave the session with nothing to
            # start it. SAY SO ONCE: the reaper's own "reinstall" line (``_reaper``)
            # is gated on ``drain is None or not drain.files_gone``, so without this
            # a latched drain would keep refusing admissions with no reason logged.
            # Reset when an install is back, so a second loss is stated again.
            if not drain.stranded_logged:
                drain.stranded_logged = True
                logger.error(
                    "session runtime: the install this process loaded is gone and there is "
                    "no current install to move to; reinstall Local Operator"
                )
            return False
        drain.stranded_logged = False
    if not _idle_for_refresh(handle):
        # A SIGNAL drain draws no abandonment arms, and the guard is the
        # trigger's own token: ``_abandon_move`` RELEASES the latch and keeps
        # serving — the right give-up for a build handover that can wait for
        # its next idle, and a silent revocation of a termination signal when
        # it is not. A signalled runtime's bound is its own progress clock
        # (``_SignalDrainBound``, judged in ``_drain_for_signal``), so all
        # this function may do for it is keep waiting and re-check the idle
        # gate — the failed-update row and the released latch it would
        # otherwise write must never appear on a signal. The ONE release a
        # signal drain makes is ``_yield_signal_drain_to_owner``, and it is not
        # this revocation: it is taken in ``_drain_for_signal``, only for an
        # unattended wake-sweep stop with an owner prompt waiting, and this
        # function still commits ``begin_retire`` at the next idle instant.
        if drain.cause == SIGNAL_DRAIN_CAUSE:
            return False
        if drain.files_gone:
            return await _leave_gone_install(drain, handle, runtime, stop, at=at)
        if drain.progress.stalled_s(at) >= BUILD_DRAIN_PROGRESS_S:
            await _abandon_move(drain, handle, runtime, at=at)
            return False
        # THE DWELL, and it is the SECOND question because it is the WEAKER
        # observation: an expired staleness clock names what the runtime saw the
        # work NOT do, while an expired dwell says only that the hold is old. A
        # hold that has been SILENT FOR the staleness bound is therefore always
        # diagnosed by the arm above (15 min is inside 30), and what reaches this
        # line is every other hold: a handover whose work keeps reporting, AND one
        # whose work went quiet inside the staleness bound and is merely younger
        # than 15 min of silence — which is why nothing here says anything about
        # the work (see the log line below). Ordered, not folded into one
        # comparison, so the log and the published bound say which of the two the
        # runtime actually ran out of.
        if drain.progress.dwell_s(at) >= BUILD_DRAIN_DWELL_S:
            await _abandon_move(drain, handle, runtime, at=at, dwell=True)
            return False
        return False
    # The exit's pair re-read goes through the reaper's reader when it is the
    # caller (one read in flight per runtime); a fresh one otherwise.
    if read is None:
        read = _buildwatch.OffLoopBuildRead("session runtime")
    begin_retire = getattr(handle, "begin_retire", None)
    # The read may await (up to the reader's bound) after the idle check above.
    # That gap is safe: ``begin_retire`` re-checks work itself and refuses if a
    # turn slipped in, which is the arm just below. A handle without the latch
    # (reduced hosts, test doubles) has no such re-check, so it re-samples the
    # idle gate here instead of exiting on a pre-await answer (review R2-2).
    detail = await _drain_detail_at_exit(drain, read)
    if callable(begin_retire):
        if not begin_retire(drain.cause, detail):
            logger.info("session runtime: work arrived as the drain closed; keeping")
            return False
        if drain.cause == "runtime-retired":
            _arm_held_job_result_handoff(handle)
    elif not _idle_for_refresh(handle):
        logger.info("session runtime: work arrived during the exit read; keeping")
        return False
    logger.info("session runtime: %s; exiting cleanly", drain.reason)
    if drain.files_gone and getattr(
        getattr(handle, "_session", None), "turn_owed_to_successor", False
    ):
        await _queue_interrupted_work(handle)
    await _hand_wakes_to_successor(handle)
    # THE EXIT'S OWN WHY-NOW, re-read at the exit rather than replayed from the
    # latch: ``_drain_detail_at_exit`` is already this path's answer, and the
    # durable record now carries it so a later reader does not have to find the
    # log line to learn why the build handover happened.
    detail = await _drain_detail_at_exit(drain, read)
    await _clean_exit(handle, runtime, reason=drain.reason, detail=detail)
    stop.set()  # amain's wait() returns; exit code stays 0
    return True


async def _leave_gone_install(
    drain: _Drain, handle: object, runtime: object, stop: asyncio.Event, *, at: float
) -> bool:
    """Leave a BUSY runtime whose install is gone. True once it has exited.

    WHY THIS DRAIN DOES NOT WAIT THE WORK OUT, against the rule every other build
    move keeps (:func:`_abandon_move`: a runtime is replaced when its turn is
    complete). That rule protects a turn that will finish. Here the next step may
    need a module that no longer exists, so waiting trades a clean hand-over at a
    step boundary for a turn that dies at an arbitrary import; and there is no build
    to return to, so giving up is not available either.

    So the live turn is asked to stop at its next boundary, through the same
    ``request_graceful_cancel`` a departing session already uses: the running tool
    finishes, its result is stored, and no further model request is spent. The idle
    path then exits and queues the rest for the successor. Asked again on every tick
    because a prompt admitted before the latch can still open a turn after it.

    THE BOUND IS A FIXED DWELL FROM THE LATCH, NOT PROGRESS-GATED — the explicit
    trade-off against :class:`_SignalDrainBound`, which refuses a wall-clock
    ceiling for a turn that keeps reporting movement or has a step in flight
    (an honest turn measured 2h42m) and reaps only after no movement AND no step
    for its whole bound. Here the cut is taken at :data:`types.GONE_INSTALL_DRAIN_S`
    even while a tool call is still executing, so partial side effects of that
    call can be lost, and the resume queued for the successor (only when a live
    turn was actually cut, see below) can repeat the step. The bound is kept
    because the next step may need a module that no longer exists: waiting out a
    progressing turn trades a cut at a known point for a turn that dies at an
    arbitrary import, and there is no build to go back to.

    A step that never reaches a boundary is cut at :data:`types.GONE_INSTALL_DRAIN_S`.
    Its continuation is queued ONLY when a live turn was actually cut
    (``disposal_cuts_a_turn()``) or the turn already ended owing a successor
    (``turn_owed_to_successor``): ``is_busy()`` also counts work that is not a
    turn (background jobs, subagents, parked wakes, MCP tasks, keepalive fires,
    background tasks), and spooling a resume for those would start an unrequested
    model turn after the disposal destroyed the detached work it was doing. Both
    facts are read BEFORE ``_clean_exit`` because the disposal is what cuts the
    turn.
    """
    assert drain.progress is not None  # opened by ``_drain_for`` on this same tick
    session = getattr(handle, "_session", None)
    cuts = getattr(session, "disposal_cuts_a_turn", None)
    if callable(cuts) and cuts() and not getattr(session, "graceful_cancel_requested", False):
        # The cause first: without it the end reads as the user's own stop.
        getattr(session, "note_cut_off")(drain.cause)
        getattr(session, "request_graceful_cancel")("runtime is leaving")
    if drain.progress.dwell_s(at) < GONE_INSTALL_DRAIN_S:
        return False
    logger.warning(
        "session runtime: work did not reach a step boundary within %.0fs of losing its "
        "install; handing it over now",
        GONE_INSTALL_DRAIN_S,
    )
    # Read before the disposal: ``_clean_exit`` is what cuts a live turn, and the
    # idle path's own gate (``turn_owed_to_successor``) stays where it is for turns
    # that reach a boundary on their own.
    turn_cut = bool(callable(cuts) and cuts()) or bool(
        getattr(session, "turn_owed_to_successor", False)
    )
    if turn_cut:
        await _queue_interrupted_work(handle)
    await _hand_wakes_to_successor(handle)
    getattr(handle, "_deny_pending_gates", lambda: None)()
    await _clean_exit(handle, runtime, reason=drain.reason, detail=drain.detail)
    stop.set()
    return True


async def _queue_interrupted_work(handle: object) -> None:
    """Leave the successor a turn that continues what this runtime gave up.

    Never raises: the exit is owed whether or not the row could be written, and the
    interruption is on the transcript either way.
    """
    queue = getattr(handle, "queue_interrupted_work", None)
    if not callable(queue):
        return
    try:
        await cast("Callable[[], Awaitable[object]]", queue)()
    except Exception:  # noqa: BLE001 — see above
        logger.warning("could not queue the interrupted work for a successor", exc_info=True)


async def _abandon_move(
    drain: _Drain,
    handle: object,
    runtime: object,
    *,
    at: float,
    dwell: bool = False,
) -> None:
    """The drain could not reach idle: ABANDON the move and KEEP SERVING.

    TWO BOUNDS REACH THIS, and which one did is a keyword rather than a re-read of
    the clock, because the two say different things to a reader and the log line and
    the PUBLISHED BOUND are the only places that can say them:

    * the STALENESS bound (:data:`types.BUILD_DRAIN_PROGRESS_S`), the default — the
      work has reported nothing for fifteen minutes, so what the runtime saw is
      stated as silence;
    * the DWELL bound (``dwell=True``, :data:`types.BUILD_DRAIN_DWELL_S`) — the drain
      has been HELD for half an hour with work STILL IN FLIGHT. Nothing is claimed
      about that work here, and that is deliberate: the dwell decides on the hold
      alone, so it reaches a hold whose lanes keep reporting AND one that went quiet
      less than the staleness bound ago — the state a lane that steps can hold for as
      long as it likes, and the one the eight-hour measurement came from.

    Replaces a force-cut that ended the runtime and its turn together after
    :data:`types.BUILD_DRAIN_PROGRESS_S` of no movement from the work in flight.
    That arm was measured against the fleet and removed on the operator's rule for
    every build move: a runtime is replaced when its turn is COMPLETE, never on a
    heuristic of inactivity. Three live sessions still carried its
    ``runtime-overdue`` WHY when this arm was removed (counted 2026-09-22), which is
    exactly the false report this replaces — the turn it "cut" was a turn the
    operator was still running.

    WHY THE CUT WAS WRONG EVEN WHERE IT WAS AIMED. Its argument was that a lane
    parked behind a bash child keeps ``is_busy()`` answering True, so the drain's
    promise ("in-flight work finishes first") is only as good as that work's
    willingness to finish — and nothing else in the drain draws a bound, while the
    successor that would run the newer build cannot be engaged until this runtime
    releases the transcript lease. Every part of that is still true, and none of it
    makes the CUT the answer: the runtime was willing to hold, the work was real,
    and the thing the bound was really bounding is the OPERATOR's wait for a
    successor. A runtime that cannot reach idle is a runtime someone should look at
    — and what they have to look at is the RETAINED ``LEAVING_FOR_BUILD`` phrase
    (the commitment that survived) and this arm's own WARNING line, not a failure
    row: since the operator's ask of 2026-10-15 no incident is written for this
    arm, because a departure it still commits to and still retries is a deferral
    rather than a failure. The build it loaded keeps serving the session in the
    meantime.

    WHAT IT KEEPS: the message spool the drain swallowed comes back in, through
    :func:`_keep_loaded_build`. It does NOT publish a failure, and that is the
    operator's ask of 2026-10-15 rather than an oversight: the departure is not
    lost — the latch is released and the drain object stays — so this runtime is
    healthy and still on its way to the newer build, and a published failure was a
    FALSE ALARM (measured on this host: busy runtimes showed an error-like notice
    although nothing had failed). The ``LEAVING_FOR_BUILD`` phrase the record keeps
    is the true, neutral story, and this arm is therefore the ONE give-up arm that
    does not reach :func:`_keep_loaded_build`'s publish step
    (``publish_failure=False``); the WINDOW rung (:func:`_abandon_update_window`)
    has no departing commitment covering it, so it still publishes. The latch is
    released through ``ServingSessionHandle.end_drain``: admissions resume, because
    the alternative — refusing work for the rest of the process's life — is the
    wedge this arm exists to end rather than to create.

    THE DRAIN OBJECT STAYS, AND THAT IS NOT AN OVERSIGHT. The reaper keeps calling
    :func:`_drain_for` with it, so the departure is still retried on every tick and
    still happens at the first idle instant — but the LATCH IS NOT TAKEN AGAIN, and
    that matters more than it looks: a second ``begin_drain`` re-runs
    ``Session.retire_wakes_to_inbox``, whose per-session re-arm queue used to be
    started fresh and so discarded the one-shot wakes this drain had already
    swallowed. That queue is gone — the reservation now lives in the scheduler's
    owned view (``WakeScheduler.hold_pending``), which a second retire does not
    clear — but the latch is still not taken twice: the commitment is already
    recorded, and re-announcing it helps nobody.

    THAT RETRY IS ALSO WHAT MAKES THE DWELL ARM SAFE TO FIRE EARLY, which is the
    half a reader of the dwell bound needs: on the STALENESS arm the work has stopped
    reporting, so releasing the latch cannot make the hold longer; on the DWELL arm
    the work is still going, and a released latch ADMITS MORE WORK — so a dwell that
    fires on a handover which would have converged in the next minute delays that
    handover rather than losing it. Nothing is discarded by doing so: the departure
    is retried at every tick, so it lands at the first idle instant the session
    reaches, and the newer build is asked about again rather than forgotten. This is
    the trade the bound exists to make — an operator who can use the session now,
    and a build move that happens later, in place of a session nobody can write to
    for as long as a lane keeps stepping.

    THE RECORD KEEPS ``LEAVING_FOR_BUILD`` THROUGH THE ABANDON, and that is deliberate
    rather than a leftover (agent review round 1, MINOR-2; design round 1, D4 read the
    same pair from the rendered frame): the COMMITMENT is what survives — the drain
    object stays latched, so this runtime still leaves at the first idle instant — and
    the phrase is therefore true of it. It is also the WHOLE of what the record says
    about this abandon, which is what the operator's ask leaves it: there is no second
    token beside it, because a runtime that is healthy, still serving and still
    committed to the newer build has nothing failed to report. Clearing the phrase
    would produce a runtime that exits with no departure phrase on its record, which
    is the silently-leaving runtime the phrase exists to prevent.

    ONCE PER DRAIN, and the guard is written where the drain object lives rather than
    at the caller: the reaper ticks every ``REAP_CHECK_S`` and a released refusal
    does not stop ``_drain_for`` being called again, so without it a runtime that
    cannot reach idle would re-run the re-admission four times a minute.

    WHAT IS DELIBERATELY NOT UNDONE: the ``retiring`` frame the drain sent to
    attached viewers. There is no "staying" op on the wire, and inventing one is a
    protocol change rather than part of this decision — so a viewer that already
    went cold has engaged a successor, which cannot take the transcript lease while
    this runtime keeps serving and retries. The RECORD is where a reader learns the
    truth (the retained ``LEAVING_FOR_BUILD`` phrase plus the build still running),
    which is the same split the update window's abandon already relies on.

    ONE LOG LINE PER ARM, AND THEY ARE THE ACCOUNT OF THIS ABANDON (the record no
    longer carries a failure to point at): both name the arm's own bound, the pid
    and the build pair, and both say the departure still lands at the first idle
    instant, because that is the fact an operator greps for.
    """
    progress = drain.progress
    if progress is not None:
        # ONCE PER DRAIN, and the flag is the guard rather than a caller's check: the
        # reaper ticks every ``REAP_CHECK_S`` and a released latch does not stop
        # ``_drain_for`` being called with the SAME drain object, so without this a
        # runtime that cannot reach idle would re-admit the spooled work four times a
        # minute (and, before the operator's ask, re-publish its failure with it).
        if progress.abandoned:
            return
        progress.abandoned = True
    if dwell:
        # The dwell arm's own two numbers. ``at`` is the caller's instant, so the
        # spent figure is read from the same clock the bound was compared against.
        spent = progress.dwell_s(at) if progress is not None else BUILD_DRAIN_DWELL_S
        bound = BUILD_DRAIN_DWELL_S
        # A WARNING OF ITS OWN, because the two arms have to be separable from a
        # log alone: this one fired while the runtime was still observing progress,
        # so a reader must not be told the work went quiet (it did not) and must be
        # told the build pair the abandoned handover was for, or the line cannot be
        # matched to the update it abandoned.
        logger.warning(
            "session runtime: the build drain for %s was latched for %.0fs with work "
            "still in flight (dwell bound %.0fs, handover to %s, pid %d); ABANDONING the "
            "handover, releasing the latch and keeping %s — the work continues, this "
            "runtime keeps serving it, and the departure still lands at the first "
            "idle instant",
            drain.reason,
            spent,
            bound,
            drain.to or "<unnamed>",
            # THE PID, as every latch and exit line in this module carries it: this is
            # the line an operator greps for in a shared, rotated runtime log, where
            # session ids repeat across builds and a bare pair does not identify the
            # process whose drain was given up (QA round 1, Q-3).
            os.getpid(),
            _loaded_build_label(runtime),
        )
    else:
        spent = progress.stalled_s(at) if progress is not None else BUILD_DRAIN_PROGRESS_S
        bound = BUILD_DRAIN_PROGRESS_S
        logger.warning(
            "session runtime: the build drain for %s held with no movement for %.0fs "
            "(bound %.0fs, pid %d); ABANDONING the handover and keeping %s — the "
            "departure still lands at the first idle instant",
            drain.reason,
            spent,
            bound,
            # THE PID, as the dwell arm's line carries it and as every latch and exit line
            # in this module does: this is the line an operator greps for in a shared,
            # rotated runtime log, and the arm that fires FIRST of the two abandon bounds
            # was the one a pid-filtered scan could not find (QA round 1, Q-5).
            os.getpid(),
            _loaded_build_label(runtime),
        )
    end = getattr(handle, "end_drain", None)
    if callable(end):
        try:
            end()
        except Exception:  # noqa: BLE001 — a failed release must not stop the report
            logger.debug("could not release the drain latch", exc_info=True)
    await _keep_loaded_build(handle, runtime, drain.to, bound, publish_failure=False)


def _arm_held_job_result_handoff(handle: object) -> None:
    # The caller, not the shared retirement cause, proves build replacement;
    # /move and intentional stop do not owe a job-result turn here.
    arm = getattr(getattr(handle, "_session", None), "arm_held_job_result_handoff", None)
    if callable(arm):
        arm()


async def _hand_wakes_to_successor(handle: object) -> int:
    """Write the wakes this drain swallowed, so a successor is raised for them.

    Called at the EXIT rather than from the drain's own deliver hook, because
    the hook runs inside ``WakeScheduler.pump``'s write lock: the write this
    needs would deadlock against it, and the pump persists its post-retire list
    moments later, which would overwrite a write made from there. By the exit
    that persist has landed — see ``Session.hand_wakes_to_successor``.

    The wakes that need it are the ones whose fire RETIRED their schedule: the
    index row the supervisor raises a wake errand from is gone with the
    schedule, so an unwatched session would keep the reminder and never run the
    work until a human opened the conversation (review round 1, MINOR 3).

    Never raises: a runtime that has already stopped admitting work must not be
    held by a failed handover, and the session logs the loss itself.
    """
    session = getattr(handle, "_session", None)
    probed = getattr(session, "hand_wakes_to_successor", None)
    if not callable(probed):
        return 0
    hand_over = cast("Callable[[], Awaitable[int]]", probed)
    try:
        handed = await hand_over()
    except Exception:  # noqa: BLE001 — a failed handover must not block the exit
        logger.warning("could not hand the drain's wakes to a successor", exc_info=True)
        return 0
    return int(handed)


#: The wire label a SIGNAL-driven retirement announces. Deliberately not one of
#: the build labels (``stale-build``, ``moved``): both of those mean "a NEWER
#: build is owed", and a viewer that read that off an ordinary SIGTERM would be
#: told the install had moved when it had not. The frame itself is the ordinary
#: ``retiring`` one — what a viewer does with it (engage a successor) is exactly
#: right here, because a runtime that has been signalled IS leaving.
_SIGNAL_DRAIN_REASON = "shutdown-drain"


class _SignalState:
    """The signal path's mutable state for one ``amain`` run.

    EXTRACTED SO THE ROUTING CAN BE EXERCISED DIRECTLY. It used to be three
    closure locals (``draining``, ``signal_receipts``, ``trigger``) behind the
    callback registered on the loop, and the routing is exactly the part a
    reviewer cannot otherwise reach: which branch a signal takes, and what the
    turn's end will be allowed to say about it. The 2026-09-30 waves (18:14 and
    20:00) both turned on that decision, and the wave-B rows show the turn being
    ended by someone other than the disposing runtime, so it is a decision worth
    a cell of its own.
    """

    def __init__(self, stop: asyncio.Event, trigger: dict[str, str]) -> None:
        self.stop = stop
        self.trigger = trigger
        #: The in-flight drain, if a signal has asked for one. Held so a REPEAT
        #: signal cannot start a second drain.
        self.draining: asyncio.Task[None] | None = None
        #: The receipts written on this path (latest last), kept ONLY so the exit
        #: log can name the signal's pairing; the file on disk is the artifact.
        self.receipts: list[dict[str, Any] | None] = []
        #: How many terminating signals this run REFUSED (see :func:`_refuse_signal`).
        #: Counted rather than merely logged because the run can outlive the whole
        #: attempt on it: without the count, the only evidence a refused signal ever
        #: happened is a WARNING in a log file nobody greps, and an operator asking
        #: "did anything try to stop this session" gets silence from the process that
        #: is still running. The receipt file holds the arrivals; this holds the tally
        #: the exit line can print without re-reading it.
        self.refusals: int = 0
        #: Log coalescing for :func:`_refuse_signal` (review R-4): the refusals FILE is
        #: one coalesced entry per run, so the LOG must not be the unbounded half. The
        #: monotonic stamp of the last WARNING written, and how many refusals have been
        #: counted since it, so the next line can carry the number it stood in for.
        self.refusal_logged_at: float | None = None
        self.refusals_unlogged: int = 0


def _signal_is_sanctioned(entry: dict[str, Any] | None) -> bool:
    """Whether a durable stop marker covered THIS arrival — the gate's one question.

    Asked of the entry ``_signal_arrival`` just built, whose pairing was decided at
    write time by reading the marker. The predicate is
    ``signal_receipt.is_sanctioned`` — ``stop_class_of`` ∈ {deliberate,
    attributed-involuntary} — so both kinds of marker pass: a deliberate stop a
    person asked for, and an involuntary act that named itself (``reclaim``'s sweep,
    the wake supervisor's). The case the gate refuses is the one with NO marker at
    all; see :func:`_route_signal` for the measurement.

    NOT ``cut_off_verdict``. That function answers "what does a signal-cut turn
    say", so a covering involuntary marker returns a ``runtime-killed`` verdict and
    a gate keyed on it would refuse the sanctioned sweeps this design certifies.
    """
    try:
        from local_operator.session.runtime import signal_receipt

        return bool(signal_receipt.is_sanctioned(entry))
    except Exception:  # noqa: BLE001 — a gate must not raise on the signal path
        logger.debug("could not read the signal's sanction", exc_info=True)
        return False


def _signal_run_key(handle: object) -> tuple[Path | None, str]:
    """The run key the gate needs to ask: a session id AND a writable conversation.

    WHERE THE GATE CANNOT ASK IT MUST NOT ACT (the contract's own rule): a runtime
    whose session has no directory yet has no marker store, so nothing could have
    sanctioned this run and nothing can record a refusal either. Those windows —
    before the handlers are armed at all (default disposition applies then), and a
    warm spare before adoption (it runs ``-m ...standby`` with no runtime handlers)
    — keep today's behaviour. This function is what draws that line for the router.
    """
    session = getattr(handle, "_session", None)
    session_id = str(getattr(session, "session_id", "") or "")
    directory = getattr(getattr(session, "_transcript", None), "directory", None)
    if not session_id or directory is None:
        return None, session_id
    target = Path(directory)
    if not target.is_dir():
        return None, session_id
    return target, session_id


def _record_signal(directory: Path | None, arrival: _Arrival | None) -> dict[str, Any] | None:
    """Write an ACCEPTED arrival into the receipt's ``signals`` list (today's write).

    ``None`` means the arrival could not even be observed; the caller has already
    decided to behave as today, so this is a no-op that says nothing.
    """
    if arrival is None:
        return None
    from local_operator.session.runtime import signal_receipt

    return signal_receipt.record_signal(
        directory,
        kind=str(arrival.run_key.get("kind") or "runtime"),
        session_id=str(arrival.run_key.get("session_id") or ""),
        pid=int(arrival.run_key.get("pid") or 0),
        started_at=arrival.run_key.get("started_at"),
        entry=arrival.entry,
    )


def _record_refusal(directory: Path, arrival: _Arrival) -> dict[str, Any] | None:
    """Write a REFUSED arrival into its OWN file, coalesced per run.

    Never into ``runtime-signal.json``, and the reason is a measured reader: a
    signals-less receipt makes ``rescue._death_class_receipt`` answer
    ``unclassified/receipt-no-signals``, which is TERMINAL and refuses recovery — and a
    run that refused an anonymous signal and was then SIGKILLed is exactly a run whose
    recovery matters. See ``registry.SIGNAL_REFUSALS_NAME``.
    """
    from local_operator.session.runtime import signal_receipt

    return signal_receipt.record_refusal(
        directory,
        kind=str(arrival.run_key.get("kind") or "runtime"),
        session_id=str(arrival.run_key.get("session_id") or ""),
        pid=int(arrival.run_key.get("pid") or 0),
        started_at=arrival.run_key.get("started_at"),
        entry=arrival.entry,
    )


#: The most often a REFUSED signal may write a WARNING after the first (review R-4).
#: Sixty seconds: a looping sender is still named within a minute, and a runtime log
#: that outlives a day of it grows by ~1.4k lines at worst rather than by one per signal.
_REFUSAL_LOG_INTERVAL_S = 60.0


def _refuse_signal(
    handle: object,
    sig: signal.Signals,
    entry: dict[str, Any] | None,
    *,
    state: _SignalState,
) -> None:
    """Keep serving after a terminating signal nothing sanctioned, and say so loudly.

    THE REFUSAL MUST BE OBSERVABLE, not merely "ignored". Three separate facts,
    because a silent refusal is a worse failure than the sweep it defends against
    — a runtime that can never be stopped and never says why is indistinguishable,
    from outside, from one that is fine:

    * the REFUSAL row on disk, written by ``_record_refusal`` from this same arrival
      into the receipt's ``refusals`` list with ``disposition: refused``;
    * this WARNING, one per arrival, naming the signal, the pid, the session and the
      fact that nothing staged a stop; it lands in the runtime's own log, which is
      where every stop-attribution fact in this file is read from;
    * ``state.refusals``, so the exit line can report that this run was signalled and
      survived even when the exit itself is an idle one.

    WHAT IS DELIBERATELY NOT DONE HERE. No ``stop``, no drain, no trigger and no
    cut-off note: the turn is not being cut, and arming a cause for it would brand a
    turn that goes on to finish normally. Nor is a stop marker written or withdrawn
    — a refusal is not an act on the conversation, it is the absence of one.

    HOW AN OPERATOR LEARNS, and how a legitimate stop still gets through: the log
    line and the receipt are the record; the fleet surfaces show the session as
    alive because it is. The stop ladder stages its marker before every rung
    (``control.stop_session``: socket, then identity-confirmed SIGTERM, then
    SIGKILL), so "``lop stop`` still works" is not a claim about this code — it is
    the reason the marker is the gate's key. ``lop stop --force``, and ``kill -9``,
    remain unrefusable: SIGKILL is deliberately absent from every handler here.

    A REFUSED SIGNAL IS NOT ESCALATED BY US and there is no timeout after which the
    refusal turns into compliance. That is the point: the runtime's life must not
    depend on a clock a sender can wait out.
    """
    state.refusals += 1
    # The sender is named ONCE per process, on the FIRST terminating signal (the sensor
    # is one-shot, #3214). This runtime keeps running, so a later refusal — and the
    # sanctioned stop that eventually ends the run — is recorded ``no-siginfo``; that
    # stop is attributed by its staged marker. Nothing re-arms the sensor: re-arming
    # per refusal measured self-attribution, hangs and SIGSEGVs under burst delivery.
    session_id = str((entry or {}).get("session_id") or "")
    if not session_id:
        session_id = str(getattr(getattr(handle, "_session", None), "session_id", "") or "")
    # THE FIRST REFUSAL IS ALWAYS LOUD; a LOOP IS NOT. One WARNING per arrival let a
    # sender that retried SIGTERM grow ``runtime.log`` without bound (review R-4, QA
    # Q4: 100 signals -> 100 lines) while the refusals file stayed one entry. So after
    # the first line at most one more is written per ``_REFUSAL_LOG_INTERVAL_S``, and
    # it carries how many arrivals it stands in for. The tally (``state.refusals``,
    # the exit line) and the durable file still count every one.
    now = time.monotonic()
    last = state.refusal_logged_at
    if last is not None and now - last < _REFUSAL_LOG_INTERVAL_S:
        state.refusals_unlogged += 1
        return
    suppressed, state.refusals_unlogged = state.refusals_unlogged, 0
    state.refusal_logged_at = now
    logger.warning(
        "session runtime: %s REFUSED (pid %d, session %s): no stop marker covers this "
        "run, so this runtime keeps serving its turn. A sanctioned stop stages a marker "
        "first (the stop ladder does); SIGKILL is unrefusable. Arrival recorded in this "
        "session's refusal record.%s",
        sig.name,
        os.getpid(),
        session_id or "<unknown>",
        f" ({suppressed} more refused since the last line.)" if suppressed else "",
    )


def _route_signal(
    handle: object, runtime: object, sig: signal.Signals, *, state: _SignalState
) -> None:
    """Route ONE termination signal: observe it, sanction it, then act on it.

    THE ORDER IS THE CONTRACT, and every step of it is here rather than in the loop
    callback so a test can drive the real thing (``docs/design-surface-independence``
    §7, at ``3ba837e6d9e``, states the numbered form):

    1. OBSERVE (``_signal_arrival``) — pair this arrival with any stop marker and
       build the entry, WITHOUT writing: the gate must decide before anything
       durable is written, because a refused arrival may not enter ``signals``;
    2. THE SANCTION GATE — where a run key exists (:func:`_signal_run_key`), an
       arrival whose ``stop_class`` is neither deliberate nor attributed is REFUSED
       (:func:`_refuse_signal`): written to the receipt's ``refusals`` list, said out
       loud, and otherwise inert. No cause, no trigger, no drain, ``stop`` unset.
       Where there is no run key — no session directory to hold a marker — the
       arrival behaves exactly as today and is recorded (:func:`_signal_run_key`);
    3. THE RECEIPT (``_record_signal``) — the durable fact that the signal arrived,
       written before anything else can set ``stop``;
    4. the turn's cause (``_note_signal_cut_off``) — written on BOTH branches of
       step 5, see that function for why the drain branch is not exempt;
    5. the branch: an idle runtime leaves now, a busy one drains to its boundary
       (bounded by ``SIGNAL_DRAIN_S``), and a repeat during a drain is absorbed and
       logged.

    WHY THE GATE EXISTS AT ALL (2026-10-30 21:57:52, measured): twelve background
    exec workers and at least five session runtimes were ended by SIGTERM inside
    1.33 s while the operator force-quit a frozen desktop app. Every receipt said
    ``sender: unavailable`` (macOS exposes no ``siginfo``), nothing had staged a stop
    for any of them, and no ``logs/stop-sweeps.jsonl`` existed — so no in-product
    stop was ever asked for and the sender cannot be named. The defence therefore
    cannot be "the sender is different"; it has to hold at the victim: **no
    terminating signal ends this runtime unless a durable sanction covers the run.**
    That makes the measured class — an automated tree or store walk, which stages
    nothing — inert by construction, without waiting for the fleet to turn over.

    THE SANCTIONED PATH IS BYTE-IDENTICAL to what it was: a covered signal runs
    steps 3-5 exactly as before.

    WHAT THIS IS NOT, said plainly because claiming more would be false: it is
    attribution plus inertia, NOT authentication. A same-uid process can write the
    marker itself (the model's own ``bash`` tool runs as this uid), so a determined
    sender still wins. What changes is that an anonymous mass sweep becomes a
    durable, attributable act that no longer works.
    """
    directory, _session_id = _signal_run_key(handle)
    arrival = _signal_arrival(handle, runtime, sig, draining=state.draining is not None)
    if arrival is None:
        # THE INSTRUMENT FAILED, NOT THE RUN. With nothing to classify, this is the
        # "the gate cannot ask" case and the arrival behaves as today; refusing on a
        # broken instrument would make an unkillable runtime out of a bug.
        logger.warning(
            "session runtime: %s arrived and could not be paired (pid %d); no sanction "
            "could be evaluated, so this arrival is handled as before",
            sig.name,
            os.getpid(),
        )
    elif directory is not None and not _signal_is_sanctioned(arrival.entry):
        # NOT appended to ``state.receipts``: that list is described by
        # ``signal_receipt.describe`` as a RECEIPT at exit, and a refusal is a
        # different document (see registry.SIGNAL_REFUSALS_NAME) with a different
        # shape. The exit line reports the tally from ``state.refusals`` instead.
        _record_refusal(directory, arrival)
        _refuse_signal(handle, sig, arrival.run_key, state=state)
        return
    state.receipts.append(_record_signal(directory, arrival))
    # BEFORE THE BRANCH, deliberately: see :func:`_note_signal_cut_off`. The drain
    # branch is not exempt — it waits for the BOUNDARY, and the turn it waits for
    # can be ended by somebody else first.
    _note_signal_cut_off(handle, state.receipts[-1])
    state.trigger.setdefault("why", sig.name)
    if not _work_in_flight(handle):
        state.stop.set()
        return
    if state.draining is None:
        state.draining = asyncio.ensure_future(
            _drain_for_signal(
                handle,
                runtime,
                state.stop,
                sig_name=sig.name,
                yield_to_owner=_signal_yields_to_owner(arrival),
            )
        )
        return
    logger.info(
        "session runtime: %s repeated while draining; the drain bound is unchanged",
        sig.name,
    )


def _warn_signal_reap(sig_name: str, bound: "_SignalDrainBound") -> None:
    """The one line the bound's expiry writes, on all three wait arms.

    THE WORDS SEPARATE THE TWO CLOCKS the bound can run on, because this is the
    line a reader greps to learn WHY a turn was cut: on a readable session the
    claim is what the clock measured (no progress), and on a reduced handle it
    is the only thing the fallback knows (work still in flight). "drain bound
    (Ns) expired" is the stable, greppable half.
    """
    logger.warning(
        "session runtime: %s drain bound (%.0fs) expired with %s; disposing now",
        sig_name,
        SIGNAL_DRAIN_S,
        "no progress from the work in flight" if bound.gated else "work still in flight",
    )


def _note_signal_spare(sig_name: str, bound: "_SignalDrainBound", at: float) -> None:
    """The spared-but-idle-looking hold, said out loud once per bound of silence.

    A hold that reports NO MOVEMENT for a whole bound while a step is in flight
    is the one state this fix can leave looking idle indefinitely (the step may
    never close). It is not silent by accident: the line names the age and the
    one fact holding it open, so "why has this signalled runtime been alive for
    an hour" is answerable from its own log.
    """
    logger.warning(
        "session runtime: %s is holding for a step in flight with no progress for "
        "%.0fs; the signal drain keeps waiting — only a turn with nothing executing "
        "and nothing moving is reaped",
        sig_name,
        bound.motion_age(at),
    )


def _signal_yields_to_owner(arrival: "_Arrival | None") -> bool:
    """May this signal's drain give way to a prompt the operator sends meanwhile?

    Only for the WAKE SUPERVISOR'S SWEEP: the arrival is paired with a stop
    marker saying ``deliberate: false`` AND ``mechanism: "wake-sweep"``
    (``owned_runtimes.SWEEP_MECHANISM``, staged per candidate by
    ``owned_runtimes._attest_before_signal``). ``control.note_involuntary_stop``
    has two other writers, and both keep today's refusal on purpose (agent
    review round 1 on #4355, R3):

    * ``update._attests`` — a generation prune or an in-place install is about
      to REMOVE OR REPLACE the code tree this process imported from; a fresh
      turn here would lazily import modules that may no longer exist;
    * ``reclaim._attest`` (``RECLAIM_MECHANISM``) — the residency sweep chose
      this runtime to FREE MEMORY; staying resident to serve a prompt defeats
      the act, and the successor serves it once the memory is back.

    A deliberate stop (``lop stop``, an operator's kill with a marker) keeps
    today's refusal too: the operator asked for this session to end, and a later
    prompt is theirs to re-send. An arrival with no marker or no observation also
    keeps today's behaviour — the yield is an exception to the drain, so it needs
    positive evidence. The mechanism is matched as a literal (pinned equal to
    ``SWEEP_MECHANISM`` by a test) so this hot signal path imports nothing.
    """
    entry = getattr(arrival, "entry", None)
    marker = entry.get("stop_marker") if isinstance(entry, dict) else None
    return (
        isinstance(marker, dict)
        and marker.get("deliberate") is False
        and marker.get("mechanism") == _YIELDING_STOP_MECHANISM
    )


#: ``owned_runtimes.SWEEP_MECHANISM``; see :func:`_signal_yields_to_owner`.
_YIELDING_STOP_MECHANISM = "wake-sweep"


def _owner_waits_on_background_hold(handle: object) -> bool:
    """An owner prompt is spooled AND only background work holds the drain open.

    "Background only" is :meth:`ServingSessionHandle.is_conversationally_active`
    answering False: no live turn, no queued prompt, no parked gate — what remains
    of ``is_busy`` is subagents, background jobs and retained tasks. A handle
    without that probe (a reduced host, an older double) answers False, so the
    yield never fires on a guess. The spool read is the same ``peek_inbox`` the
    successor's boot drain consumes, filtered to ``SOURCE_USER`` rows: a peer's
    note or a diverted wake is not someone waiting on the composer.
    """
    active = getattr(handle, "is_conversationally_active", None)
    directory_of = getattr(handle, "_session_directory", None)
    if not callable(active) or not callable(directory_of):
        return False
    try:
        if active():
            return False
        directory = directory_of()
        if not isinstance(directory, Path):
            return False
        from local_operator.session.runtime.inbox import (
            SOURCE_USER,
            inbox_path,
            peek_inbox,
        )

        if not inbox_path(directory).exists():
            return False
        return any(line.source == SOURCE_USER for line in peek_inbox(directory))
    except Exception:  # noqa: BLE001 — an unreadable probe keeps the drain as it was
        logger.debug("could not read whether an owner prompt is waiting", exc_info=True)
        return False


def _owner_turn_live(handle: object) -> bool:
    """Is a conversational turn running? A probe that cannot answer says no."""
    active = getattr(handle, "is_conversationally_active", None)
    if not callable(active):
        return False
    try:
        return bool(active())
    except Exception:  # noqa: BLE001 — unknown keeps the bound's own verdict
        return False


def _background_holders(handle: object) -> str:
    """What the operator was waiting behind, e.g. "1 subagent, 2 background jobs"."""
    session = getattr(handle, "_session", None)
    parts: list[str] = []
    try:
        subagents = int(session.running_subagents())  # type: ignore[union-attr]
    except Exception:  # noqa: BLE001 — a count for a log line only
        subagents = 0
    try:
        manager = getattr(session, "jobs", None)
        jobs = sum(
            1
            for job in (manager.list() if manager is not None else [])
            if getattr(job, "status", None) == "running" and getattr(job, "type", None) != "task"
        )
    except Exception:  # noqa: BLE001
        jobs = 0
    if subagents:
        parts.append(f"{subagents} subagent{'s' if subagents != 1 else ''}")
    if jobs:
        parts.append(f"{jobs} background job{'s' if jobs != 1 else ''}")
    return ", ".join(parts) or "background work"


async def _yield_signal_drain_to_owner(handle: object, sig_name: str) -> bool:
    """Let the operator's waiting prompt run HERE instead of behind a subagent.

    THE INCIDENT (2026-11-20, session e6883d17d1a3). An upgrade's supervisor
    restart swept its runtimes with SIGTERM (fixed at the source in
    ``wakes/supervisor._stop_is_build_restart``). This runtime was mid-turn, so it
    drained; the turn ended at 14:31:17, but a subagent kept ``is_busy`` true and
    kept reporting progress, so ``_SignalDrainBound`` never reaped. The operator's
    prompt (14:32:51) and "Continue" (14:38:18) were spooled for a successor that
    could not boot until this process exited (14:39:33) — the app showed only
    "waiting for the agent" for ~7 minutes, and nothing bounded the wait: a
    subagent that keeps stepping holds a signal drain for as long as it runs.

    WHY RELEASE THE ADMISSION LATCH, and not the two alternatives:

    * cutting the drain short (``stop.set()``) disposes the subagent mid-flight —
      in-process work the drain exists to protect — to serve a prompt that could
      simply run alongside it;
    * leaving the hold and only publishing a better status still makes the
      operator wait an unbounded time for a stop nobody asked for.

    So this does what ``_abandon_move`` does for a build handover that cannot reach
    idle: ``end_drain`` lifts the refusal (and restores wake/job delivery), and
    ``_drain_inbox_into`` runs the spooled owner prompt on THIS runtime. The
    DEPARTURE IS NOT REVOKED, which is the property ``_drain_for``'s comment
    guards ("a silent revocation of a termination signal"): the drain object and
    the ``leaving`` phrase stay, ``_drain_for`` still commits ``begin_retire`` at
    the first idle instant, and ``_SignalDrainBound`` still reaps a hold that goes
    silent once the owner's turn has ended (never mid-turn: see the caller). The
    gates ``_refuse_gates`` closed are reopened, because the operator is now
    there to answer them. The signal is honoured late, never ignored.

    ONCE PER DRAIN (the caller's ``yielded``): ``begin_drain`` is not re-taken,
    for the reason ``_abandon_move`` records — a second retire re-diverts wakes
    the first one already reserved. Messages that arrive after the release are
    admitted directly, so the operator's next prompt never spools either.

    Returns whether the latch was released; a handle without ``end_drain`` (a
    reduced host) keeps today's hold.
    """
    end_drain = getattr(handle, "end_drain", None)
    if not callable(end_drain):
        return False
    try:
        released = bool(end_drain())
    except Exception:  # noqa: BLE001 — a failed release keeps the hold, never crashes the drain
        logger.warning("session runtime: could not release the %s drain latch", sig_name)
        return False
    if not released:
        return False
    # The drain closed every gate when it latched (``_refuse_gates``), so the
    # operator's turn would otherwise run with each approval silently denied and
    # each ask answered "escaped" — worse than the wait this removes (agent
    # review round 1 on #4355, R1). The operator is present now, so a card can be
    # answered; a parked card reads as a step in flight, which the bound SPAREs.
    reopen = getattr(handle, "reopen_gates_after_yield", None)
    if callable(reopen):
        try:
            reopen()
        except Exception:  # noqa: BLE001 — the prompt still runs; its gates just stay refused
            logger.warning("session runtime: could not reopen gates after the %s yield", sig_name)
    logger.warning(
        "session runtime: %s drain was held only by %s while an owner prompt waited; "
        "running the prompt here and leaving at the first idle instant (unattended "
        "stop, departure still committed)",
        sig_name,
        _background_holders(handle),
    )
    await _drain_inbox_into(handle)
    return True


async def _drain_for_signal(
    handle: object,
    runtime: object,
    stop: asyncio.Event,
    *,
    sig_name: str,
    yield_to_owner: bool = False,
) -> None:
    """Leave after a termination signal — at the next boundary, or when it goes silent.

    Called by ``amain``'s signal handler INSTEAD of ``stop.set()`` when
    :func:`_work_in_flight` is true. It is the fix for the asymmetry the
    2026-09-14 incident measured: the reaper refused to exit while a turn was in
    flight, and the signal handler disposed anyway, so a broadcast SIGTERM
    destroyed work the very same process had just decided not to disturb.
    SIGTERM is catchable and already handled on this loop, so the receiver can
    afford to be the polite one — which is the whole point: the sender of a
    sweep is unnamed and cannot be taught manners, while this process always
    knows whether it is mid-turn.

    IT COMMITS THROUGH :func:`_commit_to_leaving`, the same seam the
    build-replaced drain commits through, so a signalled runtime is in ONE state
    and every surface reports that state the same way: the ``retiring`` frame
    carries ``draining=True`` for the app, and the same call publishes the
    phrase the fleet surfaces read. What the two triggers do differently is the
    bound this function imposes — the build drain waits on its work alone.

    Three properties, each load-bearing:

    * THE WAIT IS BOUNDED BY SILENCE, NOT BY THE CLOCK (2026-10-01, wave C).
      ``types.SIGNAL_DRAIN_S`` no longer caps the wait itself — it caps how long
      the work may show NO PROGRESS while the runtime waits: no movement
      reported (:func:`_work_motion`) AND no step executing
      (:func:`_step_in_flight`) for the whole bound disposes the runtime
      exactly as expiry always did, where a turn that keeps moving or
      executing is NEVER cut by the bound, however long it runs, and leaves at
      its boundary. :class:`_SignalDrainBound` carries the full rule, the
      reduced-host fallback that keeps the old deadline, the stated residuals,
      and why there is no second wall-clock ceiling (SIGKILL is the unrefusable
      stop). The boundary is re-checked every ``REAP_CHECK_S``, so the wait
      ends at the FIRST tick after the work finishes.

    * THE COMMIT IS SAFE TO TAKE NOW, and PR #1108 is what made it so.
      ``begin_drain`` refuses new admissions and spools peer messages without
      touching the turn in flight, and it deliberately does NOT write the
      cut-off cause — that is ``begin_retire``, which :func:`_drain_for` reaches
      only at the boundary. A turn that finishes inside the window therefore
      cannot be relabelled an error. Round 1 had to announce at the boundary
      instead of committing at the signal, because the only latch that existed
      then did both jobs at once.

      WHICH latch that argument is about is worth spelling out, because only one
      of the two conceivable spellings could do that harm. Calling
      ``begin_retire`` BEFORE the wait would latch NOTHING: it returns ``False``
      the moment ``may_refresh()`` is non-empty, and ``may_refresh()`` reports
      ``"busy"`` whenever ``is_busy()`` is true (``serving.py``) — which is
      precisely the case this function exists for, since a signal only reaches
      here with work in flight. That spelling is harmless rather than correct,
      and saying so is not pedantry: it looks like the fix, and a reader who
      "simplified" the boundary latch into it would silently lose the cut-off
      cause for a turn the bound really does destroy. The hazard belongs to a
      latch that writes the cause directly (``note_cut_off`` plus
      ``_retiring_cause``), which is the one this path still does not take.

      What the early commit costs is stated rather than hidden: work that
      arrives mid-drain is refused (``prompt``) or spooled for the successor
      (``peer_message``) — the same behaviour the build drain has, from the same
      latch — where round 1 admitted it and cut it if the bound expired. And a
      refusal is only honest if the operator was told, which is why the commit
      announces the moment it is taken.

    * ON THE BOUND'S EXPIRY (a stalled clock, not a deadline) THE DISPOSAL IS
      THE ORDINARY ONE: no second announcement and no
      clean-exit convergence, so the dispose rung notes ``runtime-shutdown`` for
      the turn it aborts — the token this drain's own latch carries, so a turn
      is classified identically whether the drain expired or never ran. Say so
      HERE rather than at the exit line, because the fact that matters
      afterwards is that the BOUND cut this turn and not the signal.

    * THE PENDING EXIT IS PUBLISHED *BEFORE* THE WAIT, unlike the retirement
      latch — and the two are deliberately not the same moment. The latch is a
      statement about a turn's OUTCOME (it brands the next end), so it must wait
      for the boundary; ``leaving`` is a statement about the PROCESS (a signal
      arrived and is being honoured), which is already true the instant this
      function starts. Publishing it here is what makes the drain visible at
      all: without it a signalled-but-working runtime spends up to
      ``SIGNAL_DRAIN_S`` looking like an ordinary busy one on every surface an
      operator reads, and the natural remedy for "it is still working" — a
      plain ``lop stop`` — cuts the very turn the drain is finishing (U1/U2, PR
      #1141). See ``SessionRecord.leaving``; ``lop stop`` refuses on it too.

    ONE GAP IS DELIBERATE and is stated rather than closed: the predicate is
    read above and then ``announce_retiring`` is awaited, so a ``prompt``
    landing inside that window is admitted before ``begin_drain`` — the latch
    adjacent to the announce — starts refusing. What protects a turn taken
    through that gap is the BOUNDARY latch, not a second read here: ``_drain_for``
    re-reads the idle gate immediately before ``begin_retire`` (through
    ``_idle_for_refresh``, the same ``may_refresh`` gate the reaper samples) and
    skips the commit when work arrived, so such a turn is normally WAITED OUT and
    ``stop.set()`` cuts it only once the work has shown no progress for
    ``SIGNAL_DRAIN_S`` — the same progress clock every arm of this function runs
    on (pinned by
    ``test_process_refresh.py::test_work_arriving_after_the_announce_keeps_the_runtime``).
    Re-reading the gate at the announce would not close the window — the signal
    has already decided that this process leaves, so a re-read could only relabel
    a cut, never save the turn — and the re-read that DOES matter is the one at
    the boundary, where it can still refuse the exit. So the window stays,
    bounded by one socket write, and the label stays honest
    (``runtime-shutdown``).

    The signal name is passed for the log only; the disposal itself stays where
    it is and in the order it already had — ``amain`` owns deny -> dispose ->
    aclose, and this function only decides WHEN ``stop`` is set.
    """
    # ``time.monotonic`` rather than ``loop.time``: the bound's clock and its
    # reduced-host deadline are compared against a clock nobody can move, and
    # the reaper's own waits use this one.
    bound = _SignalDrainBound(handle, time.monotonic())
    logger.info(
        "session runtime: %s arrived with work in flight; leaving at the next boundary "
        "(disposing only if the turn stops making progress for %.0fs)",
        sig_name,
        SIGNAL_DRAIN_S,
    )
    if getattr(handle, "_draining", False) and not stop.is_set():
        # The signal decides that this process ends; a gate parked on a person
        # would hold the progress bound off forever (see ``_refuse_gates``).
        _refuse_gates(handle, sig_name)
        # A departure is ALREADY committed to — the build on disk was replaced
        # first — so its own call site owns the exit and this signal adds only
        # the one thing that path does not have: a bound, judged on PROGRESS
        # (``_SignalDrainBound``) rather than on wall clock. Waiting on
        # ``stop`` rather than on the work is what keeps the two from racing
        # into ``_clean_exit``; the drain the reaper is running sets it.
        while not stop.is_set():
            at = time.monotonic()
            verdict = bound.sample(handle, at)
            if verdict == _SignalDrainBound.REAP:
                break
            if verdict == _SignalDrainBound.SPARE:
                _note_signal_spare(sig_name, bound, at)
            await asyncio.sleep(REAP_CHECK_S)
        if not stop.is_set():
            _warn_signal_reap(sig_name, bound)
            stop.set()
        return
    # ``leaving=`` is how the pending exit reaches the fleet surfaces, and the
    # seam is the ONLY writer of both halves of that fact: it publishes the
    # phrase on the record and sends the ``draining=True`` frame in one call, so
    # no surface can report a drain another surface does not (see
    # ``RuntimeServer.announce_retiring``). Best-effort inside that call: a
    # record that could not be rewritten must not stop a runtime from honouring
    # the signal it was given.
    drain = await _commit_to_leaving(
        handle,
        runtime,
        stop,
        label=_SIGNAL_DRAIN_REASON,
        reason=f"leaving after {sig_name}",
        detail=f"{sig_name}: drained to the end of the turn in flight",
        loaded=_drain_loaded_label(runtime),
        cause=SIGNAL_DRAIN_CAUSE,
        leaving=LEAVING_ON_SIGNAL,
        # The detail is the whole parenthetical on this trigger — a signal makes
        # no claim about any build — so it is carried as the one phrase the
        # exit re-renders, with no boot stamp (:func:`_drain_detail_at_exit`
        # then asserts no pair, which is what this path means).
        reasons=(f"{sig_name}: drained to the end of the turn in flight",),
    )
    if drain is not None:
        # AFTER the latch, never before: only a runtime that has committed to
        # leaving may answer its gates on the operator's behalf.
        _refuse_gates(handle, sig_name)
    if drain is None:
        if stop.is_set() or getattr(handle, "_disposing", False):
            # An exit is already under way and owns the ordering; a second
            # ``stop.set()`` here would only be noise.
            return
        # NO LATCH ON THIS HANDLE (a reduced host or a test double). The old
        # fallback, kept because the guarantee it buys is the point of this
        # function: wait the work out, bounded BY THE SAME PROGRESS CLOCK,
        # announcing nothing — a runtime that never latched has nothing to
        # refuse, so there is no handover to advertise — and let the disposal
        # own the exit.
        while _work_in_flight(handle):
            at = time.monotonic()
            verdict = bound.sample(handle, at)
            if verdict == _SignalDrainBound.REAP:
                break
            if verdict == _SignalDrainBound.SPARE:
                _note_signal_spare(sig_name, bound, at)
            await asyncio.sleep(REAP_CHECK_S)
        if _work_in_flight(handle):
            _warn_signal_reap(sig_name, bound)
        stop.set()
        return
    yielded = False
    while True:
        if await _drain_for(drain, handle, runtime, stop):
            return
        if stop.is_set():
            return
        # See :func:`_yield_signal_drain_to_owner`: once per drain, only for an
        # unattended sweep, and only while nothing but background work holds it.
        # Not on a lost install: yielding goes back to SERVING on it.
        if (
            yield_to_owner
            and not yielded
            and not (_install_watch is not None and _install_watch.gone())
            and _owner_waits_on_background_hold(handle)
        ):
            yielded = await _yield_signal_drain_to_owner(handle, sig_name)
        at = time.monotonic()
        verdict = bound.sample(handle, at)
        if verdict == _SignalDrainBound.REAP and yielded and _owner_turn_live(handle):
            # After the yield, ANY active conversational turn holds off the
            # silence bound (``_owner_turn_live`` reads
            # ``is_conversationally_active``, so a wake- or peer-driven turn
            # counts too, not only the operator's prompt). The case it exists
            # for is the operator's turn: a long parent-only provider request
            # moves neither progress signal (the bound's documented blind spot),
            # and before the yield this prompt would have run uncut on the
            # successor (agent review round 1 on #4355, R2). The width is
            # bounded: every turn ends, and ``_drain_for`` still retires at the
            # first idle instant. Mirrors ``_abandon_move`` keeping serving; the
            # bound applies again once no turn is active.
            verdict = _SignalDrainBound.WAIT
        if verdict == _SignalDrainBound.REAP:
            break
        if verdict == _SignalDrainBound.SPARE:
            _note_signal_spare(sig_name, bound, at)
        await asyncio.sleep(REAP_CHECK_S)
    _warn_signal_reap(sig_name, bound)
    stop.set()


def _refuse_gates(handle: object, sig_name: str) -> None:
    """Settle parked approvals/asks once a signal has committed this runtime to leave.

    A gate-parked call is an EXECUTING step to :func:`_step_in_flight` (its tool
    batch is open while it waits), so :class:`_SignalDrainBound` never sees the
    silence it cuts on, and the published "cut if silent 2 min" was false for
    exactly the state a headless node gets stuck in (agent review round 1 on
    #3028, M1). Denying here — the socket stop's and a timeout's answer — lets
    the turn reach its boundary and the drain end it. Chosen over "do not count
    a parked gate as executing" because that would still hold the process for
    the whole bound and then cut the turn, where denying ends it at once with
    the model told the call did not run. Best-effort: a handle without the hook
    (an older host, a test double) keeps today's behaviour.
    """
    refuse = getattr(handle, "refuse_gates_for_exit", None)
    if not callable(refuse):
        return
    try:
        denied = refuse()
    except Exception:  # noqa: BLE001 — the drain still runs; it is only slower
        logger.warning("session runtime: could not settle parked gates on %s", sig_name)
        return
    if denied:
        logger.info(
            "session runtime: %s settled %d parked gate(s) as refused; nobody can answer "
            "them before this process exits",
            sig_name,
            denied,
        )


def _resume_consumed_ids(directory: Path) -> set[str]:
    """Inbox/job ids a predecessor already delivered, from the checkpoint record.

    The successor reads this ONCE at boot (before it listens) so a row the
    predecessor already delivered is not delivered a second time. Unreadable,
    absent, deferred or non-resumable ⇒ empty: the rows are delivered normally,
    because unknown is not permission to suppress a delivery.
    """
    try:
        from local_operator.service_handoff import resumable
        from local_operator.session.transcript import (
            CHECKPOINT_CUSTOM_TYPE,
            read_latest_custom,
        )

        record = read_latest_custom(directory, CHECKPOINT_CUSTOM_TYPE)
    except Exception:  # noqa: BLE001 — unreadable is not permission to filter
        return set()
    if not resumable(record):
        return set()
    consumed = record.get("inbox_consumed_ids") if record else None
    if not isinstance(consumed, list):
        return set()
    return {item for item in consumed if isinstance(item, str) and item}


async def _drain_inbox_into(
    handle: object,
    *,
    live: bool = False,
    allow_job_followup: bool = True,
    out: dict[str, Any] | None = None,
) -> int:
    """Deliver every row this pass can; ``out`` reports what it left behind.

    ``out`` (optional, mutable) is filled in for callers that must tell a
    DEFERRED row from an idle inbox: ``deferred`` counts the rows a live pass
    intentionally left in the file (``_LeaveQueued``: the owner still holds
    this ``command_id`` mid-admission, or a turn is in flight) and
    ``deferred_reason`` names why. Those rows are waiting on something that
    changes by itself, so a poller must look again on its normal cadence
    instead of treating the unchanged file as settled work (see
    ``_watch_live_inbox``). ``unclaimed`` is set instead when the pass never
    looked at the file at all (``reentry``: a batch is already active in this
    task; ``reader_busy``: another runtime holds the reader lease), so an empty
    ``out`` always means "looked and found nothing to deliver".
    """
    from local_operator.session.runtime.inbox import (
        claim_read_batch_or_defer,
        settle_read_batch,
        try_enter_read_batch,
    )

    directory = getattr(
        getattr(getattr(handle, "_session", None), "transcript", None), "directory", None
    )
    if directory is None:
        return 0
    batch = try_enter_read_batch(directory)
    if batch is None:
        if out is not None:
            out["unclaimed"] = "reentry"
        return 0  # nested queue-task reentry: no lease, settle or one-shot change
    error: BaseException | None = None
    delivered = 0
    try:
        if await claim_read_batch_or_defer(batch):
            delivered = await _drain_inbox_into_claimed(
                handle, batch, live=live, allow_job_followup=allow_job_followup, out=out
            )
        elif out is not None:
            out["unclaimed"] = "reader_busy"
    except BaseException as exc:
        error = exc
    await settle_read_batch(batch, error, cwd=str(getattr(handle, "_desktop_cwd", "") or ""))
    return delivered


async def _drain_inbox_into_claimed(
    handle: object,
    batch,
    *,
    live: bool = False,
    allow_job_followup: bool = True,
    out: dict[str, Any] | None = None,
) -> int:
    """Deliver every message spooled while this session was cold. Count sent.

    Also the handover path: the same file is where a DRAINING runtime spools what
    arrives while it finishes (``serving._spool_for_successor``), so this drains
    both "nothing was running" and "what was running had already committed to a
    replaced build".

    Called from :func:`amain` after the session exists and before the control
    socket listens — see the call site for why that ordering is the delivery
    guarantee rather than an implementation detail.

    Delivery honours the row's ``wake`` and NEVER its ``mode`` (``mailbox``
    either way — see ``serving._spool_for_successor`` for why a boot cannot
    honour a steer, and why the row keeps it anyway): a row
    spooled by a runtime that was leaving a replaced build carries what its
    sender asked for, and a wake — a fired alarm, or a peer ``send --wake`` —
    asked for a TURN. Delivering it as a quiet note would keep the message and
    never do the work, which for a recurring automation is the "scheduled work
    silently not running" shape this drain exists to avoid (review round 1,
    MINOR 3). Rows written before the field existed read as notes, unchanged.

    THE ROW'S ``source`` DECIDES WHO IS SPEAKING, and the two are delivered by
    different paths on purpose. A ``SOURCE_USER`` row is the OWNER's own prompt,
    which a draining runtime spooled instead of refusing: it is run through
    ``handle.prompt`` — the ordinary admission, on the build that is taking
    over — because the alternative (``receive_peer_message``) wraps the user's
    own words in a peer-session provenance envelope for the model and paints a
    ``peer`` card for a message the user typed in this session. Held-job
    references are local obligations, never sent to the peer admission path.

    Best-effort per message: one malformed or rejected row must not stop the
    rest, and none of it may prevent the runtime from starting.
    """

    session = getattr(handle, "_session", None)
    directory = getattr(getattr(session, "transcript", None), "directory", None)
    if session is None or directory is None:
        return 0
    # AN UNENGAGED SESSION KEEPS ITS PEER SPOOL — BUT NOT THE OWNER'S OWN WORDS.
    # Rows can reach this inbox from a sender on an older build (one whose record
    # read is absent-as-``True``) or from before any record existed, and draining
    # THEM HERE would put a peer row at the head of a conversation its owner has not
    # started — the boot drain runs before the socket listens, which is also before
    # the owner's first turn. Leaving those rows alone is what makes the delivery
    # happen instead at that first turn (``Session._drain_spooled_peer_inbox``, once
    # the owner IS engaged), and THAT drain runs after the turn's own messages are
    # durable, so the deferred rows land behind the owner's opening prompt rather
    # than opening the history (review round 1, F-2: an earlier revision of this
    # comment claimed that ordering while the drain still ran at the top of the turn
    # pipeline).
    #
    # A ``SOURCE_USER`` ROW IS NOT THAT CASE, AND THE GATE USED TO TREAT IT AS ONE
    # (agent review round 1, MAJOR 2). Those rows exist for exactly one reason: the
    # OWNER typed them into a session whose runtime was moving, and the receipt they
    # hold says the next runtime will run them. A session with no durable history is
    # not a session nobody engaged — it is the PRISTINE case this drain's own
    # callers name (``_should_refresh``: "a pristine stale runtime is the cheapest
    # refresh there is") — so gating them out left the message in the file with
    # nothing to run it: the runtime served on, idle, and the owner had to type a
    # second message before the first was delivered by the once-per-lifetime
    # first-turn drain. On the SUCCESSOR arm the same gate meant a record that said
    # ``updated`` while the message it was updated FOR was unrunnable.
    #
    # So the gate is scoped to the rows it was written for, and the peer rows are put
    # BACK rather than dropped: ``drain_inbox`` empties the file by contract, so a
    # reader that discards what it will not deliver has destroyed it.
    from local_operator.session.runtime.engagement import (
        TRANSCRIPT_FILENAME,
        durable_conversation_path,
    )
    from local_operator.session.runtime.inbox import (
        SOURCE_HELD_JOB_RESULT,
        SOURCE_USER,
        admit_batch_row,
    )

    requires_engagement = not durable_conversation_path(directory / TRANSCRIPT_FILENAME)
    entries = batch.delivery_rows()
    ordinals = {id(line): indices for indices, line in entries}
    lines = [line for _, line in entries]
    # Coalescing is structural and already done by batch.delivery_rows, which
    # keeps the raw ordinals each delivered row covers.
    # SUCCESSOR RESUME (ready-successor handoff). A checkpointed move may have
    # already delivered some spooled rows on the predecessor; the record's
    # ``inbox_consumed_ids`` is the durable "delivered once" set. Dropping those
    # rows here is what makes delivery exactly-once across the swap rather than
    # at-least-once. Unreadable/absent/deferred ⇒ no filtering (the rows are
    # delivered normally), matching the rule that unknown is not permission to
    # change behaviour. Read BEFORE the deferral split so the deferral writes
    # back only what it will not deliver.
    consumed = _resume_consumed_ids(directory)
    if consumed:
        for line in lines:
            if (getattr(line, "message_id", "") or "") in consumed:
                batch.handled.update(ordinals[id(line)])
        lines = [line for line in lines if (getattr(line, "message_id", "") or "") not in consumed]
    job_hints = [line for line in lines if line.source == SOURCE_HELD_JOB_RESULT]
    lines = [line for line in lines if line.source != SOURCE_HELD_JOB_RESULT]
    if job_hints:
        # Register before ordinary admissions: a typed prompt or wake can
        # already carry these cards, in which case no fallback turn is owed.
        session.track_held_job_results(line.message_id for line in job_hints)
    if requires_engagement:
        keep = [
            line
            for line in lines
            if getattr(line, "source", "") != SOURCE_USER
            and getattr(line, "custom_type", "") != "profile_save_result"
        ]
        lines = [
            line
            for line in lines
            if getattr(line, "source", "") == SOURCE_USER
            or getattr(line, "custom_type", "") == "profile_save_result"
        ]
        if not lines and not job_hints:
            logger.info(
                "inbox drain deferred for %s: no durable history yet, so the person has "
                "not engaged this session; %d row(s) stay for the first turn",
                directory,
                len(keep),
            )
            # AND THE RAISE OBLIGATION GOES WITH THE DEFERRAL (review round 1,
            # R1-10). Every runtime raised for this record would boot, defer the
            # same rows and exit — real work, hourly, that delivers nothing,
            # because the one thing that would deliver them is the owner's first
            # turn. The rows stay in the spool (touch nothing else here) and that
            # turn still drains them, which is the deferral the sender's receipt
            # describes.
            batch.drop_after_release = True
            return 0
    probed = getattr(handle, "receive_peer_message", None)
    if not lines and not job_hints:
        return 0
    # Imported HERE, like the server import lower in this module: the server
    # imports this file at module scope, so a top-level import would close a
    # cycle (and the drain is the only caller).
    from local_operator.session.runtime.server import (
        receives_bridge_meta,
        receives_custom_type,
        receives_message_id,
    )

    receive = cast(Callable[..., Awaitable[str]], probed)
    delivered = 0
    # Rows of ONE batch carrying the same owner ``command_id``, which the
    # ``drain_inbox`` contract makes reachable: the file is emptied by a read,
    # so a crash between the read and its receipt re-delivers the batch, and a
    # client retry can spool the same message twice. The durable index is the
    # authority for the turn arm (see ``_run_owner_prompt``); this covers the
    # rows whose delivery has not reached the transcript yet, i.e. one queued
    # behind another in THIS loop.
    seen_owner_ids: set[str] = set()
    hold_owner_prompts = False
    for line in lines:
        owner_row = getattr(line, "source", "") == SOURCE_USER
        # Not live-only: a non-live pass on a LISTENING runtime (the signal
        # yield, an update's drain-back) can now hold a row back too (see the
        # reservation guard in ``_run_owner_prompt``), and a row behind it must
        # not overtake it. A boot pass never sets the flag, so it is unchanged.
        if owner_row and hold_owner_prompts and getattr(line, "mode", "") != "steer":
            if out is not None:
                out["deferred"] = int(out.get("deferred", 0)) + 1
            continue
        try:
            if getattr(line, "custom_type", "") == "profile_save_result":
                await admit_batch_row(
                    batch,
                    ordinals[id(line)],
                    session.receive_profile_save_result(getattr(line, "message_id", "") or ""),
                )
            elif owner_row:
                await admit_batch_row(
                    batch,
                    ordinals[id(line)],
                    _run_owner_prompt(handle, line, seen=seen_owner_ids, live=live),
                )
            elif callable(probed):
                fields: dict[str, Any] = {
                    "mode": "mailbox",
                    "wake": bool(getattr(line, "wake", False)),
                    "sender": line.sender,
                }
                # THE PEER PATH'S IDENTITY, which this file's own note below used
                # to say did not exist. A handle from before the carriage does
                # not take the keyword and keeps today's at-least-once behaviour.
                # The probe is the server's own helper, asked of the HANDLE, so
                # the drain and the dispatch cannot drift on what "takes the
                # keyword" means.
                if receives_message_id(handle):
                    fields["message_id"] = getattr(line, "message_id", "") or None
                # The declared PROVENANCE kind rides the same probe discipline:
                # only a live spool row carries one, only a handle whose literal
                # signature takes it receives it, and the serving boundary
                # re-validates before anything stamps it. Rows an older build
                # wrote have no key and read as "" — never forwarded.
                if receives_custom_type(handle):
                    fields["custom_type"] = getattr(line, "custom_type", "") or None
                # The internal bridge LOCATOR (H5 F3) rides the same probe
                # discipline: only a live spool row carries one, only a
                # handle whose literal signature takes it receives it, and
                # the drain (TB-09) AND the serving boundary validate before
                # anything forwards it. Rows an older build wrote have no key
                # and read as {} — never forwarded, never treated as
                # authority.
                if receives_bridge_meta(handle):
                    candidate = getattr(line, "bridge_meta", {}) or None
                    if candidate is not None:
                        # TB-09: the drain hop validates the locator ITSELF — a
                        # malformed block is dropped here (the row still
                        # delivers as a plain peer message) so no downstream
                        # hop can be asked to trust it.
                        from local_operator.harness.message_types import (
                            validate_bridge_meta,
                        )

                        try:
                            candidate = validate_bridge_meta(candidate)
                        except ValueError:
                            logger.warning(
                                "spool drain: invalid bridge_meta dropped", exc_info=True
                            )
                            candidate = None
                    fields["bridge_meta"] = candidate
                await admit_batch_row(batch, ordinals[id(line)], receive(line.text, **fields))
            else:
                raise RuntimeError("this handle cannot receive a spooled peer message")
            delivered += 1
        except _LeaveQueued as leave:
            # Left for a later pass (see ``_run_owner_prompt``). Every LATER
            # owner prompt row stays too, so the queue keeps its FIFO order: a
            # row behind a held one must not overtake it (PR #3447 UX U3).
            hold_owner_prompts = True
            if out is not None:
                out["deferred"] = int(out.get("deferred", 0)) + 1
                if not out.get("deferred_reason"):
                    out["deferred_reason"] = leave.reason or "queued"
            continue
        except Exception:  # noqa: BLE001 — one bad row is not the others' problem
            # THE ROW GOES BACK. ``drain_inbox`` empties the file by contract, so a
            # delivery that raises has already consumed the message: without this the
            # operator's text is destroyed by a failure INSIDE this process, with the
            # receipt they hold still promising the successor would run it (agent review
            # round 1, MINOR 5 — measured: the row is consumed, ``_run_owner_prompt``
            # raises, and only an ERROR line in a log says so). Re-spooling is safe to
            # repeat because delivery is idempotent by the durable command index
            # (``_run_owner_prompt``) and ``inbox``'s contract is at-least-once.
            #
            # FOR A PEER ROW THE IDENTITY IS NOW ON THE WIRE (agent review round 2,
            # NIT B closed here): ``InboxLine.message_id`` carries the sender's own
            # id, the handle forwards it, and ``receive_peer_message`` dedupes on
            # it — so a peer row whose delivery PERSISTED and then raised is
            # answered as a duplicate instead of appearing a second time. Rows
            # written by an older build have no id and still deliver at-least-once,
            # which remains the deliberate direction (a duplicated note is visible
            # and harmless, a dropped one is neither).
            # Failed/unstarted rows remain in the original journal.
            if owner_row:
                # LOUDER, AND FOR A DIFFERENT REASON: the owner's message is
                # the one whose receipt already told the user it would run, and
                # it is in no transcript but this spool's — so a swallowed row
                # is a message destroyed while the runtime said it was kept
                # (QA round 1, Q-1). The row is named by its own id so an
                # operator can find it.
                logger.error(
                    "spooled OWNER message %s could not be delivered",
                    getattr(line, "command_id", "") or "<no id>",
                    exc_info=True,
                )
            else:
                logger.warning("spooled message could not be delivered", exc_info=True)
    if job_hints:
        from local_operator.paths import config_dir
        from local_operator.wakes.spooled import (
            SpoolWriteError,
            await_spool_write,
            note_attempt,
            spooled_turn_due,
        )

        root = config_dir()
        invalid: set[str] = set()
        pending = [
            line.message_id
            for line in job_hints
            if not session.held_job_result_settled(line.message_id)
        ]
        # Real admissions get first refusal. The same persisted deadline gates
        # this fallback whether invoked by the watcher or the pre-retire pass.
        try:
            if (
                pending
                and allow_job_followup
                and not hold_owner_prompts
                and not _turn_in_flight(handle)
                and await asyncio.to_thread(spooled_turn_due, root, directory.name)
            ):
                invalid = cast(
                    set[str],
                    await admit_batch_row(batch, (), session.resume_held_job_results(pending)),
                )
        except SpoolWriteError:
            # The provider boundary records its own failures, including ones
            # from a real prompt. Count a reconciliation fault only if no
            # earlier attempt already deferred the obligation.
            if await asyncio.to_thread(spooled_turn_due, root, directory.name):
                await await_spool_write(
                    note_attempt,
                    root,
                    directory.name,
                    error="held job-result handoff is still owed",
                )
            logger.warning("held job-result handoff could not be reconciled", exc_info=True)
        finally:
            # Keep only the exact unseen references, including when a cancelled
            # lease still joined an admission that received a partial receipt.
            for line in job_hints:
                if line.message_id in invalid or session.held_job_result_settled(line.message_id):
                    batch.handled.update(ordinals[id(line)])
                    delivered += 1
    if delivered:
        logger.info("delivered %d spooled message(s) at open", delivered)
    # THE DRAIN THAT EMPTIES THE SPOOL RETIRES THE OBLIGATION (``wakes.spooled``):
    # the rows are delivered, so nothing is owed any more, and the record would
    # otherwise leave the supervisor raising a runtime for a session with nothing
    # to run. Placed AFTER the loop rather than in a wrapper so the deferral
    # branch above keeps its own, opposite, decision.
    return delivered


class _LeaveQueued(Exception):
    """A LIVE pass leaves this row in the inbox, untouched, for a later pass.

    Raised instead of delivering, so ``admit_batch_row`` never marks the row
    handled and ``commit_inbox_batch`` never deletes it. Not a failure: the
    drain counts it as neither delivered nor failed and logs nothing.

    ``reason`` names WHAT the row is waiting on, for the poller: the owner's
    own in-flight admission still holds the row's ``command_id``
    (``owner_reserved``), a turn holds the session (``turn_in_flight``), or a
    live prompt was refused behind a turn this pass could not steer into
    (``turn_in_flight_refused``). Every one of those is a condition that
    changes WITHOUT the inbox file moving, which is why a deferred row must
    keep the live watcher polling (2026-12-29 14:19 incident).
    """

    def __init__(self, reason: str = "queued") -> None:
        super().__init__(reason)
        self.reason = reason


def _turn_in_flight(handle: object) -> bool:
    """Whether a TURN holds this session right now (not jobs, not subagents).

    The live drain's hold-back gate (PR #3447 review m2, UX U3/U4). A queued
    PROMPT delivered while a turn runs would be admitted with
    ``wait_for_turn=True``: the inbox read lease would be held for the whole
    turn (a concurrent rewrite then fails the commit and re-delivers legacy
    rows), and the message would sit in the handle's in-memory backlog, where an
    Esc-stop can take it with the stopped work. Left in the inbox instead, it
    stays durable, keeps its FIFO place, survives the stop, and is admitted on
    the first tick after the turn ends, when admission is an immediate append.
    Deliberately narrower than ``is_busy``: a background job or a running
    subagent is not a turn, and a socket prompt would not wait for one either.
    """
    session = getattr(handle, "_session", None)
    if getattr(session, "is_streaming", False):
        return True
    lock = getattr(session, "_turn_lock", None)
    if lock is not None and lock.locked():
        return True
    return bool(getattr(handle, "_prompt_queue", None))


def _reserved_by_owner(handle: object, command_id: str) -> bool:
    """Whether this runtime holds ``command_id`` as admitted-but-not-durable."""
    reservations = getattr(handle, "_command_reservations", None)
    holds = getattr(reservations, "holds", None)
    if not command_id or not callable(holds):
        return False
    try:
        return bool(holds(command_id))
    except Exception:  # noqa: BLE001 — unknown means leave it: a later boot drain dedupes
        return True


def _spooled_mesh_origin(line: Any) -> dict[str, Any] | None:
    """A spooled line's mesh origin stamp, only when the line is an OWNER row."""
    from local_operator.session.runtime.inbox import SOURCE_USER

    raw = getattr(line, "mesh_origin", None)
    if getattr(line, "source", "") != SOURCE_USER or not isinstance(raw, dict):
        return None
    return dict(raw)


async def _run_owner_prompt(
    handle: object, line: Any, *, seen: set[str], live: bool = False
) -> None:
    """Run one spooled OWNER prompt on this runtime, at most once.

    The continuation of the drain's own promise: a runtime that latched a
    stale-build drain spools the owner's message rather than refusing it
    (``serving.ServingSessionHandle.prompt``), and this is where the successor
    makes good on that — the ordinary admission, through the same ``prompt``
    every front end uses, so the row it writes is the user row it would have
    been and carries the command id the viewer painted it under.

    IDEMPOTENT BY THE DURABLE INDEX, not by this file. ``inbox.jsonl`` is
    emptied by a read, but the SAME message can legitimately be spooled twice
    (a client retried the refused op, a crash landed between the append and its
    receipt) and the identity it carries is the append-only one — so
    ``has_admitted_command`` answers here exactly as it does for a retried wire
    prompt on ``server._already_admitted``. Without this the second row
    appended a second user turn. ``seen`` closes the window the index cannot:
    two rows of one batch carrying the same id, where the first is still
    in flight (its append is behind a turn that is already running) when the
    second is read.

    MID-TURN IS THE ORDINARY CASE HERE, not an edge. The rows are delivered in
    write order and a peer ``mailbox``+``wake`` row DRIVES A TURN, so an owner
    row spooled after one lands while the session is streaming — where
    ``Session.prompt`` rejects outright ("session is already streaming; use
    steer() to inject mid-turn"). That rejection used to be swallowed with the
    message inside it, while the receipt the user got said it would run and the
    boot still counted the row as delivered (QA round 1, Q-1). The owner's own
    words join the turn in flight instead, which is what the sibling first-turn
    drain already does (``Session._run_spooled_owner_prompt``) and the strongest
    thing this process can honestly do with them.

    Raises rather than swallowing: the caller's per-row handler logs it by name
    and moves on.
    """
    prompt = getattr(handle, "prompt", None)
    if not callable(prompt):
        raise RuntimeError("this handle cannot run a spooled prompt")
    run = cast(Callable[..., Awaitable[Any]], prompt)
    command_id = str(getattr(line, "command_id", "") or "")
    if command_id and command_id in seen:
        logger.info("spooled prompt %s is a repeat within this batch; skipping", command_id)
        return
    admitted = getattr(handle, "has_admitted_command", None)
    if command_id and callable(admitted) and admitted(command_id):
        logger.info("spooled prompt already in the transcript; not running it twice")
        return
    if _reserved_by_owner(handle, command_id):
        # THE ROW IS INSURANCE, NOT A MESSAGE TO DELIVER (PR #3447 review B1).
        # ``ServingSessionHandle._admit_steer`` spools every accepted steer BEFORE
        # acknowledging it, and that row is the only durable copy until
        # ``Session._drain_steering`` writes the transcript row at the next
        # boundary (the 2026-10-28 lost-steer fix); a prompt the socket admitted
        # is in the same state until its append. "Delivering" either here was
        # answered "already admitted" and the commit then DELETED the insurance,
        # so a crash before the boundary lost an acknowledged message again. The
        # row is left; whoever makes it durable removes it (``remove_owner_row``),
        # and a successor's boot drain dedupes it by the transcript index if that
        # removal is lost.
        #
        # EVERY PASS, NOT ONLY THE LIVE ONE (QA round 2 on #4355, Q3). Three
        # non-live passes run while the control socket listens: the signal
        # drain's yield (``_yield_signal_drain_to_owner``) and an update's two
        # re-admissions. A socket ``prompt`` that is mid-``_spool_for_successor``
        # has already appended this row but still holds its reservation (it is
        # released only once the append returns), so ``prompt`` below answered
        # "already admitted", the row counted as delivered and the commit
        # deleted it — while the socket prompt went on to tell the operator
        # "queued for the next runtime". Measured: 1 lost prompt in 13 QA runs.
        # Left here instead, the live watcher (``_watch_live_inbox``, which
        # resumes once the drain/update latch is released) runs it on its next
        # tick, after the spool has released the reservation — exactly once,
        # because the durable index dedupes any socket copy. A boot pass holds
        # no reservations (the socket is not listening yet), so it is unchanged.
        raise _LeaveQueued("owner_reserved")
    if live and getattr(line, "mode", "") != "steer" and _turn_in_flight(handle):
        # Held back until the turn ends; see :func:`_turn_in_flight`.
        raise _LeaveQueued("turn_in_flight")
    # REFUSE, DO NOT WAIT: the serving handle now makes an accepted prompt wait
    # out a turn it did not open, and this drain runs before the control socket
    # listens — waiting here would keep the runtime unreachable for a whole
    # wake turn. Asking for the refusal keeps the steer below the answer to a
    # busy session. Probed, as every optional seam on this path is.
    #
    # ``harness_injected`` is the spooled row's structural provenance, carried
    # back to the handle that will mint the durable row: the prompt this drain
    # replays may be harness chrome (the goal judge's continuation is the
    # producer), and a handle that never hears it mints an UNSTAMPED user row
    # the marker-only surfaces paint as the operator's own words. Passed
    # explicitly even when False — that is the legacy reading of an absent
    # field, so a pre-stamp row replays exactly as it did.
    parameters = inspect.signature(run).parameters
    fields: dict[str, Any] = {}
    if "_file_admission" in parameters:
        from local_operator.session.file_provenance import CONTINUATION

        fields["_file_admission"] = CONTINUATION
    if "wait_for_turn" in parameters:
        # The BOOT drain must not wait (the socket is not listening yet; see
        # ``ServingSessionHandle.prompt``). The live pass also opts out:
        # a turn can win the lock after our
        # preflight (the claim uses a worker thread). Its refusal below leaves
        # the row in the inbox for a later pass, never holds this lease across
        # that turn and never turns a queued prompt into an unsolicited steer.
        fields["wait_for_turn"] = False
    if "harness_injected" in parameters:
        fields["harness_injected"] = bool(getattr(line, "harness_injected", False))
    if "owner_typed" in parameters and (getattr(line, "sender", None) or {}).get("remote_origin"):
        fields["owner_typed"] = False
    machine_input = (getattr(line, "sender", None) or {}).get("machine_input") is True
    if machine_input and "machine_input" in parameters:
        fields["machine_input"] = True
    # The mesh origin stamp the predecessor minted rides back onto the row, on an
    # OWNER row only: a peer row's fields are the sender's to choose (M-2).
    mesh_origin = _spooled_mesh_origin(line)
    if "mesh_origin" in parameters and mesh_origin is not None:
        fields["mesh_origin"] = mesh_origin
    # Silent dictation/route input provenance rides the spool row so a queued
    # voice prompt keeps its voice-summary / input-path behaviour on replay.
    # Empty (legacy row) omits the key so the call shape stays unchanged.
    if "input_mode" in parameters and getattr(line, "input_mode", ""):
        fields["input_mode"] = line.input_mode
    if "input_path" in parameters and getattr(line, "input_path", ""):
        fields["input_path"] = line.input_path
    if "input_surface" in parameters:
        # ADR 0009: a prompt spooled across a runtime swap keeps the surface it
        # was typed on, so a phone prompt replayed by the successor still routes
        # its completion to the phone.
        from local_operator.session.session import spooled_input_surface

        fields["input_surface"] = spooled_input_surface(line)
    if "inline_ui" in parameters:
        from local_operator.session.session import spooled_inline_ui

        fields["inline_ui"] = spooled_inline_ui(line)
    image_refs = list(getattr(line, "image_refs", ()) or ())
    if image_refs and "images" in parameters:
        fields["images"] = image_refs
    file_refs = list(getattr(line, "file_refs", ()) or ())
    if file_refs and "files" in parameters:
        fields["files"] = file_refs
    from local_operator.session.errors import AttachmentMissing

    if live and command_id:
        # Logged HERE, past the deferral guards above: a pass that leaves the
        # row in place (``_LeaveQueued``) never claims to be admitting it.
        logger.info("live inbox: admitting queued prompt %s", command_id)
    try:
        if live and getattr(line, "mode", "") == "steer":
            # A LIVE-QUEUED STEER: the user's mid-turn message that the busy
            # owner could not acknowledge in time. It joins the turn in flight
            # exactly as the socket op would have -- raised into the steer arm
            # below, which dedupes by ``command_id`` through the same
            # reservation map, so a socket copy the owner DID take answers
            # "already admitted" rather than steering twice.
            from local_operator.session.errors import TurnInFlight

            raise TurnInFlight()
        if command_id:
            await run(line.text, command_id=command_id, **fields)
            # RECORDED AFTER THE DELIVERY, not before it: the batch's own repeat
            # only needs suppressing when the first row LANDED. The file's
            # contract is at-least-once, and a second row carrying the same id is
            # exactly the retry that contract promises — skipping it because a
            # first attempt raised would turn at-least-once into at-most-once
            # (agent review round 2, MINOR-2).
            seen.add(command_id)
        else:
            # No identity to deduplicate on, which only a writer older than the
            # field can produce. It still runs: the message is the user's, and
            # dropping it is worse than a duplicate it cannot be compared
            # against.
            await run(line.text, **fields)
        if live and command_id:
            logger.info("live inbox: queued prompt %s admitted on this runtime", command_id)
        return
    except (AttachmentMissing, ValueError) as exc:
        if not image_refs:
            raise
        # A vanished or invalid spooled image ref is permanent; consume this row
        # with an error log so it never wedges subsequent inbox rows in a loop.
        logger.error(
            "spooled OWNER message %s dropped: unrecoverable image attachment (%s)",
            command_id or "<no id>",
            exc,
        )
        if command_id:
            seen.add(command_id)
        return
    except RuntimeError as error:
        # STRUCTURALLY, with the old sentence as the cross-build fallback: the
        # typed class is this build's seam, and a runtime one version behind
        # raises a bare ``RuntimeError`` that only the text identifies. Matching
        # the text alone — the first shape of this fix — degraded the recovery
        # back to a logged drop the moment the wording changed (agent review
        # round 2, MINOR-1).
        from local_operator.session.errors import TurnInFlight

        if not isinstance(error, TurnInFlight) and "already streaming" not in str(error):
            raise
        if live and getattr(line, "mode", "") != "steer":
            raise _LeaveQueued("turn_in_flight_refused") from None
        steer = getattr(handle, "steer", None)
        if not callable(steer):
            raise
        # The steer arm replays the SAME row, so it carries the same stamp the
        # prompt arm above does — probed for the same reason: a handle one
        # version behind has no such keyword and must not be handed one.
        steer_fields: dict[str, Any] = {}
        if "_file_admission" in inspect.signature(steer).parameters:
            from local_operator.session.file_provenance import CONTINUATION

            steer_fields["_file_admission"] = CONTINUATION
        if "harness_injected" in inspect.signature(steer).parameters:
            steer_fields["harness_injected"] = bool(getattr(line, "harness_injected", False))
        if "owner_typed" in inspect.signature(steer).parameters and (
            getattr(line, "sender", None) or {}
        ).get("remote_origin"):
            steer_fields["owner_typed"] = False
        if machine_input and "machine_input" in inspect.signature(steer).parameters:
            steer_fields["machine_input"] = True
        if "mesh_origin" in inspect.signature(steer).parameters and mesh_origin is not None:
            steer_fields["mesh_origin"] = mesh_origin
        if "input_mode" in inspect.signature(steer).parameters and getattr(line, "input_mode", ""):
            steer_fields["input_mode"] = line.input_mode
        if "input_path" in inspect.signature(steer).parameters and getattr(line, "input_path", ""):
            steer_fields["input_path"] = line.input_path
        if "input_surface" in inspect.signature(steer).parameters:
            from local_operator.session.session import spooled_input_surface

            steer_fields["input_surface"] = spooled_input_surface(line)
        if "inline_ui" in inspect.signature(steer).parameters:
            from local_operator.session.session import spooled_inline_ui

            steer_fields["inline_ui"] = spooled_inline_ui(line)
        if image_refs and "images" in inspect.signature(steer).parameters:
            steer_fields["images"] = image_refs
        if file_refs and "files" in inspect.signature(steer).parameters:
            steer_fields["files"] = file_refs
        logger.info(
            "spooled prompt %s arrived mid-turn; joining the turn in flight",
            command_id or "<no id>",
        )
        try:
            await cast(Callable[..., Awaitable[Any]], steer)(
                line.text, command_id=command_id or None, **steer_fields
            )
        except (AttachmentMissing, ValueError) as exc:
            if not image_refs:
                raise
            logger.error(
                "spooled OWNER steer %s dropped: unrecoverable image attachment (%s)",
                command_id or "<no id>",
                exc,
            )
        if command_id:
            seen.add(command_id)


def _install_sighup_ignore(loop: asyncio.AbstractEventLoop) -> None:
    """Make ``SIGHUP`` a no-op for this runtime, logged once per process.

    WHY AN IGNORE AND NOT A CLEAN EXIT. Only two things may end a session's
    work: the runtime's own residency predicate (``_should_exit``) and the
    deliberate kill switch (``control.stop_session`` → socket stop → SIGTERM →
    SIGKILL). SIGHUP is neither — no front end and no user asked for anything —
    and it is the classic "the terminal that started me is gone" signal, the one
    ``nohup`` exists to ignore, while this process is spawned detached
    (``start_new_session=True``) and writes its log to a file. Left at its
    DEFAULT disposition a HUP kills the interpreter outright: no caused turn
    outcome, no lease release, no record unpublish, not even the
    ``session runtime: exiting`` line — the session is left reading as an
    anonymous "cause could not be determined" cut-off.

    CALLED FROM THE FIRST STATEMENT OF ``amain``, so the guarantee covers the
    whole substantive boot (lease arbitration, session construction, MCP
    bring-up, ``RuntimeServer.start``). The residual window is ``main()``'s logging
    setup and the ``asyncio.run`` bootstrap — milliseconds, and nothing is
    spawned in it. A process-wide ``signal.signal(SIG_IGN)`` installed in
    ``main()`` instead would close even that, and is deliberately NOT done:
    ``main()`` is callable in-process (the suite does exactly that for the CLI —
    see ``procname.is_own_launch``, which exists for the same hazard), and a
    disposition set there would leak into the embedder's process for the rest of
    its life, with nothing to restore it.

    The latch, not a per-signal log line: a terminal that re-delivers on its way
    down must not be able to fill the runtime log.
    """
    hup_logged = False

    def _on_sighup() -> None:
        nonlocal hup_logged
        if hup_logged:
            return
        hup_logged = True
        logger.info(
            "session runtime: ignoring SIGHUP (pid %d); this runtime is detached from interfaces",
            os.getpid(),
        )

    # ``SIGHUP`` is POSIX-only, and a platform without it must not fail to boot a
    # runtime over a signal it could not have received.
    sighup = getattr(signal, "SIGHUP", None)
    if sighup is None:
        return
    try:
        loop.add_signal_handler(sighup, _on_sighup)
        return
    except (NotImplementedError, RuntimeError, ValueError):
        pass
    # THE FALLBACK CANNOT BE ALLOWED TO RAISE, and it is the branch that plants
    # an INHERITABLE ignore: ``signal.signal`` works only on the main thread
    # (``ValueError`` otherwise, which is exactly how a loop that refused for
    # that reason would then kill the boot this function protects), and a SIG_IGN
    # survives ``exec`` — CPython's ``restore_signals`` resets only
    # SIGPIPE/SIGXFZ/SIGXFSZ — so anything spawned after it would inherit an
    # ignored HUP. Nothing reaches here on the shipped path (the loop takes the
    # callback), so this is the belt for a platform whose loop will not.
    try:
        signal.signal(sighup, signal.SIG_IGN)
    except (ValueError, OSError, RuntimeError):
        logger.warning("could not install the SIGHUP ignore", exc_info=True)


#: The switch that turns the SIGUSR1 task-stack dump off. ON BY DEFAULT since
#: 2026-09-20; ``0``/``off``/``no``/``false`` restores the previous disposition.
DEBUG_STACKS_ENV = "LOP_RUNTIME_DEBUG_STACKS"

#: The spellings that mean "off". A harness that needs SIGUSR1's default (fatal)
#: disposition back, or an operator debugging the dump itself, has one.
DEBUG_STACKS_OFF = ("0", "no", "false", "off")


def debug_stacks_enabled() -> bool:
    """Whether the SIGUSR1 task-stack dump is installed in this runtime.

    A function rather than an inline ``os.environ`` test so the default and its
    opt-out are testable without booting a runtime — the decision is the whole
    behaviour, and pinning it through a spawned child would make a one-line rule
    cost a process. The capability probe stays at the CALL SITE
    (``getattr(signal, "SIGUSR1", None)``), where the platform question belongs.
    """
    return os.environ.get(DEBUG_STACKS_ENV, "0").strip().lower() not in DEBUG_STACKS_OFF


#: How many deaths inside :data:`STALL_BEAT_WINDOW_S` are TOLERATED.
#:
#: TOLERATED, not "a storm": the panel below gives up on the death that comes
#: after this many, so the shipped constant of 3 tolerates three deaths and ends
#: the supervision on the FOURTH (agent review round 2, MINOR 1: an earlier
#: version of this comment said "the fifth", which is one more than the code
#: does — the number a reader takes from prose has to be the number the runtime
#: acts on).
#:
#: THE BUDGET IS A RATE, NOT A LIFETIME ALLOWANCE, and the shape of this constant
#: is the whole of that (agent review round 1, MAJOR 1). A counter that is only
#: ever incremented turns a storm guard into a slow disarmament: THREE unrelated
#: transient deaths spread over a long session were enough to spend it, and the
#: death AFTER them — hours later, no more related to those three than they were
#: to each other — ended the supervision for the rest of the session, so the
#: WORKLOAD stamp could then freeze for good and the bound could end a healthy
#: runtime, which is the incident this supervision exists to prevent. Counting
#: deaths inside a rolling window keeps what the cap is FOR (a hot failure cannot
#: spend unbounded resources re-creating a tick that will not run) without what it
#: accidentally had (one session's whole allowance, spent once and never
#: returned).
STALL_BEAT_RESTARTS = 3

#: The window :data:`STALL_BEAT_RESTARTS` deaths are counted over, in seconds.
#:
#: ONE BOUND'S WORTH (``types.DEFAULT_STALL_S`` is 300 s), and the scale is the
#: argument rather than a coincidence: "is this tick flapping?" is the same
#: question the bound asks of the plane it feeds, over the same period. Below this
#: rate a death is an incident the supervision absorbs; at this rate the plane's
#: reporter is not working and the bound is about to judge the plane anyway. A
#: window shorter than one heartbeat would make the budget unreachable, because
#: attempts cannot be closer together than the tick's own leading sleep.
STALL_BEAT_WINDOW_S = 300.0


#: How often a LIVE runtime looks at its own ``inbox.jsonl`` for rows a sender
#: queued because this runtime did not answer in time. See :func:`_watch_live_inbox`.
#:
#: 0.25 s, not 1.0 s (measured 2026-12-27 12:07): a live voice admission whose
#: owner ACK expired inside ``desktop_voice._LIVE_OWNER_ACK_TIMEOUT_S`` (now
#: 0.5 s) puts the words in this spool and the HUD paints ``queued`` — the
#: spool is then the ONLY thing that starts the turn, and this poll interval is
#: a straight additive delay on it (0.5 s budget + up to 1.0 s poll = a 1.5 s
#: floor before the turn could even begin). The tick costs one ``stat`` of an
#: almost-always absent/empty file plus the in-memory STT-handoff cursor
#: (``ingest_stt_handoffs`` returns on one ``stat`` with no sidecar — see
#: ``Session.pending_channel_records``' throttling note), so 4 ticks/s is
#: noise next to the poll it replaces, and it is only paid while the runtime is
#: alive. The at-most-once guarantee is unchanged: a row delivered here and a
#: socket copy of the same ``command_id`` dedupe on the durable index
#: (``_run_owner_prompt`` -> ``has_admitted_command``).
LIVE_INBOX_POLL_S = 0.25

#: How long the watcher may skip an UNCHANGED inbox after a pass that delivered
#: nothing (PR #3447 review m1). Rows a live pass deliberately leaves -- peer
#: rows deferred on an unengaged session, a steer's insurance row, a prompt held
#: behind a turn, a malformed line -- otherwise cost a claim, two locks, a read
#: and a log line every second for the life of the runtime. An append or rewrite
#: changes size/mtime and is seen on the next tick; a turn ending voids the skip
#: at once. A row whose deferral NAMES a cause the skip cannot observe
#: (``owner_reserved``: the owner's own in-flight admission still holds the
#: command_id, and its clearing moves neither the file nor the turn) is NOT
#: covered by the skip -- see :data:`LIVE_INBOX_SELF_WAKING_DEFERRALS`.
LIVE_INBOX_RECHECK_S = 30.0

#: Deferral reasons (``_LeaveQueued.reason``) whose clearing the watcher cannot
#: see through the file stat or ``_turn_in_flight``: only these keep the fast
#: :data:`LIVE_INBOX_POLL_S` cadence instead of the unchanged-file skip.
#: Measured 2026-12-29 14:19: a voice admission answered ``queued`` was deferred
#: on ``owner_reserved`` for 18 s behind the owner's own slow admission, and
#: the skip parked it for its full :data:`LIVE_INBOX_RECHECK_S`. A row held
#: behind a TURN (``turn_in_flight`` / ``turn_in_flight_refused``) is woken by
#: ``turn_ended`` voiding the skip, so it stays under the skip and the
#: claim/journal cost is not paid every tick for the life of the turn.
LIVE_INBOX_SELF_WAKING_DEFERRALS = frozenset({"owner_reserved"})

#: How long a SELF-WAKING deferred row (above) may wait before the watcher names
#: the reason at WARNING. The deferral is not a failure — it is the queued path
#: working as designed — but the operator sees a HUD ``queued`` the whole time,
#: so anything past this bound is a stalled spoken command and has to say WHY
#: in the log (the desktop backend only writes WARNING and above). A turn wait
#: is ordinary queueing: it logs once at INFO and never warns.
LIVE_INBOX_DEFER_WARN_S = 2.0


async def _queued_work_arrived(handle: object, *, strict: bool = False) -> bool | None:
    """True for delivery, False for no work, None to defer only an early exit."""
    deferred = None if strict else False
    if not getattr(handle, "live_inbox_drain", False):
        return deferred
    session = getattr(handle, "_session", None)
    directory = getattr(getattr(session, "transcript", None), "directory", None)
    if directory is None:
        return deferred
    from local_operator.session.runtime.inbox import inbox_path

    try:
        path = inbox_path(Path(directory))
        if path.stat().st_size == 0:
            return False
    except FileNotFoundError:
        return False
    except OSError:
        return deferred
    try:
        if await _drain_inbox_into(handle, live=True) > 0:
            return True
        # A deferred batch can report zero without consuming the rows.
        return None if strict and path.stat().st_size > 0 else False
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 — a failed pass must not keep a runtime resident
        if strict:
            return None
        logger.warning("pre-retire inbox pass failed; retiring anyway", exc_info=True)
        return False


async def _watch_live_inbox(handle: object, stop: asyncio.Event) -> None:
    """Deliver rows queued to THIS runtime's inbox while it is running.

    WHY IT EXISTS (the 2026-11-04 Aida incident). The spool used to be read at
    boot (:func:`_drain_inbox_into`, before the socket listens) and once at the
    first turn (``Session._drain_spooled_peer_inbox``), so it could only carry a
    message to a runtime that did not exist yet. A message to a runtime that
    DID exist but was too busy to acknowledge inside the desktop envelope
    (``DESKTOP_CONTROL_ATTACH_S``) or the peer dial's budget was therefore
    REFUSED — the desktop answered ``runtime_busy`` 503 and the operator's two
    messages never reached the transcript; ``send`` refused a ``wedged`` peer
    outright. With this watcher a sender may instead append the message to
    the inbox and answer "queued": this loop picks it up the next time the
    runtime's own loop runs, which is exactly when the runtime could have
    answered the socket anyway.

    AT-MOST-ONCE, against the socket copy. A sender that times out may have
    had its socket write taken by the owner as well, so the same message can
    arrive twice. Delivery reuses the boot drain's own per-row paths, and both
    are idempotent by the sender's identity: an owner row by ``command_id``
    (:func:`_run_owner_prompt` consults the in-memory reservation through
    ``prompt`` and the durable transcript index ``has_admitted_command``), a
    peer row by ``message_id`` (``Session.receive_peer_message`` answers a
    known id as a duplicate).

    A STAT, NOT A READ, ON THE STEADY-STATE TICK: the file is empty or absent
    on a healthy session, so the loop costs one ``stat`` per
    :data:`LIVE_INBOX_POLL_S` and claims a batch only when bytes are present.
    The claim itself is the shared one (``try_enter_read_batch`` /
    ``claim_read_batch_or_defer``), so it cannot race the first-turn drain or a
    successor's boot drain into delivering a row twice.

    WHY POLLING RATHER THAN AN ERRAND OVER THE SOCKET: the whole point is the
    case where the socket did not answer. Anything that needs this runtime's
    loop to run in order to be told about the row has the same problem as the
    message itself; a file the loop looks at whenever it next runs does not.

    NEVER RAISES OUT: a failed pass is logged and the next tick tries again. A
    runtime that is updating or retiring is left alone — its successor's boot
    drain owns the spool then (``serving._spool_for_successor``).
    """
    session = getattr(handle, "_session", None)
    directory = getattr(getattr(session, "transcript", None), "directory", None)
    if directory is None:
        return
    from local_operator.session.runtime.inbox import inbox_path

    path = inbox_path(Path(directory))
    #: ``(size, mtime_ns, monotonic)`` of the last pass that delivered nothing.
    idle_mark: tuple[int, int, float] | None = None
    was_in_turn = False
    #: When the current run of DEFERRED passes (``_LeaveQueued``) began, and
    #: whether its WARNING already fired — one line per deferral episode.
    deferred_since: float | None = None
    deferred_warned = False
    while not stop.is_set():
        try:
            await asyncio.wait_for(stop.wait(), timeout=LIVE_INBOX_POLL_S)
            return
        except TimeoutError:
            pass
        if getattr(handle, "_updating", "") or getattr(handle, "_retiring_cause", ""):
            continue
        # The same owner-only cadence drains a second daemon handoff. An
        # idle, already-attached composer may have no messages or frontend
        # ticks at all after dictation. Never wake/engage it just to journal.
        ingest: Callable[[], Awaitable[None]] | None = getattr(session, "ingest_stt_handoffs", None)
        if ingest is not None:
            try:
                await ingest()
            except Exception:  # noqa: BLE001 — never delay a real inbox on a bad sidecar
                logger.warning("STT handoff failed; retrying next tick", exc_info=True)
        try:
            info = path.stat()
        except OSError:
            continue
        if info.st_size == 0:
            idle_mark = None
            deferred_since = None
            deferred_warned = False
            continue
        # A turn ENDING is what a held-back prompt waits for, so it voids the
        # skip at once rather than after the recheck bound.
        in_turn = _turn_in_flight(handle)
        turn_ended, was_in_turn = was_in_turn and not in_turn, in_turn
        if (
            idle_mark is not None
            and not turn_ended
            and idle_mark[:2] == (info.st_size, info.st_mtime_ns)
            and time.monotonic() - idle_mark[2] < LIVE_INBOX_RECHECK_S
        ):
            continue
        progress: dict[str, Any] = {}
        try:
            delivered = await _drain_inbox_into(handle, live=True, out=progress)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — the next tick retries; a pass never ends the runtime
            logger.warning("live inbox pass failed; retrying next tick", exc_info=True)
            idle_mark = None
            continue
        if delivered:
            idle_mark = None
            deferred_since = None
            deferred_warned = False
            logger.info("delivered %d queued message(s) to the live runtime", delivered)
            continue
        if progress.get("deferred"):
            # A row the pass LEFT ON PURPOSE (``_LeaveQueued``). WHICH reason it
            # named decides whether the unchanged-file skip may apply.
            # ``owner_reserved`` is the one cause this loop cannot observe -- the
            # owner's own admission holds the command_id and clears without the
            # file or the turn moving -- so it keeps polling at
            # LIVE_INBOX_POLL_S (2026-12-29 14:19: that poll IS the queued
            # path's wake; under the skip the spoken command sat 18 s). A row
            # held behind a TURN is already woken by ``turn_ended`` voiding the
            # skip, so the skip stays (and its claim/journal cost is not paid
            # every tick for the life of the turn, PR #3447 m1).
            reason = str(progress.get("deferred_reason") or "queued")
            rows = int(progress.get("deferred", 0))
            self_waking = reason in LIVE_INBOX_SELF_WAKING_DEFERRALS
            if self_waking:
                idle_mark = None
            else:
                try:
                    after = path.stat()
                    idle_mark = (after.st_size, after.st_mtime_ns, time.monotonic())
                except OSError:
                    idle_mark = None
            now = time.monotonic()
            if deferred_since is None:
                deferred_since = now
                logger.info(
                    "live inbox: %d queued row(s) left in place (%s); %s",
                    rows,
                    reason,
                    (
                        f"retrying every {LIVE_INBOX_POLL_S:.2f}s"
                        if self_waking
                        else "waiting for the turn to end (unchanged-file recheck "
                        f"{LIVE_INBOX_RECHECK_S:.0f}s)"
                    ),
                )
            elif (
                self_waking
                and not deferred_warned
                and now - deferred_since >= LIVE_INBOX_DEFER_WARN_S
            ):
                deferred_warned = True
                logger.warning(
                    "live inbox: %d queued row(s) still held after %.1fs (%s); the "
                    "turn cannot start until that clears",
                    rows,
                    now - deferred_since,
                    reason,
                )
            continue
        deferred_since = None
        deferred_warned = False
        try:
            after = path.stat()
            idle_mark = (after.st_size, after.st_mtime_ns, time.monotonic())
        except OSError:
            idle_mark = None


async def _beat_stall_watchdog(stop: asyncio.Event) -> None:
    """Report the WORKLOAD loop's progress to the process's stall bound.

    The WORKLOAD plane's tick, and one of the two the bound tracks; the other is
    the serving plane's heartbeat (``RuntimeServer._heartbeat_loop``). They are
    tracked SEPARATELY (``stall_watchdog`` keeps a stamp per plane and arms for the
    earliest deadline), because the measured failure is exactly this plane going
    silent while the serving plane stays healthy — and a bound the healthy plane
    could keep re-arming would never fire on it.

    A plain sleep loop rather than a hook on the turn itself, and that is the
    property the bound needs: a turn that WAITS (on a model, a tool, a
    subprocess) yields and keeps this ticking, so what the bound measures is no
    sign of life anywhere — never a slow step or a long turn.

    Boot is not covered here: this starts with the reaper, after the runtime is
    published. The entry point's own arming covers that window, with the whole
    bound, which is longer than the engage deadline (180 s) the spawner sizes.
    """
    while not stop.is_set():
        # The SAME cadence the serving plane's heartbeat keeps, and the same
        # constant rather than a second copy of the number: the two ticks are
        # interchangeable as "this plane is alive" signals, so a drift between
        # them would be a drift in what the bound means.
        await asyncio.sleep(HEARTBEAT_INTERVAL_S)
        stall_watchdog.beat(stall_watchdog.WORKLOAD)


def _record_tick_death(reason: str) -> str:
    """Best-effort write of one tick-death line, and the clause naming where it landed.

    MAY NEVER RAISE, AND THAT INCLUDES THE CLAUSE IT BUILDS. Two callers' CONTROL FLOW depends
    on this returning rather than on what it returns: the give-up has to reach its ``return``
    (agent review round 2, MINOR 2 — an un-totaled write there let a failing diagnostic defeat
    the terminal state, measured as 130 ticks, 130 guard tracebacks and no give-up line in 2 s)
    and a cancellation has to stay a cancellation (the same shape one branch over, where the
    write's exception replaced the ``CancelledError``).

    THE CLAUSE MOVED IN HERE FOR THE SAME REASON (agent review round 3, M2): the ``where`` string
    was built at the call site and interpolated ``stall_watchdog.dump_path()``, which reaches
    ``log_dir()`` — so even with the write itself total, a raise from the PATH LOOKUP hot-looped
    the supervisor (121 creations, no give-up) one line below the fix. Everything the give-up
    needs is therefore computed here, where nothing can raise, and the caller has no statement
    left between deciding to give up and returning.

    The two failure modes are reported apart, because they mean different things: a record that
    could not be written is a missing diagnostic, while a record that landed but could not be
    NAMED is present in the dump and only the log line is poorer for it.
    """
    try:
        recorded = stall_watchdog.note_tick_death(stall_watchdog.WORKLOAD, reason)
    except Exception:  # noqa: BLE001 — see the docstring: this must not move control flow
        _safe_warning(
            "session runtime: the stall bound's WORKLOAD tick-death record could not be "
            "written, so the log line for this event is the only trace of it",
            exc_info=True,
        )
        return "could NOT be recorded, so this log line is the only trace"
    if not recorded:
        return "could NOT be recorded, so this log line is the only trace"
    try:
        return f"is recorded in {stall_watchdog.dump_path()}"
    except Exception:  # noqa: BLE001 — naming the file must not decide the give-up either
        _safe_warning(
            "session runtime: the stall bound's WORKLOAD tick-death record landed, but its "
            "dump path could not be resolved for the log line",
            exc_info=True,
        )
        return "is recorded, in the dump beside this runtime's log"


def _safe_warning(message: str, *args: object, exc_info: bool = False) -> None:
    """``logger.warning`` FOR A PATH THAT MUST NOT BE BROKEN BY ITS OWN REPORT.

    EVERY log call in the supervision goes through here (agent review round 4, MINOR), because
    each one sits between a decision and the statement that carries it out — and this shape has
    now been found three times in two functions:

    * the give-up's own line: unprotected, a raise from it reached the cycle guard, which slept
      and went round again, so the give-up never happened (rigged: 321 creations in 6 s against
      4 for the control);
    * the two inside :func:`_record_tick_death`, i.e. in the function documented "MAY NEVER
      RAISE" (rigged together with the record: 282 creations);
    * the cancellation branch's, where a raise replaces the ``CancelledError`` a shutdown asked
      for, exactly as the un-totaled write did in round 2;
    * the cycle guard's own, which is the one that keeps the supervision alive at all — a raise
      there ends the supervisor, and a supervisor that has ended is the frozen stamp and the
      bound firing on a healthy runtime, which is the incident this whole change is about.

    REACHABLE BY REAL STATE, not only by a rig: this venv's ``StreamHandler.emit`` re-raises
    ``RecursionError`` instead of routing it to ``handleError``, and a runtime wedged enough to
    blow the recursion limit is exactly the runtime driving this loop.

    The cost is stated rather than hidden: if the log line cannot be written, the event is
    reported by the dump record that precedes it and by nothing else.
    """
    try:
        logger.warning(message, *args, exc_info=exc_info)
    except Exception:  # noqa: BLE001 — a report that cannot be made is not a second failure
        pass


async def _watch_stall_beats(stop: asyncio.Event) -> None:
    """Keep the WORKLOAD tick running for as long as the session is live.

    THE DEFECT THIS EXISTS FOR, measured on 0.62.0 (2026-09-21). The tick used to
    be started with a bare ``ensure_future`` and named exactly twice — there and
    at shutdown — so when it RAISED, nothing observed it: ``asyncio`` reports an
    unretrieved exception only at garbage collection, and a bound-firing
    ``_exit(1)`` — which is what a fire of THAT date did, and what no build does now
    (every expiry is dump-only) — never reached GC at all. Nothing re-created the
    task either, so the WORKLOAD stamp froze FOREVER and the bound fired one deadline
    later on a runtime that was perfectly healthy, killing the turn in flight. Three
    readings were wrong at once: the runtime was reported as silent while it was
    working, the reporter's own death was reported nowhere, and the artifact
    could not tell the two apart — ``faulthandler`` dumps THREADS, and a dead
    task has neither a thread nor a frame, so the dump showed exactly what an
    idle healthy process shows.

    SO THE DEATH IS OBSERVED INSTEAD OF LEFT TO THE GARBAGE COLLECTOR, and the
    ``await`` below is what observes it: this coroutine drives the tick, so the
    raise lands in a live frame at the moment it happens. A done-callback would
    have to spawn the replacement from a synchronous callback (it cannot await
    the delay) and would still leave the exception for whoever remembered to
    call ``exception()``; awaiting it is the same visibility with the restart in
    the same frame, and it also means ``amain``'s shutdown cancels the LIVE tick
    through this await rather than skipping a dead one.

    LIVENESS SEMANTICS ARE UNCHANGED. The tick stays a plain sleep loop
    (:func:`_beat_stall_watchdog`, whose docstring says why a waiting turn must
    keep it ticking), a genuinely silent plane still trips the bound, and a tick
    that stays dead still trips it eventually: nothing here unbounds a plane
    whose reporter is gone, because the honest fail-safe is to leave on the
    deadline with the reason written into the dump rather than to run on with
    one leg silently switched off. What is new is only that a death is LOGGED,
    RECORDED, and — inside a rolling rate — UNDONE. The budget is
    ``STALL_BEAT_RESTARTS`` TOLERATED deaths inside ``STALL_BEAT_WINDOW_S``
    seconds, and the death after that budget (the FOURTH at the shipped constant)
    ends the supervision — not a lifetime allowance (agent review round 1,
    MAJOR 1: a counter that only ever increments is a storm guard that decays
    into a permanent disarmament, so a death hours after the ones that spent it
    re-ran the incident this function exists to prevent; agent review round 2,
    MINOR 1: that sentence said "the fifth" while the code gives up on the
    fourth). Past that rate the supervision GIVES UP, terminally and loudly, and
    hands the plane back to the bound -- see the give-up branch for what that
    costs and why continuing to re-create was rejected.

    THE SPACING THAT MAKES A HOT FAILURE BOUNDED IS THE TICK'S OWN LEADING
    SLEEP, so this loop adds no delay of its own on the normal path (the guard
    below is the one place that sleeps, for the case where even that cannot run).
    ``_beat_stall_watchdog`` is wait-then-beat, so the earliest a tick can die is
    one heartbeat after it was created, whatever the supervisor does.

    THE FIGURES ARE MEASURED, because a reasoned one was wrong twice (agent review
    round 1, MINOR 2; and the correction that replaced it was wrong too, caught by
    a real runtime before it reached the PR). A workload beat that NEVER works, at
    heartbeat 0.2 s with a 2 s bound: the tick raised at 0.21, 0.63, 1.10 and
    1.52 s — one heartbeat per attempt PLUS the guard's own heartbeat after each
    failed stamp, because a beat that is broken breaks the supervisor's stamp with
    it — and the bound ended the process 2.44 s after the arm. At the production
    cadence (15 s, bound 300 s) that shape gives a give-up ~105 s after the arm and
    a runtime that ends ~300 s after it.

    THE INVARIANT, which is the only figure worth quoting: the bound fires one
    deadline after the plane's LAST STAMP, and a stamp only ever comes from a beat
    that WORKED — so a persistently broken beat costs the runtime no extra life
    (its deadline is the arm's own), while a TRANSIENT death is exactly what the
    re-creation's stamp buys back, which is why this loop stamps at all.

    NOTHING IN THIS LOOP IS UNSUPERVISED, INCLUDING THE STAMP BELOW (agent
    review round 1, MINOR 1): the whole cycle runs inside a guard, so a fault in
    the recovery path is logged with its traceback rather than ending the
    supervision silently -- which is this function's own defect, one level up.
    """
    deaths: deque[float] = deque()
    while True:
        # THE WHOLE CYCLE IS GUARDED. Every statement here but ``await tick`` is
        # unsupervised state, and the failure it protects against is measured: a
        # raise from the stamp below ended the supervisor, froze the stamp, and
        # let the bound kill a healthy runtime. The guard is not a retry counter
        # and deliberately has no budget of its own, because it needs none: one
        # heartbeat per iteration bounds its cadence, and it does NOT stamp the
        # plane, so if it is the thing that keeps failing then the plane goes
        # genuinely unreported and the BOUND ends this runtime within one
        # deadline -- the fail-safe, already in place.
        try:
            tick = asyncio.ensure_future(_beat_stall_watchdog(stop))
            caught: Exception | None = None
            try:
                await tick
            except Exception as exc:  # noqa: BLE001 — a dying tick ends nothing in itself
                caught = exc
            if stop.is_set():
                # Ended because the session is ending, which is what it is for.
                return
            now = time.monotonic()
            deaths.append(now)
            while deaths and now - deaths[0] > STALL_BEAT_WINDOW_S:
                deaths.popleft()
            detail = (
                f"{type(caught).__name__}: {caught}"
                if caught is not None
                else "the tick returned early, with no stop and no exception"
            )
            # THE DECISION IS TAKEN BEFORE ANYTHING THAT CAN RAISE (agent review
            # round 2, MINOR 2). It used to be re-derived after the record write,
            # so a raise from that write skipped the `return` below: the guard
            # caught it, the loop went round again, and the FAILURE OF A REPORT
            # defeated the give-up — reproduced as 130 ticks, 130 guard
            # tracebacks and no give-up line in 2 s, with the plane never stamped.
            # A terminal state that a diagnostic can switch off is not terminal.
            giving_up = len(deaths) > STALL_BEAT_RESTARTS
            if giving_up:
                # THE GIVE-UP STATE, NAMED AND ARGUED (agent review round 1,
                # MAJOR 1 asked for the choice to be explicit). It is TERMINAL
                # for the session, and the reason is that the only thing that
                # could re-arm supervision is this supervisor, which is the
                # thing giving up. The rejected alternative -- keep re-creating
                # while a plane's reporter cannot run -- is a choice between
                # stamping on the plane's behalf (asserting a liveness nothing is
                # delivering: the instrument lying about the one thing it
                # measures) and not stamping (in which case the bound fires
                # anyway). So the bound firing IS the fail-safe, and this line is
                # what makes it attributable instead of mysterious.
                detail += (
                    f" -- and the supervision GIVES UP here: {len(deaths)} deaths inside "
                    f"{STALL_BEAT_WINDOW_S:g}s. Terminal for this session by design; what that "
                    f"costs is stated plainly: from here on nothing watches whether the "
                    f"workload plane reports, its stamp is left to freeze, and the bound dumps "
                    f"every thread one deadline after that last stamp (dump-only: the fire "
                    f"ends nothing)"
                )
            # THE RECORD IS BEST-EFFORT AND THE GIVE-UP IS NOT, and since round 3 (M2)
            # that covers the CLAUSE as well as the write: everything the give-up needs is
            # computed inside ``_record_tick_death``, so there is no statement left here
            # that could keep this loop from reaching the ``return`` below — the path
            # lookup used to sit on this line, and rigging it to raise hot-looped the
            # supervisor with no give-up at all.
            #
            # THE RECORD ALSO COMES FIRST, so that a restart which is itself killed by the
            # bound (a tick that dies nearly a deadline late cannot be saved) still leaves
            # the reason in the file a reader will open.
            where = _record_tick_death(detail)
            if giving_up:
                # THE REPORT GOES THROUGH THE TOTAL CALL TOO (agent review round 4, MINOR):
                # this line sat between the decision and the ``return`` below, so a raise from
                # logging reached the guard, which slept and went round again — the give-up was
                # defeated by the announcement of the give-up (rigged: 321 creations, no
                # give-up line, control 4).
                _safe_warning(
                    "session runtime: the stall bound's WORKLOAD tick died (%s); the tick's "
                    "death %s",
                    detail,
                    where,
                )
                return
            _safe_warning(
                "session runtime: the stall bound's WORKLOAD tick died (%s); re-creating it "
                "(death %d inside %.0fs). Its plane's stamp is refreshed by the re-creation "
                "and then by the new tick, and the tick's death %s",
                detail,
                len(deaths),
                STALL_BEAT_WINDOW_S,
                where,
            )
            # THE RESTART IS ITSELF A TURN OF THE WORKLOAD LOOP, so stamping here
            # is a true reading rather than an optimistic one -- this coroutine
            # only runs when that loop runs. Without it the plane stays stamped as
            # silent for the new tick's leading sleep, and a death that happened
            # near the deadline would be completed by the bound instead of by the
            # recovery that just happened.
            stall_watchdog.beat(stall_watchdog.WORKLOAD)
        except asyncio.CancelledError:
            # A CANCELLATION WITH ``stop`` UNSET IS NOT A SHUTDOWN (agent review
            # round 1, NIT 1). ``amain`` sets ``stop`` and then cancels, so the two
            # cases are separable -- and they must be, because "the session is
            # ending" and "something else ended the ticker" are the pair this
            # module keeps insisting an instrument must not confuse. Nothing else
            # cancels this tick today; the guard is here so the day something
            # does, it is in the log and in the dump rather than silent.
            if not stop.is_set():
                _safe_warning(
                    "session runtime: the stall bound's WORKLOAD tick was cancelled while the "
                    "session was live, so the supervision ends with it: the plane has no "
                    "reporter and the bound will end this runtime one deadline after its last "
                    "stamp",
                    exc_info=True,
                )
                # THROUGH THE TOTAL WRITE, for the sibling reason: an un-totaled
                # ``note_tick_death`` raising HERE would replace this CancelledError
                # with its own exception, so the supervisor would end ``OSError``
                # where the shutdown asked for ``cancelled``.
                _record_tick_death(
                    "the tick was cancelled while the session was live -- not a shutdown, so "
                    "nothing re-created it"
                )
            raise
        except Exception:  # noqa: BLE001 — nothing here may end the supervision unobserved
            # THROUGH THE TOTAL CALL, and this one matters most: a raise from this log line
            # escapes the handler, so the ``while`` ends and the supervision dies — the tick is
            # never re-created, the stamp freezes and the bound fires over a healthy runtime,
            # which is the incident this function exists to prevent (agent review round 4,
            # MINOR). The fire itself is dump-only and ends nothing -- see stall_watchdog.
            _safe_warning(
                "session runtime: the stall bound's WORKLOAD supervision raised in its own "
                "recovery path and is continuing; the plane is not stamped on this path, so "
                "the bound still bounds it",
                exc_info=True,
            )
            await asyncio.sleep(HEARTBEAT_INTERVAL_S)


_IDLE_COMPACT_DELAY_S = 15.0
_IDLE_COMPACT_RETRY_S = 30.0
_IDLE_COMPACT_MAX_ATTEMPTS = 6


async def _idle_compact_after_boot(
    handle: Any,
    transcript: Any,
    stop: asyncio.Event,
    *,
    initial_delay_s: float = _IDLE_COMPACT_DELAY_S,
    retry_delay_s: float = _IDLE_COMPACT_RETRY_S,
) -> None:
    """Fold deferred superseded rows off disk once the runtime sits idle.

    ``Transcript.__init__`` skips synchronous open-time folding when dead bytes
    fall between ``COMPACT_FILE_MIN_RATIO`` (20%) / ``OPEN_FOLD_EMERGENCY_BYTES``
    (64 MiB) and the emergency synchronous ratio (50%), marking
    ``_needs_idle_compact = True``. Running ``compact_file()`` once after boot
    when no turn is active reclaims disk without stalling the first open frame.
    """
    delay = initial_delay_s
    for _ in range(_IDLE_COMPACT_MAX_ATTEMPTS):
        try:
            await asyncio.wait_for(stop.wait(), timeout=delay)
            return
        except asyncio.TimeoutError:
            pass
        if stop.is_set() or not getattr(transcript, "_needs_idle_compact", False):
            return
        if callable(getattr(handle, "is_busy", None)) and handle.is_busy():
            delay = retry_delay_s
            continue
        try:
            reclaimed = await transcript.compact_file()
            logger.info("post-boot idle compact finished (reclaimed=%d bytes)", reclaimed)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # pragma: no cover - best-effort maintenance
            logger.warning("post-boot idle compact failed: %s", exc)
        return


async def amain(operator_cap: bytes | None = None) -> int:
    """Run the owned session to completion.

    ``operator_cap`` is the capability handed over by the spawner on an
    inherited descriptor (see ``harness/approval.py``). It is threaded to the
    ``RuntimeServer`` rather than stashed on the handle, because the runtime is
    the seam that demands it and the handle is an injected collaborator that
    every test double also implements. ``None`` — a hand-run module, an older
    spawner — is the fail-closed state: ordinary operations keep working and
    nothing may loosen the gate.
    """
    # SIGHUP FIRST, before the deferred imports below, the lease arbitration,
    # session construction, MCP bring-up and ``RuntimeServer.start``: the guarantee
    # is "no interface can end this session's work", and a HUP during boot has
    # exactly the unattributed shape it exists to remove (review round 1,
    # MINOR-3). See ``_install_sighup_ignore`` for the scope this does and does
    # not cover.
    _install_sighup_ignore(asyncio.get_running_loop())

    # A private, ordinary-answer channel from the Cloud supervisor, never a
    # grant or spawn capability. Drop inheritance before any child can launch.
    cloud_fd = os.environ.pop("LOP_CLOUD_REQUEST_FD", None)
    if cloud_fd is not None:
        os.set_inheritable(int(cloud_fd), False)

    # The runtime's event loop receives admission, answer and interrupt frames
    # while frontend-state and transcript work share its GIL; the shorter
    # interactive slice keeps those control frames from queueing a full 5 ms
    # behind each worker row. See gil_tuning for the measured convoy.
    from local_operator.gil_tuning import tune_interactive_switch_interval

    tune_interactive_switch_interval()

    # Deferred for startup cost, not to break a cycle: importing the owned
    # handle pulls the composition root, and `python -m` on this module must
    # not pay for it before the log file is configured in main().
    from local_operator.session.runtime.server import (
        RuntimeServer,
        hold_unreachable_cwd_move_at_boot,
    )
    from local_operator.session.runtime.serving import (
        ServingSessionHandle,
        spawn_owned_session,
    )
    from local_operator.session_lease import SessionLeaseHeldError

    # BEFORE the session is built, not beside the reaper: a session is reachable for
    # seconds on a loaded host before this function gets that far (measured: 7 s at a
    # load of 200), and an install that goes in that gap could never be recognised.
    try:
        _watch_loaded_install()
    except Exception:  # noqa: BLE001 — the watch explains a loss; it must not cause one
        logger.warning("could not watch this process's install", exc_info=True)
    if _install_watch is not None:
        # In a thread, so the boot does not wait for modules only a departure uses.
        asyncio.get_running_loop().run_in_executor(None, _load_departure_modules)

    # Final cwd consumer, not a producer forwarding an unspecified request:
    # supported launch paths resolve recorded moves before supplying this env.
    # A bare module bootstrap defaults to HOME rather than the daemon's process
    # cwd; deliberate HOME supplied in the env remains an explicit choice.
    cwd = os.environ.get("LOP_MOBILE_CHILD_CWD") or os.path.expanduser("~")
    provider = os.environ.get("LOP_MOBILE_CHILD_PROVIDER") or None
    model_id = os.environ.get("LOP_MOBILE_CHILD_MODEL") or None
    # The reasoning level this conversation is BORN with, when its viewer chose
    # one. It is a birth sample like the pair above: ``session_factory`` uses it
    # in place of the configured default so the spec this process constructs
    # carries the level, which is what makes the first frontend snapshot, the
    # first provider call and the selection row written at admission agree. A
    # value this model cannot express is CLAMPED there rather than refused — a
    # stored choice may outlive the ladder that offered it.
    birth_effort = os.environ.get("LOP_MOBILE_CHILD_EFFORT") or None
    # The FAST dial this conversation is BORN with, read from the same birth
    # sample and for the same reason as the level above (ui#1265): the spec this
    # process constructs has to CARRY it, or the first frontend snapshot, the
    # first provider call and the selection row written at admission all report a
    # tier the turn is not sending. PRESENCE of the key is the choice --
    # ``launch._spawn_runtime`` writes it only when the model sells the tier and
    # ``standby.CONTRACT_KEYS`` carries it to a warm spare -- and a value the
    # model cannot serve is CLAMPED in the factory, never refused here.
    birth_fast = os.environ.get("LOP_MOBILE_CHILD_FAST") == "1"
    resume = os.environ.get("LOP_MOBILE_CHILD_RESUME") or None
    if resume:
        # A runtime ADOPTS the id it was given rather than requiring a
        # directory to already exist. The viewer mints the session id before
        # anything is on disk (it is a name, not a directory, until there is
        # work), so the first engage of a brand-new session arrives here with
        # nothing to resume — and the strict `--resume` path would refuse it.
        # See ``session_factory._transcript_dir_and_agent_id``.
        os.environ["LOP_RUNTIME_ADOPT_SESSION"] = "1"

    loop = asyncio.get_running_loop()
    raw_goal_wake_due = os.environ.pop("LOP_RUNTIME_GOAL_WAKE_DUE", "")
    # Warm process-lifetime session imports BEFORE freezing the boot heap so a
    # cold runtime moves those modules + tokenizer rank table into CPython's
    # permanent generation alongside the runtime server imports (eliminating
    # repeated Gen-2 traversal over boot-time graphs). Standby-promoted
    # runtimes already set ``session_imports_warmed()`` in ``standby.py`` and
    # skip this with 0 ms overhead, and ``spawn_owned_session`` below likewise
    # skips its duplicate warm hop once the latch is set.
    try:
        from local_operator import session_factory as _session_factory

        if not _session_factory.session_imports_warmed():
            await asyncio.to_thread(_session_factory.warm_session_imports, defer_mcp_sdk=True)
    except Exception:  # noqa: BLE001 — warm-up must never fail boot
        logger.debug("pre-freeze session import warm skipped", exc_info=True)
    # FREEZE THE BOOT HEAP BEFORE THE SESSION GRAPH EXISTS. This runtime's
    # imported module/route graph is process-lifetime; the session built below
    # stays in the ordinary generations so its own collectable state is never
    # pinned. See `local_operator.gc_policy` for the measured GC pause this
    # bounds on CPython 3.14.
    try:
        from local_operator.gc_policy import RUNTIME_GC_THRESHOLDS, freeze_startup_heap

        freeze_startup_heap(thresholds=RUNTIME_GC_THRESHOLDS)
    except Exception:  # noqa: BLE001 — collector policy must never fail boot
        logger.debug("startup GC freeze unavailable", exc_info=True)
    try:
        # Older spawn adapters do not accept absent optional features as kwargs.
        class SpawnOptions(TypedDict, total=False):
            goal_wake_due: int
            cloud_owner: bool

        options: SpawnOptions = {}
        if raw_goal_wake_due:
            options["goal_wake_due"] = int(raw_goal_wake_due)
        owner_sock = None
        cutoff = 0
        schedule_hold = None
        try:
            if cloud_fd is not None:
                import socket

                from local_operator.remote_compute.runner_requests import receive_cutoff

                # A restored owner is only a candidate until the supervisor sees
                # /resume acknowledge this ID. Read the private spawn preamble
                # before even constructing the session: it can load scheduled work.
                options["cloud_owner"] = True
                owner_sock = socket.socket(fileno=int(cloud_fd))
                cutoff = await receive_cutoff(owner_sock)
                restore = os.environ.pop("LOP_CLOUD_RESTORE", None)
                if restore is not None:
                    from local_operator.session.session import _defer_schedules_for

                    if not resume or resume != restore:
                        raise RuntimeError("Mismatched Cloud restore target")
                    schedule_hold = _defer_schedules_for.set(resume)
            handle: ServingSessionHandle = await spawn_owned_session(
                loop,
                cwd=cwd,
                provider=provider,
                model_id=model_id,
                birth_effort=birth_effort,
                birth_fast=birth_fast,
                resume=resume,
                model_selection_override=os.environ.get("LOP_MODEL_SELECTION_OVERRIDE") == "1",
                **options,
            )
            if owner_sock is not None:
                from local_operator.session.runtime.cloud_requests import attach_owner

                attach_owner(
                    handle,
                    owner_sock,
                    os.environ["LOP_CLOUD_SESSION_ID"],
                    int(os.environ["LOP_CLOUD_GENERATION"]),
                    segment_cutoff_ns=cutoff,
                )
        except BaseException:
            if owner_sock is not None:
                owner_sock.close()
            raise
        finally:
            if schedule_hold is not None:
                schedule_hold.var.reset(schedule_hold)
    except SessionLeaseHeldError as exc:
        # LOSING THE LEASE IS NOT AN ERROR. Under ``engage_runtime`` every
        # contender is allowed to spawn a candidate and the lease decides which
        # one lives (session/runtime/launch.py) — so a loser is a race working
        # exactly as designed, and it exits 0. Returning non-zero here made an
        # ordinary ten-way engage look like nine crashes in the logs, and would
        # make a supervisor's KeepAlive treat normal arbitration as a failure
        # loop.
        logger.info(
            "runtime lost the lease for %s to pid %s; exiting",
            resume or "<new>",
            exc.pid,
        )
        return 0
    except Exception as error:
        logger.exception("session runtime child: session construction failed")
        # ALSO to stderr, which the spawning parent captures. `main()` points
        # logging at the daemon's own file, so the traceback above is written
        # where only a person reading logs later can find it -- the parent saw
        # nothing at all and could only report a generic timeout after burning
        # its whole deadline (QA Q1). One line on stderr is what lets an engage
        # fail fast and name the actual cause.
        print(
            f"{type(error).__module__}.{type(error).__qualname__}: {error}",
            file=sys.stderr,
            flush=True,
        )
        return 2

    # THE INSTRUMENTS, BEFORE ANYTHING HERE CAN START A TURN. Both the inbox
    # drain below and the wake scheduler after it can open a turn, so a journal
    # attached later would miss exactly the turns a boot-time kill lands in —
    # and a boot record published later would be absent for a spawn that dies
    # at load. The record also precedes the control socket by construction, so
    # "this pid listened" and "this pid only existed" are distinguishable
    # (design-session-survival §5, §8).
    # The progress leg's view of this process, published now that there is a
    # session to judge. Everything before this line is boot, and the probe
    # answers "judge nothing" there rather than starting a spin clock against a
    # process still constructing itself — see ``_live_handle`` and
    # ``_progress_probe``.
    global _live_handle
    _live_handle = handle
    # AND THE BOUND MOVES WITH IT: from here the runtime is one something can judge, so
    # the stall bound stops being the BOOT bound measured from the entry point and
    # becomes the steady one measured from NOW, with BOTH planes stamped at this
    # instant. The two halves are one mechanism — the boot bound above buys this line
    # the time to arrive, and this line is what makes the steady bound mean what it was
    # sized for — and the placement is the same boundary the lines below already draw:
    # everything before the handle is published is boot (the probe answers "judge
    # nothing" there), everything after it is a running runtime. It is NOT reached by the
    # paths that return above — a lost lease, a failed construction — which is right:
    # those never engaged, so a fire in their window still carries the boot bound, and
    # the boot bound is the bound that covers a boot. Every in-process host reaches it
    # too, where it is a documented no-op because ``arm`` never ran.
    stall_watchdog.engage()
    _bind_boot_instrumentation(handle, session_id=resume or "", cwd=cwd)

    # THE ORDERING IS THE GUARANTEE (design §11.4). Messages spooled while the
    # session was cold are delivered here, BEFORE the control socket begins
    # listening, so they cannot be interleaved with an errand a client sends
    # over that socket — there is no socket yet. ``runtime.start()`` below is
    # what binds it, on the runtime's own thread, so the ordering this comment
    # describes is now a happens-before across two threads rather than two
    # statements in one coroutine: the drain completes before ``start()`` is
    # called, and the binding happens on the thread ``start()`` creates — so
    # listening strictly follows this point. Note that ``start()`` does NOT
    # WAIT for that bind: it returns while ``_serve`` is still binding (which is
    # why ``wait_until_published`` is awaited below, and why that wait and this
    # guarantee are independent — this one is about ORDER, that one about being
    # able to READ what the boot wrote). Draining after it would race the
    # engaging caller's own prompt and deliver a note written minutes ago after
    # one written just now.
    # A MOVE THAT DID NOT HAPPEN IS SAID BEFORE ANYTHING IS ADMITTED. The engage
    # that started this process may have withdrawn a recorded handoff because
    # its destination is gone (``cwd_move.spawn_cwd_for_session``), which is why
    # the session is here, in its old directory, under a transcript whose last
    # word on the subject is "the next start is in the new one". The drain
    # below is the first thing that can open a turn, so the hold is journalled
    # into the live context ahead of it — awaited, on this loop — rather than
    # left to the move watcher's first tick, which nothing ordered before that
    # turn's first request (agent review round 1, MAJOR-1). No marker, one
    # failed read; never raises.
    await hold_unreachable_cwd_move_at_boot(
        handle, str(getattr(getattr(handle, "_session", None), "session_id", "") or resume or "")
    )
    # Ordinary boot admissions get first refusal, but a new automatic job
    # turn must not hold the boot socket (or its watchdog) behind a provider.
    # The live inbox watcher inherits the same obligation after publication.
    await _drain_inbox_into(handle, allow_job_followup=False)
    await _reconcile_owed_asks(handle)
    await _admit_bridge_host(handle)

    # THE HANDOVER MARKER, consumed here for the same reason the drain is: this is
    # the successor's first act with a materialised session, and the fact it
    # carries ("this boot IS an update that applied") is only true once the
    # messages the window queued have actually been drained — which is the line
    # above. Read-and-clear is one-shot, so a runtime that boots twice reports it
    # once; the pair lands on the handle and ``RuntimeServer`` seeds the record
    # with it, because the record does not exist yet at this point.
    _consume_update_marker(handle)

    # The wake scheduler is armed HERE, after the inbox drain and before the
    # socket listens. A runtime the supervisor starts for an overdue wake has
    # no errand that delivers a prompt — the WakeErrand carries nothing by
    # design — so the wake's turn comes from the session's own catch-up path,
    # which only runs once the scheduler is pumped. Round 2 (U4/Q9) found the
    # cold runtime never called ``async_init``: the runtime started, idled,
    # and exited, and a one-shot wake was consumed without ever running.
    #
    # After the drain so spooled quiet notes land before the wake's turn
    # starts; before the socket so a client's prompt cannot race the catch-up.
    # ``async_init`` is idempotent and degrades to ``ensure_future`` for
    # background work, so a host that also calls it later changes nothing.
    session = getattr(handle, "_session", None)
    # A restored Cloud candidate initializes only on the private owner's
    # activation, after the daemon's handshake. Waiting here would deadlock
    # the very record publication the daemon needs to prove readiness.
    init = getattr(session, "async_init", None)
    if schedule_hold is None and callable(init):
        try:
            result = init()
            if inspect.isawaitable(result):
                await result
        except Exception:  # noqa: BLE001 — an unarmable scheduler is not a dead runtime
            logger.warning("wake scheduler did not arm at boot", exc_info=True)

    # SET BEFORE THE SERVER EXISTS: ``RuntimeServer`` builds the record's
    # capability list from the handle, and ``live-inbox-v1`` promises senders
    # that :func:`_watch_live_inbox` (started below, beside the reaper) reads
    # this runtime's spool while it runs. Only this entry point starts that
    # watcher, so only it may set the flag.
    try:
        setattr(handle, "live_inbox_drain", True)
    except Exception:  # noqa: BLE001 — a handle that refuses it simply does not advertise
        logger.debug("handle does not accept the live-inbox flag", exc_info=True)
    runtime = RuntimeServer(handle, kind=RUNTIME_RECORD_KIND, operator_cap=operator_cap)
    # THE RUN KEY AT ITS OTHER END, announced the moment the run has an identity
    # and before the serving plane can make this process addressable. Removed only
    # by this run's own clean exit (``_clear_run_record``). A later listing
    # compares it with the exit record and treats a different key as "a run died
    # without one", which is what keeps a killed run from wearing its
    # predecessor's time and reason (review round 1, MAJOR-1).
    #
    # ITS WINDOW IS BOUNDED AND STATED: a kill between process entry and this line
    # leaves no run record for that attempt, so a listing in that instant can still
    # show an older departure. It cannot be earlier than this, because the run key
    # is the record's own ``started_at`` and nothing above ``RuntimeServer`` has it.
    _note_run_start(handle, runtime)
    # EVERY WAY THIS RUNTIME CAN BE ASKED TO LEAVE IS ARMED HERE, BEFORE THE
    # SERVING PLANE CAN MAKE IT ADDRESSABLE. That order is the fix for a
    # measured race, not tidiness.
    #
    # ``runtime.start()`` hands ``_serve`` to a thread, and the first thing
    # ``_serve`` does once it holds a bound socket is publish the record —
    # ``RecordPublisher.publish()``, from the constructor by default and
    # explicitly on this deferred boot path. The record is what every sender
    # reads to find this process: ``launch.py``'s wait-for-record loop, the
    # wake supervisor, and the stop ladder's rungs all address a target
    # through it.
    # With the handlers installed after the wait for that publication — where
    # they used to sit — a runtime was ADDRESSABLE WHILE A SIGTERM STILL KILLED
    # IT with the default disposition. Measured on CI, twice, on two platforms
    # (``test_signal_drain_e2e``'s idle cell: exit ``-15`` with an empty
    # runtime-log tail, i.e. no ``exiting (SIGTERM`` line), which is the whole
    # symptom: the record is not unpublished, the lease is not released and the
    # documented drain never runs, because the process simply stops).
    #
    # WAITING ON PUBLICATION IS NOT A WAY AROUND THAT, which is what made the
    # window reachable at all: ``wait_until_published`` settles at the END of
    # ``_serve``'s boot prologue, so the record is already readable for as long
    # as those two boot registrations take to come back from the session's loop.
    #
    # AND NOT EARLIER THAN THIS EITHER, which is a bound rather than a
    # preference. The drain decision this handler takes announces through the
    # serving plane and waits on the handle (``_drain_for_signal``), so above
    # ``RuntimeServer`` there is nothing to decide WITH — and the prologue above
    # can already have a turn in flight (``_drain_inbox_into`` and the wake
    # scheduler's catch-up both open turns), so a handler armed there could only
    # either cut the turn this drain exists to protect or need a deferral
    # machine whose one possible trigger is a sender that signals a pid the
    # record does not yet name. Nothing in this process does that.
    stop = asyncio.Event()
    # What ASKED this runtime to leave. Named because the exit itself is the one
    # event the reference investigation could not attribute: a refresh, a
    # SIGTERM and a torn install all ended the process with nothing written
    # about which it was (design §1.6/§5.3). The reaper and the retire path log
    # their own reason from ``_clean_exit``; this covers the two triggers that
    # dispose directly.
    trigger: dict[str, str] = {}
    # The drain task and the receipts this path writes live on ``routing``
    # (:class:`_SignalState`), which the exit path below reads too.
    routing = _SignalState(stop=stop, trigger=trigger)

    def _on_signal(sig: signal.Signals) -> None:
        """Leave — at the next boundary if a turn is in flight, right now if not.

        The asymmetry this closes: the reaper has always refused to exit under
        live work, while this handler disposed immediately, so a sweep that
        arrived as a signal destroyed exactly the turns residency protects (the
        2026-09-14 incident: 21 runtimes, 32 cut-off turns).

        A signal with NOTHING in flight behaves exactly as it always did — the
        event is set in this same synchronous step, no task, no added latency,
        no change to anything that watches ``stop``.

        A REPEAT signal does NOT shorten the bound. A second SIGTERM is either
        the same fire-and-forget sweep arriving twice or a person pressing a
        key twice, and neither may talk the runtime into discarding the turn it
        is finishing; SIGKILL remains the unrefusable way to end a process that
        truly must end now. The repeat IS logged, because "the signal arrived
        twice and was absorbed" is the sort of thing an incident review has to
        be able to see afterwards.

        THE ROUTING ITSELF LIVES IN :func:`_route_signal` — see that function
        for the order (receipt, then the turn's cause, then the branch) and why
        each step is where it is. This callback stays on the loop because that
        is what the loop requires; it is not the interesting part.
        """
        _route_signal(handle, runtime, sig, state=routing)

    def _on_socket_stop() -> None:
        """The graceful ``stop`` op (``ServingSessionHandle.request_stop``).

        MEASURED ON THIS HEAD, this hook runs on the SESSION's loop: the
        registrant HOPS ``request_stop`` there
        (``RuntimeServer._handle_call_on_session_loop``), so the "arrives from
        another thread" premise this docstring used to state is not what makes
        the set below correct — and it is not stated as the repair any more.
        What makes it correct is ``call_soon_threadsafe``, which is right on
        BOTH loops: ``asyncio.Event.set()`` from a foreign thread sets the flag
        WITHOUT waking the waiter (its callback is scheduled with plain
        ``call_soon`` and no self-pipe write happens), so a loop parked in
        ``select()`` — which is what ``await stop.wait()`` below looks like at
        the syscall level — is not woken until some other timer fires; with
        nothing else armed, never. That failure is what
        ``publication.PublicationGate`` exists for, and why
        ``RuntimeServer._wake_close_wait`` goes through the threadsafe form too.
        Keeping the defensive shape costs one self-pipe write and removes the
        question of which thread a registrant's hop machinery delivers this on —
        a reduced handle, or a future caller that reaches the hook directly,
        included. ``trigger`` is written here and read by the loop below; the
        same hop orders the two, the same way it orders ``stop``.
        """
        trigger.setdefault("why", "socket-stop")
        loop.call_soon_threadsafe(stop.set)

    # WINDOWS CANNOT INSTALL LOOP SIGNAL HANDLERS AT ALL (cross-platform work,
    # 2026-09-18): `add_signal_handler` is overridden only by the UNIX selector
    # loop, so the call raised NotImplementedError out of `amain` — the owner
    # process every attach dials never bound a socket on Windows. The shared
    # helper branches (see procstate.install_loop_signal_handlers). NOTHING IS
    # LOST where it degrades: the socket `stop` op below already converges on
    # the same event, and it is the rung the kill switch uses first.
    #
    # THE ORDER IS PINNED IN SOURCE: see
    # tests/unit/session/runtime/test_signal_drain.py, which fails if this call
    # ever moves back below ``start()``.
    # EVERY DEFAULT-FATAL STOP SIGNAL TAKES THE SAME ROUTE, and the list is explicit
    # rather than derived: SIGTERM and SIGINT are the two a sender has always used,
    # and SIGQUIT/SIGUSR2/SIGALRM are the residual levers a sender that knows the pids
    # would otherwise still hold (all three are default-fatal, and NOTHING in-tree
    # sends them). Installing a handler is what makes a signal non-fatal, so routing
    # them here is the fix, not a wrapper around one. SIGKILL stays unreachable by
    # construction (no handler can exist) — it is the escape hatch and every ladder's
    # last rung. SIGUSR1 is NOT here: it is the task-stack evidence dump, and
    # ``_install_usr1_dump`` owns it — installing it is what keeps it non-fatal, so
    # swallowing it into the stop path would trade a diagnostic for a stop.
    install_loop_signal_handlers(loop, _stop_signal_routes(_on_signal))
    # WHO SENT THIS SIGNAL, armed the moment the handler that answers it exists.
    # ORDER IS THE CONTRACT (see ``siginfo.arm``): `add_signal_handler` and the
    # fallback `signal.signal` both install through ``sigaction``, so arming
    # before this call would leave CPython's action in place and the sensor
    # discarded. Armed here, the sensor sits on top of whichever one the present
    # platform installed, reads the sender out of the kernel's ``siginfo_t`` on
    # the first delivery and chains to the same C action without taking the GIL — so the
    # `_on_signal` path above runs unchanged, and the ``signal_receipt`` it writes
    # can finally name who sent the signal instead of saying ``unavailable``.
    # That gap is what made the 2026-10-30 21:57 fleet stop unfalsifiable: twelve
    # exec workers and at least five runtimes died inside 1.33 s and not one row
    # named a sender. Best-effort by contract: ``arm`` returns False where the
    # platform cannot capture (see its module docstring) and the receipt keeps
    # exactly the wording it has today.
    siginfo.arm(int(signal.SIGTERM))
    # The socket ``stop`` op (the kill switch's graceful rung) and SIGTERM
    # converge on the same event, so the deny → dispose → aclose ordering
    # below runs once, identically, for both triggers. Armed HERE, with the
    # handlers, for their reason: an uninstalled hook is not an error but a
    # FALLBACK — ``request_stop`` disposes the session in place when no trigger
    # is set (``serving.py``), and that sets no stop event — so a ``stop`` op
    # landing in the window would have left a process that never exits, behind
    # a record that still reads as live.
    handle.on_stop_requested = _on_socket_stop
    # THE SERVING PLANE GETS ITS OWN LOOP. ``start()`` rather than
    # ``start_in_process()``, and the whole of the operator-visible defect is
    # that one word: in process, the listener, the welcome, ``ping`` and the
    # heartbeat share an event loop with the turn, so ANY synchronous step of a
    # turn parks all four together. Measured on the audit's rig (50 s block, no
    # client attached): the record crossed into ``wedged`` at t=46.2 s, and a
    # fresh dial connected in 0.01 s and then received NO welcome within 15 s.
    # The same rig with ``start()``: welcome immediate, ``ping`` -> ``pong`` in
    # 0.00 s, and the heartbeat never past 14.2 s. A fresh beat now means the
    # SERVING PLANE ran, which is the claim the surfaces already make.
    runtime.start()
    # WAIT FOR PUBLICATION BEFORE ANYTHING READS THE RECORD. ``start()`` returns
    # while ``_serve`` is still binding on its thread, so ``control_port`` is the
    # constructor's 0 and the record file does not exist yet. The parent polls
    # for the record (``launch.py``'s wait-for-record loop) and so does the wake
    # supervisor, but the boot record's withdrawal and the exit ordering below
    # both read the runtime's own state, so the wait is taken here too rather
    # than left to a caller's convention. A bind that failed releases this latch
    # as well; the answer would be "no control surface", and this path's
    # behaviour on a dead socket is what it always was.
    await runtime.wait_until_published()
    # THE MEMORY STORE'S MAINTENANCE IS OFFERED HERE, once per runtime, after the
    # record is published so it never sits inside the window a viewer waits on.
    # A runtime is the long-lived host a one-shot command is not: the pass (plan
    # +212 MB, up to 60 s) finishes here instead of being killed at exit, which
    # is why ``lop exec``/``lop memory status`` do not offer it (PR #3057 QA
    # round 1, Q1/Q2). The wake supervisor is the primary seat; this covers the
    # hours it is retired. The pass gates itself (6 h interval, cross-process
    # lock), so most runtime starts cost one stamp read on a daemon thread.
    try:
        from local_operator.memory_maintenance import start_background
        from local_operator.paths import config_dir as _memory_config_dir

        start_background(_memory_config_dir())
    except Exception:  # noqa: BLE001 — housekeeping never fails a runtime boot
        logger.debug("memory maintenance offer could not start", exc_info=True)

    # `SIGUSR1` is POSIX-only, so the debug dump is installed only where the
    # constant exists — an unguarded `signal.SIGUSR1` is an AttributeError that
    # would take the whole boot down over an opt-in diagnostic. `is_windows()`
    # is named alongside it because `loop.add_signal_handler` is UNIX-ONLY too
    # (the Windows default Proactor loop takes `BaseEventLoop`'s stub, which
    # raises `NotImplementedError`), so the two absences are one condition: this
    # block is safe to reach on any platform rather than merely skipped because
    # the constant happens to be missing.
    debug_stacks = getattr(signal, "SIGUSR1", None)
    # ON BY DEFAULT, and that is the change the 2026-09-20 freeze forced. This
    # was opt-in (``LOP_RUNTIME_DEBUG_STACKS=1``), and on every one of the five
    # runtime processes found wedged that day — 1.5 to 7.2 h each, all of them
    # parked in a C-level regex call with the transcript taking zero writes —
    # the variable was NOT set on the launcher, so the ONE instrument that could
    # have named the parked await was unavailable and the question "which line?"
    # stayed unanswerable for hours. A diagnostic that must be predicted before
    # the freeze it explains is a diagnostic nobody has when they need it.
    #
    # WHAT IT COSTS: one `add_signal_handler` under a capability probe, off the
    # hot path — nothing here is read per turn. WHAT IT CHANGES beyond the dump:
    # SIGUSR1's default disposition is fatal, so the signal used to kill a
    # runtime outright; it now prints this process's task stacks to the child log
    # instead, which is strictly more than the old behaviour offered and is the
    # convention a debugger and an operator both expect. The opt-out survives
    # (``=0``) for a harness that needs the default disposition back.
    #
    # It is NOT the whole answer to the freeze: this handler is an asyncio signal
    # handler, so like every other Python-level instrument it needs the loop, and
    # a loop parked in a C call never runs it. That class is what
    # ``stall_watchdog``'s C-thread dump covers; this one is for the state the
    # C-thread dump cannot show — a loop that is RUNNING but has its turn parked
    # on an await (round 2, U6).
    task_dump_installed = False
    if not procstate.is_windows() and debug_stacks_enabled() and debug_stacks is not None:

        # SIGUSR1 prints every asyncio task's stack to the child log. The child
        # has no terminal and no attached debugger, and a wedged turn is exactly
        # the state whose cause is "which await is the turn parked in" —
        # invisible to py-spy without root and to the main-thread C dump, which
        # shows the loop idling under a parked task.
        def _dump_task_stacks() -> None:
            session = getattr(handle, "_session", None)
            try:
                subagents = session.running_subagents() if session is not None else 0
            except Exception as exc:  # noqa: BLE001 — the dump must not die
                subagents = f"RAISES {type(exc).__name__}: {exc}"
            logger.info(
                "state: streaming=%s compacting=%s lock=%s queue=%s drain_done=%s "
                "subagents=%s is_busy=%s",
                getattr(session, "_is_streaming", "?"),
                getattr(session, "_compacting", "?"),
                getattr(getattr(session, "_turn_lock", None), "locked", lambda: "?")(),
                len(getattr(handle, "_prompt_queue", [])),
                getattr(getattr(handle, "_prompt_drain_task", None), "done", lambda: "?")(),
                subagents,
                handle.is_busy(),
            )
            sig = getattr(session, "_signal", None)
            logger.info(
                "signal: present=%s aborted=%s abort_requested=%s",
                sig is not None,
                getattr(sig, "aborted", None),
                getattr(session, "_abort_requested", "?"),
            )
            for task in asyncio.all_tasks(loop):
                if task.done():
                    continue
                # The parked await is at the BOTTOM of the coroutine chain:
                # each awaited coroutine's frame hangs off the outer one's
                # cr_await, not its f_back, so format_stack alone prints only
                # the outermost frame. Walk the chain to see where the turn
                # is actually parked.
                lines: list[str] = []
                obj: Any = task.get_coro()
                while obj is not None:
                    frame = getattr(obj, "cr_frame", None) or getattr(obj, "gi_frame", None)
                    if frame is None:
                        break
                    code = frame.f_code
                    lines.append(f"  {code.co_filename}:{frame.f_lineno} in {code.co_name}")
                    obj = getattr(obj, "cr_await", None) or getattr(obj, "gi_yieldfrom", None)
                logger.info("task %r await-chain:\n%s", task.get_name(), "\n".join(lines))

        # THE SIGNAL'S SLOT BELONGS TO THE WATCHDOG, so this process must NOT install a
        # handler for it. There is one sigaction slot per signal, and the leg that serves
        # the class where no Python can run has to own it: `stall_watchdog` registers
        # SIGUSR1 with chaining OFF at its arm and never unregisters, because a revision
        # where the runtime re-registered on top of this block SEGFAULTED a real runtime
        # child (rc=-11, no frames) — faulthandler's chain re-raises against the handler
        # it SAVED and `unregister` restores that stale disposition rather than the live
        # one.
        #
        # THE RUNTIME'S OWN WALK IS REACHED WITHOUT THE SLOT: the watchdog's sampler
        # observes the signal's dump landing in its own file (the same growth observation
        # it already makes for its own fires) and calls this back, and
        # `call_soon_threadsafe` is what puts the walk ON THE LOOP rather than in signal
        # context — which is the whole reason it cannot be that signal's handler itself.
        # WHEN NO PYTHON CAN RUN the walk waits for the loop, and the evidence is already
        # on disk by then: that dump is the leg, this is the bonus it buys back.
        stall_watchdog.notify_on_evidence_signal(
            lambda: loop.call_soon_threadsafe(_dump_task_stacks)
        )
        task_dump_installed = True
    # THE READINESS LINE, and it exists because a TEST must not have to create the
    # condition it is waiting for. The sibling runtime cells used to probe readiness
    # by sending SIGUSR1 every 0.2 s from spawn until this block's effect appeared —
    # a signal storm through boot's thread-churn window, and never a read of a fact
    # the child had stated. Whether that storm or the runner produced the one SIGSEGV
    # is NOT claimed; what the cell needed was a positive fact, and this line is it.
    # One signal after it is the whole probe. (The #116008 all-threads walk is a
    # constraint on the FATAL path added beside this one, not on this asyncio dump:
    # see ``stall_watchdog._enable_fatal_report``.)
    # THE LIST IS NAMED BECAUSE IT IS A BEHAVIOUR: every name in ``_stop_signal_routes``
    # is gated (a signal nothing sanctioned is refused), and the two that are absent
    # are absent for stated reasons (SIGKILL unhandleable, SIGUSR1 the evidence dump,
    # SIGHUP already ignored). A reader asking "can something end this runtime with a
    # signal I have not thought about" answers it from this line.
    logger.info(
        "signal handlers ready: gated clean stop on SIGTERM/SIGINT/SIGQUIT/SIGUSR2/"
        "SIGALRM; SIGKILL unhandleable by design; SIGUSR1 evidence signal %s; "
        "task-dump callback %s",
        "installed" if stall_watchdog.evidence_signal() is not None else "not installed",
        "installed" if task_dump_installed else "disabled",
    )
    # The self-reaper: a phone session nobody watches and nothing runs is a
    # live process doing nothing, and before this it idled FOREVER. Runs
    # beside the signal wait; whichever fires first wins.
    reaper = asyncio.ensure_future(_reaper(handle, runtime, stop))
    # The workload half of the stall bound, beside the reaper because it shares
    # its lifetime exactly: both run for the whole session and both stop with it.
    # SUPERVISED rather than a bare task, because an unobserved tick that dies
    # outlives this process's health by one deadline (see
    # :func:`_watch_stall_beats`, and the incident it documents). Nothing is
    # armed for an in-process host that never went through this module's entry
    # point, where ``beat`` is a no-op.
    stall_beats = asyncio.ensure_future(_watch_stall_beats(stop))
    # The live inbox drain, same lifetime as the two above. See
    # :func:`_watch_live_inbox`; its capability string was advertised on the
    # record from the flag set before ``RuntimeServer`` was constructed.
    live_inbox = asyncio.ensure_future(_watch_live_inbox(handle, stop))
    idle_compact: asyncio.Task[None] | None = None
    _boot_transcript = getattr(getattr(handle, "_session", None), "transcript", None) or getattr(
        getattr(handle, "_session", None), "_transcript", None
    )
    if getattr(_boot_transcript, "_needs_idle_compact", False):
        idle_compact = asyncio.ensure_future(
            _idle_compact_after_boot(handle, _boot_transcript, stop)
        )
    reaper_ran_clean_exit = False
    await stop.wait()
    if idle_compact is not None and not idle_compact.done():
        idle_compact.cancel()
    if routing.draining is not None and not routing.draining.done():
        # The stop came from somewhere else first (the reaper's idle drain, the
        # socket ``stop`` op, or the refresh branch) while a signal-driven drain
        # was still waiting. That drain's remaining job was to set ``stop``,
        # which has now happened, so it is cancelled rather than left to wake
        # against a session that is already disposing.
        routing.draining.cancel()
    if not live_inbox.done():
        live_inbox.cancel()
    if not stall_beats.done():
        # The SUPERVISOR, so this reaches the live tick through its await rather
        # than skipping a dead one: a tick that died and was re-created is not
        # the task this handle names, which is exactly the state the old bare
        # handle could not cancel. A supervisor that has returned (its restart
        # budget exhausted) is ``done`` and owes nothing.
        stall_beats.cancel()
    if not reaper.done():
        reaper.cancel()
    elif _clean_ordering_already_ran(reaper):
        # The reaper completed AND ran the clean ordering, so this path owes it
        # nothing. A reaper that merely woke to find ``stop`` already set gets
        # no such credit — see :func:`_clean_ordering_already_ran`.
        reaper_ran_clean_exit = True
    if not reaper_ran_clean_exit:
        # The reaper logs its own line from ``_clean_exit``; these are the
        # direct-dispose triggers (a signal, or the graceful ``stop`` op).
        boot = getattr(runtime, "_boot_build", None)
        receipt_line = ""
        # ``described`` is read by the exit record below, so it is bound on BOTH
        # arms — an unbound name here would raise on the exit path of every
        # runtime that exited without a signal receipt, which is most of them.
        described = ""
        if routing.receipts and routing.receipts[-1]:
            from local_operator.session.runtime import signal_receipt as _receipt

            described = _receipt.describe(routing.receipts[-1])
            receipt_line = f"; signal receipt: {described}" if described else ""
        # A RUN THAT SURVIVED A SIGNAL SAYS SO HERE, on whichever exit it finally
        # takes. Without this the refused arrivals are only in a log line written
        # at arrival and in the receipt file, and the exit — the moment somebody
        # reads for an answer — would not mention that anything tried.
        if routing.refusals:
            receipt_line += f"; {routing.refusals} refused signal(s)"
        logger.info(
            "session runtime: exiting (%s, pid %d, %s)%s",
            trigger.get("why") or "unknown",
            os.getpid(),
            boot.label() if boot is not None else "<unknown>",
            receipt_line,
        )
        # BEFORE the dispose, and that is the whole ordering: a turn still open
        # here is about to be aborted, and the exit cause this runtime knows
        # about itself (a signal name, the socket stop, "unknown") is the one
        # fact a successor cannot reconstruct from a corpse.
        _note_journal_exit(handle, trigger.get("why") or "unknown")
        # THE DURABLE HALF OF THE SAME FACT, and it has to be written on THIS
        # path too: a SIGTERM or the socket ``stop`` op converges on ``stop``
        # without ever entering ``_clean_exit`` (the reaper's clean ordering is
        # skipped as already-run), so without this line the two most common
        # deliberate departures would leave no exit record at all — silently
        # narrower than the contract that every planned exit is recorded.
        # ``reason`` is the trigger's own token (``SIGTERM``/``SIGINT``/
        # ``socket-stop``); ``detail`` is the receipt's sentence, which is the
        # only human explanation this path computed.
        #
        # ``requested`` FOR THE SOCKET RUNG IS THE CALLER'S FACT, not the marker's
        # (review round 1, BLOCKER): ``control._graceful_stop`` stages its marker
        # after the ack this handler is answering, so the durable evidence is not
        # on disk yet when the exit starts. A client asked this runtime to stop;
        # saying so here is the truth, and every other trigger keeps ``None`` so
        # an unattributed SIGTERM stays False.
        why = trigger.get("why") or "unknown"
        wrote = _note_exit_record(
            handle,
            runtime,
            reason=why,
            detail=described,
            requested=True if why == "socket-stop" else None,
        )
        # The run record goes with the exit record on this path too: absent run
        # record + written exit record is the pair a listing reads as a completed
        # departure, and a SIGTERM/socket stop is one. Gated on the record having
        # LANDED, for the reason in ``_clean_exit`` (review round 2, MINOR-2).
        if wrote:
            _clear_run_record(handle, runtime)
        try:
            handle._deny_pending_gates()
        except Exception:  # noqa: BLE001 — shutdown must proceed
            logger.debug("child gate deny failed", exc_info=True)
        try:
            await handle.dispose()
        except Exception:  # noqa: BLE001
            logger.warning("child session dispose failed", exc_info=True)
    # ``aclose_remote``, not ``aclose``: this is the SESSION's loop and the
    # runtime now owns its own thread, so the owner-loop-only form would raise
    # here — on the exit path that withdraws the boot record two lines below,
    # which an unwrapped raise skips entirely, leaving a record the reaper reads
    # as a runtime that stopped without running its own exit ordering.
    remote = getattr(runtime, "aclose_remote", None)
    if callable(remote):
        await cast(Callable[[], Awaitable[None]], remote)()
    else:  # pragma: no cover - a reduced host that only answers the owner-loop form
        await runtime.aclose()
    # Clean exit, so the boot record goes with it (see ``_clear_boot_record``):
    # a record that outlives its process is the statement "this pid stopped
    # without running its own exit ordering", and this path ran it.
    _clear_boot_record()

    # Under `LOP_RUNTIME_DEFER_MATERIALISE` the transcript and roster sidecar
    # never create the session directory, but the LEASE cannot be deferred —
    # it arbitrates "at most one runtime per session" and lives inside the
    # directory — so a speculatively warmed runtime that was never given real
    # work leaves a lease-only `sessions/<id>/` behind. This exit path USED
    # TO `rmdir` that directory (#622, `_remove_unwritten_session_dir`). It
    # no longer does, and must not: the operator's logs show it firing on a
    # real store, and the rule after that incident is that no exit hook, no
    # startup hook and no sweep removes a session directory on its own
    # judgement — a lease-only directory is exactly what the user-enabled
    # `session.cleanup.remove_empty` policy exists for, and it is off by
    # default. `tests/unit/session/test_no_session_deletion.py` forbids
    # reintroducing an `rmdir` here.
    return 0


#: The fraction of the configured stall bound this teardown gives the SHARED
#: default executor's join, before it stops waiting and names the workers it is
#: waiting on.
#:
#: THE TWO NUMBERS ARE THE SAME NUMBER TODAY, which is the whole reason this is
#: spelled out rather than left alone: ``asyncio.Runner.close`` joins the
#: executor with CPython's own ``THREAD_JOIN_TIMEOUT`` (300 s) and
#: :data:`stall_watchdog.DEFAULT_STALL_S` is also 300 s, so a runtime that
#: decided to leave while an executor worker was still inside a store walk hung
#: in that join and was described by the ONE diagnostic that can name neither
#: the join nor the worker — the stall bound's dump, on a process that had
#: finished its turn (43 of the 182 retained dumps on this host, 24%, had the
#: main thread inside ``Runner.close``). Half is the ratio because it has to hold
#: for every bound an operator can set, not just the default: at 300 s the
#: occupants are named at 150 s, and at the 45 s floor at 22.5 s — still well
#: above any legitimate off-loop call left in flight once a runtime has finished
#: its own work.
_TEARDOWN_EXECUTOR_JOIN_FRACTION = 0.5


def _teardown_executor_join_bound_s() -> float:
    """Seconds this teardown gives the shared executor to join before reporting.

    Derived from the bound the STALL TIMER will actually use
    (:func:`stall_watchdog.bound_seconds`) rather than from a constant of its
    own, so the report is strictly earlier than the fire on every host: an
    operator who tightens the watchdog tightens the number this has to beat, and
    one who switches it off (``0``/``off``) leaves no timer to beat at all — the
    fallback is then :data:`stall_watchdog.DEFAULT_STALL_S`, because the report
    should still have a deadline of its own.
    """
    bound = stall_watchdog.bound_seconds()
    if bound is None:
        bound = stall_watchdog.DEFAULT_STALL_S
    return max(1.0, bound * _TEARDOWN_EXECUTOR_JOIN_FRACTION)


def _report_stuck_executor_workers(bound_s: float) -> None:
    """Name the workers that outlived the bounded join, and dump every thread.

    WHAT THIS IS FOR. A worker stopped in the kernel cannot be reclaimed by
    anything, and the interpreter's own exit joins non-daemon threads whatever
    this code does — so the reading here is not "the process will now leave". It
    is WHO is holding it, taken while the runtime can still say so, so that the
    next launch of the same pool — or the operator reading the log — has a name
    instead of a silent 300 seconds.

    The dump goes to STDERR, which for a spawned runtime is the capture file its
    parent opened (``launch._spawn_runtime`` folds the child's stderr into it),
    i.e. the log an operator already reads. Deliberately NOT the stall
    watchdog's own dump file: that reader keys on a ``FIRED_MARKER`` header and
    has no settledness claim, so a block written by another producer could be
    read as one of its own hangs.
    """
    logger.warning(
        "runtime teardown: the shared default executor did not join within %.0fs of this "
        "runtime finishing its work; every thread is dumped below so the worker holding "
        "this process is named here rather than by the stall bound (pid %d)",
        bound_s,
        os.getpid(),
    )
    faulthandler.dump_traceback(all_threads=True)


async def _join_default_executor(loop: asyncio.AbstractEventLoop, bound_s: float) -> None:
    """Await the shared executor's join, reporting instead of hanging past ``bound_s``.

    The standard library's ``shutdown_default_executor`` accepts its own timeout
    and SWALLOWS the expiry — it warns and abandons the wait — which is the
    recovery needed but not the observation: the wait is bounded here instead,
    so an expiry is ours to see and name rather than a warning nobody reads.
    """
    try:
        async with asyncio.timeout(bound_s):
            await loop.shutdown_default_executor()
    except TimeoutError:
        _report_stuck_executor_workers(bound_s)


def _teardown_loop(runner: asyncio.Runner) -> None:
    """Close a runner's loop, bounding the join on the shared default executor.

    WHY THIS IS WRITTEN OUT rather than left to ``runner.close()``: the standard
    library closes a loop in four steps — cancel the tasks still pending, close
    the async generators, JOIN THE DEFAULT EXECUTOR, close the loop — and the
    join is the only one that can lose minutes, because it is
    ``ThreadPoolExecutor.shutdown(wait=True)`` reached through ``asyncio``'s own
    ``_do_shutdown`` thread (confirmed from a fault-handler traceback of the
    real hang). ``Runner.close`` passes CPython's constant and takes no argument
    for it, and that constant is the same 300 s the stall bound uses; the bound
    has to be one this process chooses, so the step is performed here. The other
    three steps are the standard library's, restated against the public API
    (``all_tasks``/``gather``/``shutdown_asyncgens``/``close``), so nothing here
    depends on a private name.

    NO WORK IS DROPPED, AND THE BOUND IS NOT A BOUND ON THE PROCESS. Expiry
    abandons the WAIT, never the work: the pool is told to stop with
    ``wait=False``, which cancels nothing already queued or running, the queued
    callables still execute, and the interpreter's own exit still joins the
    non-daemon worker. Measured on this failure shape (a worker parked in a FIFO
    read with no writer): the join expired at its bound, the loop closed, and the
    process was still alive afterwards, exiting only when the worker returned.
    What changes is that the operator gets the early NAMED reading in
    :func:`_report_stuck_executor_workers` instead of the anonymous wedge the
    stall bound reports, which is why this is a diagnostic and not a fix.
    """
    loop = runner.get_loop()
    try:
        pending = [task for task in asyncio.all_tasks(loop) if not task.done()]
        for task in pending:
            task.cancel()
        if pending:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.run_until_complete(_join_default_executor(loop, _teardown_executor_join_bound_s()))
    finally:
        # The last step of the standard library's own teardown, and it is what
        # makes an abandoned join land where an expired one does: ``close``
        # shuts the default executor down with ``wait=False`` itself, so no
        # private access is needed to leave the pool stopped-and-not-joined.
        loop.close()


async def _run_amain(operator_cap: bytes | None) -> int:
    """Run ``amain`` and annotate the dump when the asyncio runner starts tearing down.

    THE WHOLE OF FINDING D (2026-09-23 convergence round) IS THE ``finally`` BELOW, and
    its position is the mechanism rather than a style choice. ``main`` constructs
    a ``Runner``, runs this coroutine, and only THEN tears the runner down: it cancels
    the remaining tasks, runs async-generator shutdown and joins the default executor
    (``shutdown_default_executor`` -> ``_do_shutdown`` -> ``Thread.join``, under this
    branch's own bound, not CPython's). Those phases run OUTSIDE this coroutine,
    so the ``finally`` is the last moment a Python thread of ours is alive to say which
    phase the process has entered — and it is exactly the phase the operator's store
    kept losing: 17-27 dumps whose loop sits in asyncio shutdown with the death
    unattributed, because nothing in the artifact said the loop was in teardown rather
    than in work that stopped reporting.

    NAMED FOR WHAT IS KNOWN, NOT FOR WHAT USUALLY FOLLOWS: 'asyncio runner teardown
    started; executor join may follow'. Task cancellation and async-generator shutdown
    precede the join, so a line claiming the join would name the wrong phase for the
    fires that land in the first two.

    SYNCHRONOUS AND UNCONDITIONAL BY DESIGN: the annotation is a no-op when nothing is
    armed (every in-process host, every TUI, the whole test suite), so this wrapper
    costs an unarmed runtime one attribute read, and it cannot raise — a diagnostic must
    never be the reason a shutting-down runtime fails to leave.
    """
    try:
        return await amain(operator_cap=operator_cap)
    finally:
        stall_watchdog.note_runner_teardown()


def main() -> int:
    # A WAKE MARKER IS THIS PROCESS'S IDENTITY, NOT ITS CHILDREN'S. Drop it from
    # the live environment before anything can spawn, so a tool child (or a
    # `lop serve` started from this session's shell) never carries the
    # supervisor's token into runtimes no supervisor forked (#3028 review r4,
    # MAJOR-2). The stop sweep reads this process's EXEC-TIME environment, which
    # this does not rewrite. Stdlib-only import, so it costs nothing at boot.
    from local_operator.wakes.owned_runtimes import forget_inherited_marker

    forget_inherited_marker()

    # THE TOKENIZER WARM STARTS FIRST, before the log file, the imports and the
    # lease: it is the only piece of boot work that nothing else on this path
    # touches until the user's first message has already been sent, so
    # overlapping it costs nothing and removes ~120 ms from this process's
    # time-to-first-token (see ``compaction.tokens.warm_tokenizer``). It is a
    # daemon thread whose failure mode is "the cost moves back to where it was"
    # — never a boot failure.
    #
    # WRAPPED, INCLUDING THE IMPORT. The callee cannot raise; the import can,
    # and this sits ABOVE ``configure_file_logging``, so an escaping exception
    # would kill the child before there is anywhere to write down why — a
    # failed attach with no traceback, which is the failure shape
    # ``_spawn_runtime``'s capture file exists to end.
    try:
        from local_operator.compaction.tokens import warm_tokenizer_in_background

        warm_tokenizer_in_background()
    except Exception:  # noqa: BLE001 — a warm-up must never be the failure
        logger.debug("tokenizer prewarm unavailable at boot", exc_info=True)

    # THIS RUNTIME HOSTS ITS OWN SESSION, so a ``LOCAL_OPERATOR_SESSION_ID`` it
    # inherited (it was started from a tool's shell) names the parent and would
    # misattribute this process's audit rows (#3436 review R1-1). Dropped before
    # the log, the lease, the session and anything that can spawn; after the
    # warm-start above only because ``secrets.access`` is not a stdlib import.
    from local_operator.secrets import access as _secrets_access

    _secrets_access.forget_inherited_session_id()

    # A child has no terminal and no inherited log stream — without this its
    # warnings (a failed prompt, a dead provider) vanish, which is how a
    # silently-dropped turn went undiagnosed. It writes a file of its own; why
    # that is not the daemon's is the paragraph below.
    #
    # BOUNDED and quiet, unlike the `logging.basicConfig(level=INFO,
    # filename=...)` this replaces, which wrote an UNBOUNDED file and handed the
    # root level to INFO so every wire client logged one record per request.
    # `configure_file_logging` pins those clients to WARNING and bounds the file
    # at LOG_TOTAL_MAX_BYTES, so a chatty or wedged runtime costs a fixed
    # ceiling per writer instead of the disk.
    #
    # The file is the runtimes' OWN (`runtime.log`), not the daemon's
    # `mobile.log`: the daemon's log is a launchd StandardOutPath whose fd can
    # never be reopened, and bounding a file means RENAMING it, so a runtime
    # rotating the daemon's log would move the daemon's stream out of what
    # `lop mobile logs` reads. `lop mobile logs` reads both.
    from local_operator.logger import configure_file_logging
    from local_operator.paths import runtime_log_path

    target = runtime_log_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    if configure_file_logging(path=target, level=logging.INFO) is None:
        logger.warning("session runtime could not open a log file; records stay on stderr")
    # THE RUNTIME'S LANGUAGE. This child is its own process: ``cli.main``'s boot
    # activation belongs to whoever spawned it (often the server or the desktop
    # relay, never the runtime), so without this every active-locale render here
    # — the notices re-rendered for viewers (``serving._notice_text_for_viewer``),
    # ``tr`` resolvers, the settings registry copy — stayed on the renderer's
    # ``en`` default under an ``fr`` config (desktop fr census, 2026-11). Once,
    # before the session exists; later switches are followed by
    # ``serving.attach_language_config_watch``. Read-only and never raises.
    from local_operator.i18n.boot import activate_resolved_locale

    activate_resolved_locale()
    # THE OPERATOR CAPABILITY IS READ HERE, and it is read from a DESCRIPTOR
    # rather than from argv/env/a file: a model-run ``bash`` tool can read any of
    # those (the record is 0600 under this same uid, which is the defect), and
    # the 32 bytes travel on an inherited fd the spawner closes as soon as it has
    # written them. Read above the lease and the session construction, and closed
    # inside the reader — by the time this process serves anything the descriptor
    # is gone from its table, so no tool subprocess can inherit it. ``None``
    # means no capability was handed over: ordinary operations keep working and
    # every authority-increasing request is refused. AFTER the logging setup, so
    # a malformed handoff's warning actually lands in ``runtime.log``.
    from local_operator.harness.approval import read_operator_cap_from_argv

    operator_cap = read_operator_cap_from_argv(sys.argv[1:])
    # The stall bound was armed in the entry point, before this file existed, so
    # its dump path is named here — next to the log a person reads after a
    # freeze, which is where they need it. A no-op when nothing is armed, i.e.
    # for every in-process caller of this function.
    stall_watchdog.announce()
    # One record per runtime, naming its own process: this file is shared by every
    # runtime child, so a reader has to be able to attribute a line to the
    # process that wrote it.
    logger.info("session runtime started: pid %d", os.getpid())
    # OOM ORDERING (Linux): mark this runtime — and, by inheritance, every tool
    # command and subagent it spawns — as a preferred OOM victim over the mesh
    # relay, whose unit asks for the opposite (``network.relay.RELAY_OOM_SCORE_ADJUST``).
    # A 2 GB node lost its relay to the OOM killer while session work survived,
    # which took every session on the device off the mesh. Raising one's own score
    # needs no privilege; a failure is logged and the runtime boots regardless.
    from local_operator import memory_guard

    if sys.platform.startswith("linux") and not memory_guard.raise_own_oom_score():
        logger.info("session runtime could not raise its oom_score_adj; continuing")
    # THE TEARDOWN IS EXPLICIT so that its executor join can be bounded and, when
    # the bound expires, DIAGNOSED (:func:`_teardown_loop`, reached from the
    # ``finally`` below). ``asyncio.run`` is the implicit form of the same four
    # steps, with CPython's 300-second constant on the join — the same number as
    # :data:`stall_watchdog.DEFAULT_STALL_S`, which is exactly how a departing
    # runtime came to be reported by the stall bound instead of by its own
    # teardown.
    runner = asyncio.Runner()
    try:
        # THROUGH THE WRAPPER, NEVER ``amain`` DIRECTLY: the wrapper's ``finally`` is what
        # annotates the dump with the runner's own teardown phase, and it has to run
        # BEFORE ``_teardown_loop`` starts that teardown. Calling ``amain`` here would put
        # the note after the join it exists to explain — or, on the path where the join
        # never returns, never write it at all. See :func:`_run_amain`.
        return runner.run(_run_amain(operator_cap=operator_cap))
    except KeyboardInterrupt:
        return 0
    finally:
        # THE LOOP IS CLOSED WHILE THE BOUND IS STILL ARMED, which is the order
        # ``asyncio.run`` left behind and is kept deliberately: the teardown's own
        # join bound is strictly below this one (see
        # :func:`_teardown_executor_join_bound_s`), so the join now reports and
        # gives up well BEFORE the timer would, and a wedge anywhere else in the
        # teardown still gets the dump-only fire it gets today.
        _teardown_loop(runner)
        # A clean exit cancels the bound and writes its own outcome over the
        # header — the file STAYS, because the evidence is its content (the
        # fired marker), never its existence: a SIGKILL leaves the same file an
        # armed runtime has. See ``stall_watchdog``'s docstring for why nothing
        # here deletes anything. Reached on every graceful leave — the drain's,
        # the reaper's and a plain stop's — and never on the paths that exit
        # from the C thread (that is the point of the file).
        stall_watchdog.disarm()
        # Withdrawn with the bound, and for the same reason: a handle left here
        # would outlive its own runtime for any in-process caller of ``main``,
        # and the probe would then judge a disposed session.
        global _live_handle
        _live_handle = None


if __name__ == "__main__":
    # The Linux comm axis (see :func:`procname.brand_this_process`): macOS names
    # this child from the image its parent exec'd it through, Linux has no such
    # image, so the process has to name itself. Called in the ``__main__``
    # branch rather than inside ``main()`` because ``main()`` is callable
    # in-process, and a comm set on the CALLER's thread would outlive the call.
    from local_operator import procname

    procname.brand_this_process()
    # THE STALL BOUND IS ARMED HERE, AND ONLY HERE, for the same reason the comm
    # branding is: this branch is reachable by ``python -m`` alone, i.e. by a
    # real runtime child (``launch._spawn_runtime``, ``mobile/daemon.py``), while
    # ``main()`` and every constructor are reachable in-process. The C timer is
    # process-global and shared with the two pytest-side watchdogs
    # (``tests/e2e/watchdog.py``, ``tests/shard_stall_watchdog.py``), so arming
    # it from a library path would let an in-process boot silence a CI stage's
    # only bound; see ``stall_watchdog``'s docstring and
    # ``tests/unit/session/runtime/test_runtime_stall_watchdog.py``, which pins
    # both halves of that. Arming before ``main()`` also means a stall during
    # boot — the window nothing else can report — is bounded and named.
    # ``fatal_report=True`` is the entry point's alone: it points CPython's fatal
    # signal handler at the stall dump, so a native death of an armed runtime leaves
    # a thread and a frame instead of an empty stderr. The handler is process-global
    # and is deliberately NOT installed by an in-process caller of ``arm`` — see the
    # argument's docstring. It covers the crash class measured on 2026-10-20 (run
    # 39411075050: an armed runtime child died SIGSEGV before publication with no
    # stack anywhere); the dump is the one artifact a reader already opens.
    stall_watchdog.arm(probe=_progress_probe, busy=_busy_probe, fatal_report=True)
    sys.exit(main())
