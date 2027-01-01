"""One definition of "the install on disk has been replaced under this process".

``lop-update`` (and :func:`local_operator.update.perform_upgrade`) used to
replace the installed tree IN PLACE, so a long-lived process could find itself
running a build that no longer exists on disk. Under the generation layout it no
longer does: an install lands in its OWN tree and the stable path is a pointer
(``local_operator.update`` documents the layout), so what moves is which build
the POINTER names, not the files any running process holds. The watch is
unchanged and still worth having, for a reason that has changed rather than
gone: it is now the CONVERGENCE path that retires a runtime on a superseded
generation once it is idle, where it used to be the only thing standing between
a running process and a tree being deleted under it. Two processes on this host
must react the same way to that: a session runtime
(:mod:`local_operator.session.runtime.process`)
and the ``lop serve`` daemon (:mod:`local_operator.server.retire`). Three things
decide what such a process may do about it — how often to look
(:data:`BUILD_CHECK_S`), how long a fresh install must sit before it is trusted
(:data:`BUILD_SETTLE_S`), and how far to spread the exits when many processes
notice the same update (:data:`BUILD_STAGGER_S`).

They live in ONE module because the two callers must not disagree. A settle rule
that is 10 s in the runtime and 5 s in the daemon is a torn-tree race in whichever
copy a later edit forgets: the whole point of the settle is that a process about
to hand over to a successor does not spawn it out of a half-written
site-packages, and the guard only works where every participant shares it.

**Why this module is light.** It is stdlib only, and :mod:`local_operator.update`
— which reaches ``importlib.metadata``, ``urllib`` and ``subprocess`` — is
imported FUNCTION-LOCALLY inside :func:`build_changed`, the one function that
needs it. That matters for both importers: the runtime is spawned as a child on
every engage and the daemon's module is imported by ``generate_openapi`` and by
every ``lop serve``, so an import that dragged ``update`` in at module scope
would be paid by processes that may never watch a build at all. It is also why
this is NOT a section of :mod:`local_operator.update`: that module is the heavy
one, and neither of these callers may pay for it.

It also carries the WARM-WINDOW term of the residency predicate — the "a wake is
about to fire" reason a runtime stays resident, :data:`WARM_WINDOW_S` and
:func:`wake_within_window` — and that one is here for a sharper version of the
same reason. The handle that asks it (``ServingSessionHandle.may_refresh``)
cannot import the runtime module to reach the helper: an import of a module with
no ``sys.modules`` entry is answered from DISK, and the state that matters is
exactly the one where the runtime's own files have been replaced — so the
function-local import raised ``ImportError``, the reaper read a failing
predicate as "not idle", and a draining runtime could never reach its exit
(QA round 1, Q-1). A stdlib-only module that BOTH sides already import is the
only home that is still importable at that moment.

The constants are re-exported by ``session/runtime/process.py`` under the names
that module has always published (``BUILD_CHECK_S``, ``_build_changed``, …) so
nothing outside this module had to change when the definition moved here.
"""

from __future__ import annotations

import asyncio
import enum
import logging
import os
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Final, Literal, TypeVar

if TYPE_CHECKING:
    import concurrent.futures

    from local_operator.update import BuildStamp

_T = TypeVar("_T")

logger = logging.getLogger(__name__)

#: How often an idle process re-reads the install on disk. Cheap (one
#: dist-info lookup + one 60-byte file), but there is no reason to do it on
#: every 250 ms reaper tick: a runtime that is already idle can afford to
#: notice an update within a few seconds, and a busy one never checks.
BUILD_CHECK_S = 5.0

#: A freshly written install is not a stable one: ``lop-update`` runs
#: ``uv tool install --force`` (which rewrites site-packages over several
#: seconds) and THEN writes ``.lop-source``. Retiring against a half-written
#: tree would spawn a successor that imports a mix of two builds. Require
#: the marker's mtime to be at least this old before acting on it.
#: Env-overridable ONLY so the e2e stage can flip a fake marker and observe
#: the retirement within its budget; production never sets the variable.
BUILD_SETTLE_S = 10.0

#: After the refresh predicate first holds, sleep a uniform random slice of
#: this before re-checking and retiring. This host runs ~16 resident
#: runtimes; ``lop-update`` would otherwise have all of them notice on the
#: same tick and their viewers spawn sixteen successors within a second.
#: Spread over 20 s the eager re-engages average ≤1 spawn/s. Same env
#: override rule as the settle: test-only.
#:
#: The daemon's internal injected-callback tests reuse this refusal window.
#: Production daemon polling announces only and never staggers toward an exit
#: (see ``server/retire.py``); runtime retirement above is unchanged.
BUILD_STAGGER_S = 20.0


#: THE UPDATE WINDOW'S BOUNDS. A timing family of their own, beside the watch
#: timings above and for the same reason they are here: two processes and any
#: front end reading the record must not disagree about how long a window may be
#: silent.
#:
#: How long an UPDATE WINDOW may hold the admission lock WITHOUT a heartbeat
#: before every waiter treats it as DEAD.
#:
#: WHAT THE WINDOW IS. An idle runtime that decides to move to the build on
#: disk publishes ``SessionRecord.updating`` and opens a window in which it
#: QUEUES admissions for the successor instead of refusing them (the incident
#: of 2026-09-19: a whole fleet on a superseded build refusing the operator's
#: messages with "send it again once the session is running again", recoverable
#: only with ``/stop`` + ``/resume``). The window is the one moment at which a
#: message is neither run here nor handed back, so it is also the one place the
#: runtime could turn "briefly unavailable" into "wedged" — hence a bound.
#:
#: WHY FIVE SECONDS. The window's own work is an announcement plus an exit
#: (~1 s measured on an idle handover; see ``_refresh_for``), so 5 s is 5x the
#: healthy path and still short enough that a person waiting on a queued message
#: does not experience the session as hung. It is deliberately of the same order
#: as :data:`BUILD_CHECK_S` — an update that cannot complete inside one build
#: check is a failure to report, not a wait to keep paying.
#:
#: HERE, beside the other build-watch timings, for the reason the module
#: docstring gives for the settle: the runtime and the ``lop serve`` daemon (and
#: any front end that reads the record) must not disagree about how long a window
#: may be silent, because the one that measured a shorter bound would declare a
#: healthy window dead and start refusing — the very failure this replaces.
UPDATE_LOCK_S = 5.0

#: How often a window heartbeats while it is making progress.
#:
#: MUST BE WELL UNDER :data:`UPDATE_LOCK_S`: a heartbeat at or above the bound
#: means a live window is indistinguishable from a dead one at every sample, so
#: the bound would fire against healthy handovers. 1 s gives five beats inside
#: the bound — enough that a stalled loop is the only way to lose it, which is
#: what the bound is for (a blocked event loop cannot heartbeat, and that is
#: exactly the session a front end must stop waiting on).
UPDATE_LOCK_HEARTBEAT_S = 1.0


#: THE ROTATION ANSWERS, one definition each.
#:
#: A runtime answers ``lop refresh`` with the sentence it decided from
#: (``Server._refresh_if_idle``) and the caller routes on that sentence rather
#: than re-deriving the decision (``session/runtime/control.refresh_session``),
#: so the two ends are a WIRE CONTRACT and a reword at either end fails
#: SILENTLY: the matcher misses and falls through to its generic ``kept``
#: branch, turning a diagnosis into "was not moved: …" (review round 2, NIT-1).
#: They live HERE, beside the settle question they describe, for the reason
#: ``types.LEAVING_ON_SIGNAL`` gives for living in ``types``: one module both
#: ends import, so a reword is a loud failure at one call site instead of a
#: silent drift across three literals.

KEPT_MATCHES = "kept: build on disk matches"

#: The install on disk has moved and has not settled yet. Distinct from
#: ``KEPT_MATCHES`` on purpose: a caller must never read one as the other, and
#: collapsing them into "already current" with a zero exit status IS the D1/M2
#: defect this answer exists to fix (PR #1141).
KEPT_UNSETTLED = "kept: the install on disk has not settled yet"

#: THE RETIRED HEDGE, honoured FOR EVER rather than only during a rollout.
#:
#: Before the two answers above existed, one runtime sentence covered both: a
#: runtime that had not judged a freshly moved marker said this, and so did one
#: whose install genuinely matched. It is still spoken by every runtime started
#: before this change — a running process keeps its own code until build skew
#: retires it, and that skew window is precisely the window ``lop refresh`` is
#: aimed at (its own docstring says its first run is ``lop-update``) — so a
#: caller that matched only ``KEPT_MATCHES`` would miss the whole fleet that
#: exists at update time and answer "already current" about an install that has
#: moved. ``KEPT_MATCHES`` is therefore matched as a PREFIX, which covers this
#: sentence too: honouring the retired string is a cross-version contract, not
#: an implementation detail to be tidied away later.
KEPT_MATCHES_OR_UNSETTLED = "kept: build on disk matches (or has not settled)"

#: The disk read behind the refresh decision did not answer within
#: :data:`BUILD_READ_TIMEOUT_S` (or raised). Deliberately NOT a prefix of
#: ``KEPT_MATCHES``: an unanswered read says nothing about whether the install
#: matches, so the caller must route it to its generic ``kept`` branch rather
#: than report the runtime current.
KEPT_UNREADABLE = "kept: the install on disk could not be read in time"


#: How long an ASYNC caller waits for one off-loop build read before it gives
#: the tick up (:class:`OffLoopBuildRead`). Equal to :data:`BUILD_CHECK_S`, the
#: cadence of every caller, and that is the reasoning rather than a coincidence:
#: a healthy read is one dist-info lookup plus a 60-byte file (milliseconds), so
#: a read still running when the NEXT check would be due has already cost that
#: check, and waiting longer only delays noticing ``stop``. The incident it
#: bounds (Mac watchdog, 2026-11-17: a 145 s ``importlib.metadata`` read under
#: 19.2/20.5 GB swap) is ~30x this, so no setting near the healthy distribution
#: could make it a successful read anyway — the timeout only decides how soon
#: the caller stops WAITING. It never stops the read: a thread cannot be
#: cancelled, which is why the reader below refuses to start a second one.
BUILD_READ_TIMEOUT_S = BUILD_CHECK_S


class _Unknown(enum.Enum):
    """The type of :data:`READ_UNKNOWN`: a sentinel distinct from ``None``. An
    enum member (and ``Final`` below) so ``x is READ_UNKNOWN`` narrows for pyright."""

    TOKEN = "unknown"


#: "The read did not answer this tick": timed out, raised, or the previous read
#: is still stuck in its thread. NOT ``None``, because ``None`` is an ANSWER
#: here — "nothing moved" from ``build_changed``, and "the handover no longer
#: holds, withdraw it" from ``handover_build``. Folding a stalled read into the
#: second would withdraw a true announcement on a slow disk, so every caller
#: must test for this first and skip the tick: no announcement, no withdrawal,
#: no retirement, no restart.
READ_UNKNOWN: Final = _Unknown.TOKEN

#: The session reaper's latest confirmed (running, installed) upgrade. One
#: session per process; keep the snapshot here, not in runtime.process (run
#: as __main__), so synchronous tool validation can read it without disk I/O.
session_upgrade: tuple[str, str] | None = None


def note_session_build(
    boot: BuildStamp | None, observed: BuildStamp | Literal[_Unknown.TOKEN] | None, *, settled: bool
) -> None:
    """Record a completed reaper read, not a skipped probe or the drain's latch.

    Work can win the race to retire after either recheck. The exit read skips
    the settle window, so it can invalidate the hint but never establish one.
    """
    global session_upgrade
    if boot is None or observed is READ_UNKNOWN or observed is None:
        session_upgrade = None
        return
    pair = (boot.version, observed.version)
    if settled:
        session_upgrade = pair if is_older(boot, observed) else None
    elif pair != session_upgrade:
        session_upgrade = None


class OffLoopBuildRead:
    """Run one synchronous build read OFF the event loop, bounded, at most one
    in flight, warning once per failing streak.

    WHY THIS EXISTS. ``disk_build``/``installed_build`` end in
    ``importlib.metadata`` file reads. Called directly from a coroutine, a read
    that blocks blocks the whole loop: on 2026-11-17 the desktop ``serve``
    daemon stalled 145 s in ``retirement_poll -> build_changed -> disk_build ->
    read_text`` under heavy swap, and its watchdog re-exec'd it — a build CHECK
    restarted the very process it exists to keep serving. Every async caller of
    those reads goes through one instance of this (one per watching task, since
    the streak and the in-flight read are per caller).

    THE CONTRACT. ``await reader(fn, *args)`` returns ``fn(*args)``, or
    :data:`READ_UNKNOWN` when the read raised, did not finish within
    ``timeout_s``, or an earlier read of this reader is still running. It never
    raises (cancellation of the CALLER still propagates, as it must for
    shutdown) and never blocks the loop beyond scheduling the thread.

    AT MOST ONE READ IN FLIGHT. A timed-out thread keeps running — Python cannot
    cancel it — so starting a fresh one every tick of a long stall would stack
    a thread per ``BUILD_CHECK_S`` into the default executor (145 s = ~29) and
    contend for the same swapped-out pages. Instead the stuck read is kept and
    every tick until it finishes answers ``READ_UNKNOWN`` at once; its late
    result is discarded, because the next tick re-reads the disk fresh and a
    stale answer is exactly what must not be acted on.

    ONE WARNING PER STREAK. The first unanswered read of a streak logs WARNING
    (console logging runs at WARNING, so a quieter line would be invisible);
    the rest of the streak is DEBUG, and the first answered read after it logs
    one INFO recovery line.
    """

    def __init__(
        self,
        what: str,
        *,
        timeout_s: float | None = None,
        executor: "concurrent.futures.Executor | None" = None,
    ) -> None:
        self._what = what
        self._timeout_s = BUILD_READ_TIMEOUT_S if timeout_s is None else timeout_s
        self._executor = executor
        self._inflight: "asyncio.Future[Any] | None" = None
        self._failing = False

    @property
    def failing(self) -> bool:
        """Is this reader inside a streak of unanswered reads?"""
        return self._failing

    async def __call__(
        self, fn: "Callable[..., _T]", *args: object
    ) -> "_T | Literal[_Unknown.TOKEN]":
        if self._inflight is not None and not self._inflight.done():
            return self._unanswered("the previous read is still running")
        if self._executor is not None:
            loop = asyncio.get_running_loop()
            try:
                future: asyncio.Future[Any] = loop.run_in_executor(self._executor, fn, *args)
            except Exception as exc:  # noqa: BLE001 — unreadable / closed executor is unknown
                return self._unanswered(f"{type(exc).__name__}: {exc}")
        else:
            future = asyncio.ensure_future(asyncio.to_thread(fn, *args))
        # A read abandoned by the timeout may still FAIL later; retrieve that
        # so asyncio does not log "exception was never retrieved" for a result
        # this reader has already decided not to use.
        future.add_done_callback(_consume_outcome)
        self._inflight = future
        try:
            # ``shield``: a timeout (or the caller being cancelled) must not
            # cancel the future, or ``done()`` would turn true while the thread
            # is still stuck and the next tick would start a second one.
            value = await asyncio.wait_for(asyncio.shield(future), self._timeout_s)
        except asyncio.TimeoutError as exc:
            # Since 3.11 ``asyncio.TimeoutError`` IS the builtin, so a read that
            # itself raised TimeoutError (a network mount's own deadline) lands
            # here too. Only the future tells the two apart: a read that gave up
            # is done with that exception, a read still running is not done.
            # Both are unknown either way; the log must name the one that
            # happened, or a fast failure reads as a slow disk (review n1).
            if future.done() and not future.cancelled() and future.exception() is exc:
                return self._unanswered(f"the read raised {type(exc).__name__}: {exc}")
            return self._unanswered(f"no answer within {self._timeout_s:g} s")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — an unreadable build is "unknown", never fatal
            return self._unanswered(f"{type(exc).__name__}: {exc}")
        if self._failing:
            self._failing = False
            logger.info("%s: the build read is answering again", self._what)
        return value

    def _unanswered(self, why: str) -> "Literal[_Unknown.TOKEN]":
        if not self._failing:
            self._failing = True
            logger.warning(
                "%s: the build read on disk did not answer (%s); skipping this check "
                "and keeping the current state — nothing is announced, withdrawn or "
                "retired on an unanswered read",
                self._what,
                why,
            )
        else:
            logger.debug("%s: build read still unanswered (%s)", self._what, why)
        return READ_UNKNOWN


def _consume_outcome(future: "asyncio.Future[Any]") -> None:
    if not future.cancelled():
        future.exception()


def positive_seconds(raw: str, default: float) -> float:
    """``raw`` as a positive float, else ``default``.

    The build-watch timings are constants in production and only the e2e stage
    shortens them (``LOP_BUILD_CHECK_S``, ``LOP_BUILD_SETTLE_S``,
    ``LOP_BUILD_STAGGER_S``), so a malformed or non-positive value falls back
    to the constant rather than disabling the protection it names. ``0`` is
    deliberately NOT accepted for the settle: a zero settle is the torn-tree
    race this constant exists to prevent, and a test that wants "fast" can say
    ``0.1``. The readers below spell their variable names out as literals so
    the ambient-environment audit (``test_ambient_env_isolation``) can see them.
    """
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def build_check_seconds(default: float | None = None) -> float:
    """``LOP_BUILD_CHECK_S`` (test-only) or ``default`` (defaults to :data:`BUILD_CHECK_S`)."""
    base = BUILD_CHECK_S if default is None else default
    return positive_seconds(os.environ.get("LOP_BUILD_CHECK_S", ""), base)


def build_settle_seconds() -> float:
    """``LOP_BUILD_SETTLE_S`` (test-only) or :data:`BUILD_SETTLE_S`."""
    return positive_seconds(os.environ.get("LOP_BUILD_SETTLE_S", ""), BUILD_SETTLE_S)


def build_stagger_seconds() -> float:
    """``LOP_BUILD_STAGGER_S`` (test-only) or :data:`BUILD_STAGGER_S`."""
    return positive_seconds(os.environ.get("LOP_BUILD_STAGGER_S", ""), BUILD_STAGGER_S)


def update_lock_seconds() -> float:
    """``LOP_UPDATE_LOCK_S`` (test-only) or :data:`UPDATE_LOCK_S`.

    Read through a function for the reason the settle and the stagger are (the
    e2e stage has to fail a window inside its budget), and read from a CALLER's
    scope rather than captured at import so ``monkeypatch.setattr`` moves the
    bound the rung actually applies.
    """
    return positive_seconds(os.environ.get("LOP_UPDATE_LOCK_S", ""), UPDATE_LOCK_S)


def update_lock_heartbeat_seconds() -> float:
    """``LOP_UPDATE_LOCK_HEARTBEAT_S`` (test-only) or :data:`UPDATE_LOCK_HEARTBEAT_S`."""
    return positive_seconds(
        os.environ.get("LOP_UPDATE_LOCK_HEARTBEAT_S", ""), UPDATE_LOCK_HEARTBEAT_S
    )


class UpdateLock:
    """The update window's heartbeat-checked admission lock.

    WHAT IT GUARDS, AND WHAT IT DOES NOT. It does not gate the ADMISSION — an
    admission arriving during a window is queued, never blocked (see
    ``serving.ServingSessionHandle.prompt``), so nothing acquires this to be let
    in. What it does is make the window's liveness OBSERVABLE: a holder beats
    while it is making progress, and a holder that stops beating for
    :data:`UPDATE_LOCK_S` is DEAD, so the rung that opened the window abandons the
    handover and keeps the build it is running rather than waiting forever.

    THAT IS THE SPEC'S "never deadlocked" IN ITS ONLY MECHANICAL FORM. A lock
    whose holder is not required to prove progress can always be held by a holder
    that has stopped — which is how the operator's fleet ended up needing
    ``/stop`` + ``/resume``. Because the deadline is on the HEARTBEAT rather than
    on the acquisition, a blocked event loop (the one way a cooperating holder can
    silently stop beating) expires the window by itself.

    Stdlib-only and thread-safe, like everything else in this module: the runtime
    beats from its own loop, while a front end that wants to ask "is this window
    still alive" reads the same object from another thread.

    ``monotonic`` rather than ``time.time``: a clock step must not be able to
    expire a live window, and it must not be able to keep a dead one alive either.
    """

    __slots__ = ("_lock", "_held", "_handler", "_pair", "_beat")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._held = False
        self._handler = ""
        self._pair = ""
        self._beat = 0.0

    def acquire(self, pair: str, handler: str = "", *, now: float | None = None) -> bool:
        """Take the lock for ``pair``. ``False``: somebody else holds it.

        Deliberately non-blocking and non-queueing: a window that cannot be
        opened is not a window to wait for (the rung keeps serving and tries
        again on its next check), and a waiter is exactly the deadlock the
        heartbeat exists to make impossible.

        A stale holder is OVERWRITTEN rather than refused — that is the other half
        of the bound, and the reason :meth:`expired` is consulted here at all. It
        goes through the UNLOCKED helper because this method already holds the
        mutex: calling the public :meth:`expired` would re-enter a non-reentrant
        lock and wedge every caller (found by
        ``test_a_second_holder_cannot_take_the_lock``, which is why that cell exists
        rather than a shorter assertion about ``held``).
        """
        with self._lock:
            if self._held and not self._expired_locked(now):
                return False
            self._held = True
            self._handler = handler
            self._pair = pair
            self._beat = time.monotonic() if now is None else now
            return True

    def heartbeat(self, *, now: float | None = None) -> None:
        """Restart the deadline. No-op when not held — a beat with no window is
        a bug in the caller's ordering, not a state to invent here."""
        with self._lock:
            if not self._held:
                return
            self._beat = time.monotonic() if now is None else now

    def release(self) -> bool:
        """Drop the lock, whether or not it had expired. ``True`` if it was held."""
        with self._lock:
            held, self._held = self._held, False
            self._handler = ""
            self._pair = ""
            return held

    @property
    def held(self) -> bool:
        return self._held

    @property
    def handler(self) -> str:
        """Who opened the window (a cause label: ``stale-build``, ``idle-exit``)."""
        return self._handler

    @property
    def pair(self) -> str:
        """The build pair the window is moving to, as published on the record."""
        return self._pair

    def last_heartbeat(self, *, now: float | None = None) -> float:
        """The last beat, or ``now`` when nothing is held.

        Read by tests and by a front end that has to explain a dead window; the
        ``now`` fallback is what keeps a released lock from looking infinitely
        stale to a caller that never checks ``held`` first.
        """
        with self._lock:
            if not self._held:
                return time.monotonic() if now is None else now
            return self._beat

    def remaining(self, *, now: float | None = None) -> float:
        """Seconds left before this window is DEAD. ``0.0`` when not held."""
        with self._lock:
            if not self._held:
                return 0.0
            at = time.monotonic() if now is None else now
            return max(0.0, self._beat + update_lock_seconds() - at)

    def expired(self, *, now: float | None = None) -> bool:
        """Has this window stopped proving it is alive?

        A lock that is NOT held is not expired — it is absent, which is a
        different answer and the one every "may I open a window" question
        wants (see :meth:`acquire`).
        """
        with self._lock:
            return self._expired_locked(now)

    def _expired_locked(self, now: float | None) -> bool:
        """The expiry test with the mutex ALREADY HELD. Callers: :meth:`expired`
        and :meth:`acquire`, the second of which must not re-enter."""
        if not self._held:
            return False
        at = time.monotonic() if now is None else now
        return at - self._beat >= update_lock_seconds()

    def heartbeat_interval(self) -> float:
        """How often a holder should beat, from the one constant that defines it."""
        return update_lock_heartbeat_seconds()


def update_pair_text(boot: "BuildStamp | str | None", newer: "BuildStamp | str | None") -> str:
    """``"0.59.9 → 0.59.11@ead71b6"`` — the pair an update window publishes.

    The clean form of :func:`build_pair`: that one is a PARENTHETICAL composed to
    trail a cut-off sentence (``" (old → new)"``), while this one is a field value
    the fleet surfaces print inside their own sentence, so the brackets and the
    leading space would be quoted prose rather than punctuation. One of each,
    because the two callers have genuinely different jobs and threading a
    ``parens: bool`` through one function would make both call sites unreadable.

    ``""`` when either label is unreadable: a window that cannot name the pair is
    still a window (the phrases fall back to "the build on disk"), and inventing
    half a pair would publish a move nobody can act on.
    """
    old = _label(boot)
    new = _label(newer)
    if not old or not new:
        return ""
    return f"{old} → {new}"


def _label(stamp: "BuildStamp | str | None") -> str:
    """A build's label, for a stamp or an already-rendered label. ``""`` for none."""
    if stamp is None:
        return ""
    if isinstance(stamp, str):
        return stamp
    label = getattr(stamp, "label", None)
    return str(label()) if callable(label) else ""


#: A runtime whose own scheduler will fire a wake within this window stays
#: resident instead of exiting and paying a ~1.2 s cold start (plus the
#: supervisor's tick latency) to come back for it. Chosen to exceed
#: ``MIN_WAKE_INTERVAL_MS`` (60 s, harness.wake) by a margin: a session with
#: the tightest allowed recurrence then never thrashes exit → spawn → exit
#: once a minute, because the next fire is always inside the window. Anything
#: due further out is cheaper to leave to a cold spawn than to hold ~283 MB
#: for. Not env-tunable on purpose — it pairs with a constant in the wake
#: layer, and a knob would let the two drift apart.
WARM_WINDOW_S = 90.0


def wake_within_window(handle: object, *, now_ms: int | None = None) -> bool:
    """Term 2 of the residency predicate: does this runtime's OWN scheduler
    have a wake due within ``WARM_WINDOW_S``? Read through the handle (an
    optional capability, probed) so reduced test handles and older handle
    implementations that never grew the accessor behave as "no wakes" rather
    than crash the reaper.

    Failing open is the policy on purpose: a broken accessor must not pin the
    runtime it was asked about. See this module's docstring for why the
    function lives here rather than in the module that used to define it.
    """
    accessor = getattr(handle, "next_wake_due_at", None)
    if not callable(accessor):
        return False
    try:
        due_at = accessor()
    except Exception:  # noqa: BLE001 — a broken accessor must not pin the runtime
        logger.debug("next_wake_due_at failed; treating as no wake", exc_info=True)
        return False
    if not isinstance(due_at, int) or isinstance(due_at, bool):
        return False  # None, or a shape this reaper does not understand
    now = int(time.time() * 1000) if now_ms is None else now_ms
    return due_at - now <= WARM_WINDOW_S * 1000


#: A runtime whose own MONITOR scheduler has a check due within this window
#: stays resident. Wider than :data:`WARM_WINDOW_S` on purpose, and equal to
#: the monitor scheduler's ``RETRY_CAP_MS`` (900 s): every backoff a monitor
#: can be in — an unavailable MCP tool, failing checks — re-checks inside
#: 15 minutes, so a session holding ANY live monitor at the common cadences
#: (1–15 min) never idle-exits between its own ticks. The measured defect this
#: closes: a monitor armed at 20:08 lost its runtime at 20:14 (the 90 s wake
#: window never saw it), the reply it was watching for landed at 20:17, and no
#: tick ran for 260 minutes. A monitor due further out than this is left to the
#: wake supervisor's monitors pass, which re-engages the session at its due
#: time — residency is a cost optimisation, the supervisor is the guarantee.
#: Kept a literal rather than imported from ``monitors.scheduler`` because
#: this module must stay stdlib-only (see :func:`wake_within_window` for why a
#: draining runtime still has to be able to import it).
MONITOR_WARM_WINDOW_S = 900.0


def monitor_within_window(handle: object, *, now_ms: int | None = None) -> bool:
    """Term 2's monitor leg: is one of this runtime's armed monitors due
    within :data:`MONITOR_WARM_WINDOW_S`?

    The sibling of :func:`wake_within_window`, with the same probe-and-fail-open
    policy: read through ``handle.next_monitor_due_at()`` (which already
    excludes disabled and expired rows), and treat a missing or broken accessor
    as "no monitor" so it can never pin a runtime it cannot read. It does NOT
    look at the drain latch — the callers own that, because "a rollover or
    lop-update drain must still win" is a residency rule, not a fact about the
    schedule.
    """
    accessor = getattr(handle, "next_monitor_due_at", None)
    if not callable(accessor):
        return False
    try:
        due_at = accessor()
    except Exception:  # noqa: BLE001 — a broken accessor must not pin the runtime
        logger.debug("next_monitor_due_at failed; treating as no monitor", exc_info=True)
        return False
    if not isinstance(due_at, int) or isinstance(due_at, bool):
        return False
    now = int(time.time() * 1000) if now_ms is None else now_ms
    return due_at - now <= MONITOR_WARM_WINDOW_S * 1000


def build_prefix() -> str | None:
    """Where to read THIS process's install stamp from: ``sys.prefix``.

    The BOOT sample's prefix, so the e2e stage's fake tree stands in for this
    process's own generation — which under the generation layout is a different
    question from :func:`disk_prefix`, and answering them with ONE prefix is how
    a stamp with this build's version and the pointer's ref gets built.

    ``LOP_BUILD_PREFIX`` exists ONLY so the e2e stage can point a real runtime
    (or a real ``lop serve``) at a temp directory carrying a fake
    ``.lop-source`` and flip it under the process. Nothing outside ``tests/e2e``
    sets it, and a production process that inherited it by accident would merely
    compare against a marker that never changes — it can never retire early.
    """
    return os.environ.get("LOP_BUILD_PREFIX") or None


def disk_marker_prefix() -> str | None:
    """Where the DISK install's marker — and its age — is read from.

    The POINTER's generation in production, which is the install whose freshness
    the settle window is about: under the generation layout this process's own
    tree is written once and never touched, so its marker's age says nothing
    about whether the build the pointer names has stopped being rewritten. Left
    as the boot prefix it would read the running tree's old marker and report
    "settled" about an install that had only just landed — disabling the settle
    exactly where it is still doing work.

    ``LOP_BUILD_PREFIX`` overrides it for the same reason it overrides the boot
    prefix: the e2e stage's temp tree stands in for a generation, and its fresh
    marker is what that stage flips.

    ``None`` means "this interpreter's own tree", which is what
    :func:`local_operator.update.build_marker_age_s` does with it and what the
    pre-generation behaviour was. Reachable only when the pointer cannot be
    resolved, in which case no move can be detected either and the settle is
    never consulted.
    """
    override = os.environ.get("LOP_BUILD_PREFIX")
    if override:
        return override
    from local_operator import update as update_mod

    try:
        root = update_mod.current_install_root()
    except Exception:  # noqa: BLE001 — an unreadable pointer is "no answer here"
        logger.debug("install pointer unreadable", exc_info=True)
        return None
    return str(root) if root is not None else None


def boot_build() -> "BuildStamp | None":
    """The stamp of the install on disk RIGHT NOW, or ``None`` if unreadable.

    The BOOT SAMPLE: a watcher takes this once at startup and compares every
    later read against it, which is the only way "the build moved under me" can
    be answered (see :func:`build_changed`). ``None`` — an editable checkout
    with no marker of its own, an unreadable dist-info — is not an error here:
    it means this process can never prove a move, so it never retires. That is
    the safe direction and it is deliberate (design-build-skew §6.5: a
    developer's worktree must not retire because they touched a file).
    """
    from local_operator import update as update_mod

    try:
        return update_mod.installed_build(build_prefix())
    except Exception:  # noqa: BLE001 — an unreadable boot stamp is "no baseline"
        logger.debug("boot build stamp unreadable; no build watch", exc_info=True)
        return None


def handover_build(boot: "BuildStamp | None") -> "BuildStamp | None":
    """The build the install on disk is PROVEN to have moved to, or ``None``.

    This is the reading both phases of the daemon's watch are made of: the
    detection that announces a handover, and the re-check every announced tick
    makes to ask whether the handover it announced is still the state of the
    install (``server/retire.py``). ``build_changed`` adds the settle window to
    it; the announced phase deliberately does not, because a move that has
    already been announced does not need to settle twice.

    ``None`` means the question is unproven, and it covers three shapes:

    * **the install is back to ``boot``** — a ``lop-update`` that failed and was
      rolled back, or one superseded by the running build. The process is the
      right one after all, so an announcement written earlier is withdrawn and
      the daemon goes on serving (review round 2, MINOR-2: the announcement used
      to be written once and never re-read, so the daemon still latched, exited
      and removed its record — leaving a reader a ``retiring_to`` that named a
      build no longer on disk);
    * **the stamp cannot be resolved into a build at all** — see
      :func:`proves_a_move`, the fail-closed rule QA round 2's OBS-1 asked for;
    * **there is no install on disk to compare against** — an editable checkout,
      or a machine whose pointer cannot be resolved. See
      :func:`local_operator.update.disk_build`, which is the ONE place that
      decides; the exception/unreadable case below is the same direction for the
      same reason.

    A DIFFERENT build than the one announced is NOT ``None``: it is the move the
    caller re-announces onto rather than leaving for a build that has already been
    replaced. A build strictly older than the boot stamp **by version** is
    ``None`` — see :func:`is_older`, which orders versions only, so an equal
    version with a differing ref is still a move — because leaving for a lagging
    pointer would walk the fleet backwards (review round 1, R-3; round 3, R3-6).
    """
    if boot is None:
        return None
    from local_operator import update as update_mod

    try:
        on_disk = update_mod.disk_build(build_prefix())
    except Exception:  # noqa: BLE001 — an unreadable stamp is "no change"
        logger.debug("build stamp unreadable; no refresh", exc_info=True)
        return None
    if on_disk is None or on_disk == boot or not proves_a_move(boot, on_disk):
        return None
    return on_disk


def proves_a_move(boot: "BuildStamp", on_disk: "BuildStamp") -> bool:
    """Does ``on_disk`` read as a BUILD, rather than as a stamp nobody could read?

    WHY THIS GUARD IS HERE AND NOT IN ``update``. ``update.source_ref`` maps an
    absent, unreadable, empty or non-commit ``.lop-source`` to ``""`` (and
    ``write_source_marker`` documents why each of those must never raise), so
    ``installed_build`` answers a VERSION-ONLY stamp for all of them. That stamp
    is legitimate evidence of a move after a wheel upgrade — the marker reads
    ``pypi <version>``, the version itself moved, and the label
    ``0.54.39`` vs ``0.54.40`` names the handover honestly. It is *not* evidence
    of a move when the version is unchanged, because the ref is the PRIMARY key
    precisely for that case: ``lop-update`` builds from ``main`` while
    ``pyproject.toml`` still names the last release, so two genuinely different
    builds share one version string and only the recorded commit tells them
    apart. A version-only stamp that differs from a ``version@ref`` boot stamp
    therefore says "I could not read the ref", not "the build moved" — and
    leaving a process behind for a build it could not read is the failure QA
    round 2 measured on a real daemon (OBS-1: ``chmod 000`` on an aged marker,
    production settle, and the daemon announced, latched, exited and removed its
    record onto ``0.54.39``).

    It lives at this layer because the fix belongs to whoever ACTS on the answer
    rather than to the reader: ``update.py`` is deliberately total and silent
    (``installed_build`` is called from a runtime's construction path, where
    raising would stop every runtime on the host), and a caller that only
    COMPARES labels is right to treat an unreadable ref as a difference. Only a
    caller about to leave a process behind has to be strict, and both of this
    module's callers are.
    """
    if not on_disk.version and not on_disk.source_ref:
        # Nothing at all could be read: no dist-info, no marker. A stamp like
        # this labels as "unknown" and is not a build to leave for.
        return False
    if is_older(on_disk, boot):
        # A move BACKWARDS is not a handover to leave for. Reachable whenever the
        # pointer lags the build a process loaded — a migrated host whose legacy
        # uv-tool tree is still advanced in place by ``uv tool install --force``
        # has exactly that shape — and acting on it retires a running runtime
        # onto the older build (review round 1, R-3).
        #
        # This covers VERSION-orderable lags only. A lag by commit alone (equal
        # version, older ref) is still a move here: the ref cannot be ordered
        # without asking git, and refusing every different ref would break the
        # same-version rebuild the ref comparison exists to detect (see
        # ``is_older``).
        return False
    if on_disk.source_ref:
        return True
    return on_disk.version != boot.version


def is_older(candidate: "BuildStamp", than: "BuildStamp") -> bool:
    """Is ``candidate`` an OLDER build than ``than``, by version?

    Only versions can be ordered here: the ref is a commit id, and ``lop-update``
    builds from ``main`` while ``pyproject.toml`` still names the last release, so
    two genuinely different builds routinely share one version string. Equal
    versions therefore answer ``False`` — "not older", because the direction is
    unknown rather than backwards.

    WHAT THAT LEAVES UNSHIELDED, stated here because the prose elsewhere ("a
    lagging pointer no longer retires a live runtime onto it") is narrower than
    this function: an EQUAL version with a differing ref still reads as a move, so
    a pointer lagging by commit alone is still followed. Deliberate, not
    overlooked — that shape is this host's ordinary one (a rebuild of the same
    version is exactly what the ref comparison exists to detect), and abstaining
    on it would leave the fleet that cannot order refs permanently unconverged,
    which is a worse failure than following a hand-run downgrade of an unchanged
    version. Review round 2, R2-3.

    WHERE THE ORDER MATTERS (review round 1, R-3). Under the pre-generation
    layout a differing stamp could only mean "the tree this process holds was
    rewritten", which is forward in practice. The compared tree is now the one the
    POINTER names (``update.disk_build``), and a pointer may legitimately LAG: a
    host that has adopted the layout while its legacy uv-tool tree keeps being
    advanced in place has an older generation under ``current`` than the build its
    processes loaded. Unordered, that difference read as an update — the runtime's
    soft refresh and hard-stale bound would retire a live runtime onto the OLDER
    build, ``_spawn_interpreter`` would engage the fleet onto it, and the TUI's
    drift notice printed the two labels reversed ("was updated … 0.55.11 →
    0.55.10"). Ordered once here so the runtime, the spawn path and the notice
    cannot disagree.
    """
    from local_operator.update import parse_version

    candidate_version = parse_version(candidate.version)
    other_version = parse_version(than.version)
    if candidate_version is None or other_version is None:
        return False
    return candidate_version < other_version


def _settle_elapsed() -> bool:
    """Has the install marker on disk aged past the settle window?

    The settle term of :func:`build_changed`, extracted because
    :func:`pending_build` needs the SAME answer to the opposite question. Two
    readings of one marker that could disagree (one asking "may I act yet", the
    other "is the move merely young") is exactly the drift ``BUILD_SETTLE_S``
    exists to prevent, so both go through here.

    ``False`` for an unreadable or missing age — "younger than the settle, or
    unknowable: the install may still be mid-write" — which is "not settled" in
    the safe direction: it defers a retirement and describes a refresh as
    incomplete rather than claiming either is done. There is no retry logic
    here because none is needed: the marker only gets older, so the next check
    is the retry.
    """
    from local_operator import update as update_mod

    try:
        age = update_mod.build_marker_age_s(disk_marker_prefix())
    except Exception:  # noqa: BLE001 — an unreadable marker is "not settled", not a dead watcher
        # The SETTLE read is guarded for the same reason the stamp read in
        # ``handover_build`` is, and the reason is the consequence rather than
        # the likelihood: this function is called from a background watcher on
        # BOTH sides (the daemon's retirement poll and the runtime's refresh
        # check), and an exception here used to leave that task dead — for the
        # daemon, a process that never retires, silently (review round 1,
        # MINOR-3).
        logger.debug(
            "build marker age unreadable; treating the install as unsettled", exc_info=True
        )
        return False
    return age is not None and age >= build_settle_seconds()


def build_changed(boot: "BuildStamp | None") -> "BuildStamp | None":
    """The build now on disk, if it differs from ``boot`` AND has settled.

    ``None`` means "nothing to do": same stamp, an unreadable stamp, a boot
    stamp that was never captured (a reduced test server), a stamp that does not
    read as a build (see :func:`proves_a_move`), or a marker still inside the
    settle window (see ``BUILD_SETTLE_S``). Editable checkouts have no
    ``.lop-source`` and a constant version, so they never trip this — by design,
    matching ``design-build-skew.md`` §6.5: a developer's worktree runtime must
    not retire because they touched a file.

    THE LAST TWO SHAPES ARE DIFFERENT FACTS and :func:`pending_build` is how a
    caller tells them apart; this function answers only "may I act now", which
    is what both of its callers need.
    """
    on_disk = handover_build(boot)
    if on_disk is None:
        return None
    if not _settle_elapsed():
        return None
    return on_disk


def pending_build(boot: "BuildStamp | None") -> "BuildStamp | None":
    """The build on disk that has MOVED but has not settled yet, or ``None``.

    The complement of :func:`build_changed` on the same two reads, for the one
    caller that has to report the difference: ``lop refresh`` asks a runtime
    "are you on the build on disk", and the runtime used to answer
    ``kept: build on disk matches (or has not settled)`` for both shapes. Inside
    the settle window that sentence is FALSE about a runtime still on the old
    build, and the window is not an edge case for that command — its own
    docstring says its first run is ``lop-update``, i.e. the operator invokes it
    in exactly those seconds. Telling them "already current" (with a zero exit
    status) about a fleet that is about to rotate is the kind of wrong answer
    that stops an operator looking (D1/M2, PR #1141).

    ``None`` for a genuinely-matching install, and for every unreadable-stamp
    shape ``handover_build`` refuses — in those the settle window is not what is
    being described.
    """
    on_disk = handover_build(boot)
    if on_disk is None or _settle_elapsed():
        return None
    return on_disk


def moved_and_unsettled(version: str, source_ref: str) -> bool:
    """The settle question about a stamp somebody ELSE published.

    :func:`pending_build` asks it about the stamp THIS process booted from. A
    caller holding a DISCOVERY RECORD — the build a runtime published about
    itself — needs the same answer about a build it never loaded, and that
    caller is ``lop refresh``: the answer it reads comes from the runtime's own
    code, so inside the settle window after ``lop-update`` the whole live fleet
    is still running the PREVIOUS build and can only answer what that build
    knew. Reading the marker here is what makes the caller honest about those
    runtimes without asking anything of them (design round 2 D1 / UX round 2
    U6 / QA round 2 O1, PR #1141); ``control.refresh_session`` carries the full
    argument.

    ``False`` when the record published no stamp at all: with nothing to
    compare, the marker cannot be said to have moved PAST it, so the runtime's
    own "matches" stands rather than being second-guessed.

    An UNREADABLE OR ABSENT MARKER AGE counts as NOT SETTLED, which is
    ``_settle_elapsed``'s documented direction rather than a new rule — the
    install may still be mid-write, and the cost of the doubt is one more ask.
    A read that RAISES is the other fallback (``False``: no evidence of a
    move), because this is called while composing a receipt for a person and a
    failed probe there must not become a traceback.
    """
    if not version and not source_ref:
        return False
    try:
        from local_operator.update import BuildStamp

        # ``pending_build`` is the ONE definition of this question; asking it
        # again here in terms of a raw marker read is how the two ends would
        # come to disagree about the same file.
        return pending_build(BuildStamp(version=version, source_ref=source_ref)) is not None
    except Exception:  # noqa: BLE001 — a failed probe is "no evidence", not a crash
        logger.debug("settle question unanswerable for a published stamp", exc_info=True)
        return False


def build_pair(boot: "BuildStamp | None", newer: "BuildStamp") -> str:
    """``" (old → new)"`` for the cut-off reason, or ``""`` without a boot stamp.

    The build pair is what makes a retirement self-explaining to whoever reads
    the reason later: "the process retired" is only actionable when it names
    which build it left for.
    """
    if boot is None:
        return ""
    return f" ({boot.label()} → {newer.label()})"
