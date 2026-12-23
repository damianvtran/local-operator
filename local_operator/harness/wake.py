"""Scheduled wakes — built around a pure schedule layer plus a live
``WakeScheduler``.

Splits cleanly into a pure layer (shape, parsing, recurrence math — zero
timers) and a live layer (:class:`WakeScheduler`, which owns the schedules and
a single armed timer). Persistence lives in the session transcript as a
``wake_schedules`` custom entry, handled by the caller via the ``persist``
callback; this module never touches disk.

Key semantics carried over from the reference scheduler:

- ``parse_wake_duration`` REJECTS bare numbers (``60`` reads as both seconds
  and milliseconds; guessing wrong is a runaway loop) but ACCEPTS compounds
  (``8h30m``): summing unit-suffixed terms has no such ambiguity.
- Missed occurrences are SKIPPED, not replayed: a laptop asleep six hours owes
  one hourly check, not six. The skip is not silent, though — on a resume that
  adopts overdue schedules, :meth:`WakeScheduler.take_missed` reports how many
  occurrences each schedule skipped so the delivery can say "this wake fired
  late, N occurrences were missed" instead of impersonating a punctual one.
- ``build_wake_schedule`` returns the error as a STRING rather than raising, so
  the tool's failure path is a sentence the model can act on.
- ``MAX_ARM_MS`` caps the armed timer at one minute; long-dated wakes re-check
  the wall clock on a tick so sleep/clock-skew/timezone changes are absorbed.
- asyncio has no ``timer.unref()`` — the scheduler MUST be :meth:`disposed
  <WakeScheduler.dispose>` explicitly so a pending wake never keeps the event
  loop alive.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from typing import Any, Awaitable, Callable, Literal, NotRequired, Sequence, TypedDict

# ``pydantic`` is deliberately NOT imported here any more: the only pydantic
# types this module ever touched were the two DTOs, and they moved to
# ``harness.wake_types``. Keeping the import would leave this module paying the
# very cost the split removed, for nothing.
#
#: The two wake DTOs and the interval constant they constrain live in
#: :mod:`local_operator.harness.wake_types`, and are imported here rather than
#: defined here — see that module's docstring. The short version: ``WakeSchedule``
#: is part of the SHARED vocabulary (``harness.types`` annotates
#: ``WakeSchedulerProtocol`` with it), and a shared type defined beside the
#: scheduler it belongs to dragged this module's ~203 ms import onto every entry
#: point that touches ``harness.types``. Re-exported here, so every existing
#: ``from local_operator.harness.wake import WakeSchedule`` keeps working and both
#: import paths hand back the SAME class object (asserted by a test — two classes
#: with one name would silently make ``isinstance`` false at one call site).
from local_operator.harness.wake_types import (
    MAX_WAKE_MESSAGE_CHARS as MAX_WAKE_MESSAGE_CHARS,
)
from local_operator.harness.wake_types import MAX_WAKE_SCHEDULES as MAX_WAKE_SCHEDULES
from local_operator.harness.wake_types import (
    MIN_WAKE_INTERVAL_MS as MIN_WAKE_INTERVAL_MS,
)
from local_operator.harness.wake_types import DueWake as DueWake
from local_operator.harness.wake_types import WakeOrigin as WakeOrigin
from local_operator.harness.wake_types import WakeSchedule as WakeSchedule

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PAST_AT_GRACE_MS = 5_000

MAX_ARM_MS = 60_000  # never arm further out than this; re-check on a tick
MIN_ARM_MS = 25  # no zero-delay re-entry loop
SUSPENDED_RECHECK_MS = 15_000  # how often a due wake asks whether it may fire yet
LOAD_GRACE_MS = 2_000  # an overdue wake adopted at resume fires shortly AFTER load

#: How far AHEAD a runtime the wake supervisor started delivers this session's
#: other wakes (see :meth:`WakeScheduler.load`'s ``pull_forward_ms``). A cold
#: boot (median 11.4 s, then ~147 s resident) paid for one wake also delivers
#: the session's wakes coming due within this window, each with its own id and
#: original due time, instead of a second cold boot minutes later.
#:
#: PULLED FORWARD, NEVER HELD: no wake is delivered later than it would have
#: been. Holding the earlier wake for its siblings was the first design; on the
#: scout's 2026-11-21..24 fire timelines (3.57 days, 2,878 cold boots, only
#: supervisor-started fires grouped) holding one-shots for 15 min removed 20
#: boots (0.7%), pulling every row forward within 15 min removed 118 (4.1%)
#: (5 min: 13, 0.5%; 30 min: 423, 14.7%). 15 min is the approved bound on how
#: EARLY a wake may be delivered. INVARIANT: a pulled row is delivered at most
#: this long before its own due time, exactly once, and a recurring one keeps
#: its cadence: its next due is computed from its own original due time.
WAKE_COALESCE_WINDOW_MS = 15 * 60 * 1000

#: How overdue a wake can be at load and still be a cold-boot DELIVERY rather
#: than a fire MISSED while the session was down: the supervisor's engage
#: deadline (``WAKE_DEADLINE_S`` = 180 s) plus one re-read slice (``SLICE_S``
#: = 10 s). A supervisor-raised runtime always loads its wake overdue (by the
#: engage + boot latency, the supervisor log's ``took``: n = 2,878 cold boots
#: 2026-11-21..24, median 11.4 s, p99 119.6 s, MAX 173.8 s — the bound sits
#: 16.2 s above the observed max; the engage deadline caps ``took`` at 180 s
#: and a sweep picks a due row up within one slice, so a PUNCTUAL supervisor
#: delivery stays inside it), and labelling that "missed while the session was
#: down" told the model a punctual fire had been missed (session 316765a40496:
#: 85 such notices in 3.57 days, every one a distinct on-time wake). A test pins
#: this sum against the supervisor's constants.
#:
#: APPLIES TO EVERY SESSION LOAD, not only supervisor-started runtimes (round 1,
#: R1): an operator opening a session whose single wake came due < 190 s ago
#: also reads "delivered at this start". That is deliberate — no runtime was
#: running, the wake is delivered within the same latency a supervisor boot
#: has, and nothing was skipped. Anything later, or a recurring row that
#: skipped an occurrence, keeps the "missed while the session was down" text.
COLD_BOOT_DELIVERY_MS = 180_000 + 10_000


def _visible(schedule: WakeSchedule) -> bool:
    """A row the visible catch-up may name: not an internal or hidden timer."""
    from local_operator.wakes.store import is_internal_wake_row

    return not (is_internal_wake_row(schedule) or getattr(schedule, "hidden", False))


def _pullable(schedule: WakeSchedule) -> bool:
    """Whether a row may be delivered ahead of its due time (see ``load``)."""
    from local_operator.harness.wake_types import OPERATOR_WAKE_ORIGINS

    if schedule.origin in OPERATOR_WAKE_ORIGINS or getattr(schedule, "notify", False):
        return False
    return _visible(schedule)


def take_supervisor_started() -> bool:
    """Whether the wake supervisor started this runtime — answered ONCE.

    Reads and REMOVES ``owned_runtimes.SUPERVISOR_STARTED_ENV`` (stamped only
    by the supervisor process into the runtimes it forks). Removing it is the
    point: the first session in the runtime to load its wakes is the served
    session, and nothing the runtime later starts (a subagent, a peer session,
    a tool's subprocess) may inherit the claim and pull its own wakes forward.
    """
    import os

    from local_operator.wakes.owned_runtimes import SUPERVISOR_STARTED_ENV

    return os.environ.pop(SUPERVISOR_STARTED_ENV, "") == "1"


WAKE_SCHEDULES_CUSTOM_TYPE = "wake_schedules"
WAKE_PROMPT_MESSAGE_TYPE = "wake_prompt"

#: The accepted time forms, as one sentence fragment, shared by EVERY refusal
#: that reads a wake time: ``build_wake_schedule``'s invalid-``at`` AND
#: invalid-``until`` sentences, plus both flag-translation refusals in ``lop wake
#: create``. All four spell it here, because ``until`` is read by the same parser
#: as ``at`` and the CLI rejects an unreadable ``when``/``until`` BEFORE the
#: validator ever sees the string — a second wording there is the one a person at
#: a terminal actually reads, and a refusal that does not name the accepted forms
#: (nor the local rule that makes a bare clock ambiguous) teaches nothing about
#: the mistake. One constant, so the tool, the CLI and the desktop route cannot
#: describe the same value four different ways.
WAKE_TIME_FORMS = (
    "use a delay ('+30m'), a LOCAL clock time ('HH:MM' or 'local:HH:MM', read in this "
    "machine's zone), or an ISO-8601 timestamp with an offset ('2026-11-05T18:45:00Z') "
    "for an absolute instant"
)

#: The scratchpad clause carried by every wake envelope. A wake is the turn with
#: the LEAST context around it — no user message, no recent tool result naming a
#: path — so it is the turn where the standing scratchpad rule is least likely to
#: be in front of the model at all, while a scheduled run's own files (logs,
#: snapshots, bookkeeping) are exactly the shape of scratch that otherwise lands
#: in ``/tmp``. Named rather than inlined for two reasons: it repeats in EVERY
#: delivery, which is the one place a per-turn token cost multiplies, and the
#: human-surface stripper (``harness.rows.wake_receipt_headline``) has to drop the
#: same bytes this formatter writes — a second literal copy is how those two
#: silently stop agreeing and model-facing markup reaches a person.
WAKE_SCRATCH_CLAUSE = "Your own files (logs, snapshots) belong in scratchpad://."

#: Engine-armed cadence wake id prefixes. Even when a one-shot cadence wake
#: carries ``notify=True`` (e.g. an extra proactive check-in), it is NOT a
#: user-requested reminder and stays on the actionable-only posture cue.
_CADENCE_WAKE_PREFIXES: tuple[str, ...] = ("aida-", "librarian-")

_DURATION_UNITS_MS = {
    "s": 1_000,
    "m": 60_000,
    "h": 3_600_000,
    "d": 86_400_000,
    "w": 604_800_000,
}
# Compound durations are allowed ("8h30m", "1h 30m", "1h30m15s"), so the
# pattern matches the FULL string and findall() walks it term by term. A
# single ^(\d+)([unit])$ shape used to be the only accepted form, which made
# "8h30m" a hard error even though it is the most natural way to say it.
_DURATION_RE = re.compile(r"^\s*(?:\d+\s*[smhdwSMHDW]\s*)+$")
_DURATION_TERM_RE = re.compile(r"(\d+)\s*([smhdwSMHDW])")
# ``local:`` prefixes a clock reading so the LOCAL-ness is stated rather than
# inferred (see :class:`WakeTime`). It rides in the clock pattern instead of a
# second grammar, but the prefix on its own is checked separately below: a
# string that says ``local:`` and is not then a valid clock must FAIL, never
# fall through to the ISO branch — ``fromisoformat`` would read a naive
# timestamp in this machine's zone anyway, so silently accepting the leftover
# would be the very ambiguity the prefix exists to remove.
_CLOCK_RE = re.compile(r"^\s*(?:local\s*:\s*)?(\d{1,2}):(\d{2})\s*$", re.IGNORECASE)
_LOCAL_PREFIX_RE = re.compile(r"^\s*local\s*:", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Shape
# ---------------------------------------------------------------------------
#
# ``WakeSchedule`` and ``DueWake`` are DEFINED in ``harness.wake_types`` and
# re-exported by the import block at the top of this module. They are not
# repeated here on purpose: a second definition would be a second class, so
# ``isinstance`` against one import path would be false for an object built
# through the other, and the failure would be silent. See that module for why
# they live away from the scheduler.


class MissedWakeOccurrence(TypedDict):
    """One schedule's skipped occurrences between shutdown and resume.

    ``occurrences`` counts the strictly-past, never-delivered due times,
    clamped to the remaining ``limit`` budget — the count the delivery
    accounting uses. ``due`` is the UNCLAMPED count of how many times the
    wake actually came due while down (:func:`due_while_down`); the two
    differ for a ``limit``-bounded recurring wake, and ``due`` is the one to
    show the agent so a long stretch of downtime is not understated.
    """

    schedule: WakeSchedule
    occurrences: int
    due: int
    #: True for a row NOT yet due that a supervisor-started runtime pulled
    #: forward into this delivery (see ``WakeScheduler.load``).
    early: NotRequired[bool]


#: Why a schedule stopped repeating. Only these three are ever produced:
#: a non-repeating wake fires once, a repeating one runs out of ``limit``
#: fires, or its next occurrence would land past ``until_at``. Cancelling a
#: wake removes it through ``update`` and never retires it.
WakeRetireReason = Literal["one-shot", "limit", "until"]


class WakeBuilt(TypedDict):
    """A validated schedule, ready to hand to the scheduler."""

    schedule: WakeSchedule


class WakeBuildFailed(TypedDict):
    """Why the request was rejected, phrased for the model to act on.

    ``malformed`` separates the two reasons a request can be refused, because
    only one of them is the MODEL's fault (see
    ``harness.types.InvalidToolArgumentsError``):

    - ``True`` — an argument could never have been valid: ``in='soonish'`` is
      not a duration in any world. ``in``/``at``/``every``/``until`` are typed
      as plain strings, so no JSON-Schema check can reject these before the
      parser sees them.
    - ``False`` — the request parsed but the world refuses it: the schedule
      table is full, or the requested time has already passed. Well-formed,
      merely unsatisfiable, and not a model fault.

    Carried as data rather than raised so ``build_wake_schedule`` keeps its
    documented "returns the error text, never raises" contract, which the
    union's exactly-one-key typing depends on.
    """

    error: str
    malformed: bool


#: :func:`build_wake_schedule` returns a mapping rather than raising because
#: the failure text is written for the model to read. Modelling it as a union
#: of two single-key mappings is what makes "exactly one key is present" a
#: fact the type checker enforces at both ends: branch with ``"error" in
#: outcome`` and each side sees only its own key.
WakeBuildResult = WakeBuilt | WakeBuildFailed


class WakeAdvanced(TypedDict):
    """The same schedule moved on to its next occurrence."""

    next: WakeSchedule


class WakeRetired(TypedDict):
    """The schedule fired for the last time; it must not be re-armed."""

    retired: WakeRetireReason


WakeAdvanceResult = WakeAdvanced | WakeRetired


# ---------------------------------------------------------------------------
# Parsing (pure)
# ---------------------------------------------------------------------------


def parse_wake_duration(text: str) -> int | None:
    """Parse ``45s``/``30m``/``2h``/``7d``/``1w`` into milliseconds, including
    compound forms like ``8h30m`` or ``1h 30m 15s`` (terms are summed).

    A bare number is REJECTED on purpose (returns ``None``): ``60`` reads as
    both seconds and milliseconds, and guessing wrong is a runaway loop. So is
    a compound that sums to zero (``0s``) — a zero-interval recurring wake is
    the same failure one frame later.
    """
    if not isinstance(text, str):
        return None
    match = _DURATION_RE.match(text)
    if not match:
        return None
    total_ms = 0
    for value, unit in _DURATION_TERM_RE.findall(text):
        total_ms += int(value) * _DURATION_UNITS_MS[unit.lower()]
    if total_ms <= 0:
        return None
    return total_ms


WakeTimeKind = Literal["relative", "local", "absolute"]


@dataclass(frozen=True, slots=True)
class WakeTime:
    """A parsed schedule timestamp plus HOW it was read.

    ``epoch_ms`` is what the scheduler needs; the kind exists because one input
    form is ambiguous to a reader and the others are not: ``HH:MM`` (and a
    naively-written ISO timestamp) is a wall-clock reading that only the local
    zone can turn into an instant, so the resolved instant must be quoted back
    to whoever wrote it. A caller that only needs the instant keeps calling
    :func:`parse_wake_at`.
    """

    epoch_ms: int
    kind: WakeTimeKind


def resolve_wake_at(text: str, now_ms: int) -> WakeTime | None:
    """Parse a wall-clock-or-absolute time into ``epoch_ms`` plus how it was read.

    Tries, in order: ``+duration``, ``HH:MM``/``local:HH:MM`` (next LOCAL
    occurrence), then ISO-8601. Returns ``None`` on no match.

    The kind is the point of the function: ``HH:MM`` and an ISO timestamp with
    no offset are the SAME statement — read this clock in the local zone — and
    that is how a glance at the string can differ from the instant it means.
    An offset-bearing ISO value names its zone outright, so nothing needs to be
    quoted back.
    """
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped:
        return None

    if stripped.startswith("+"):
        duration = parse_wake_duration(stripped[1:])
        if duration is None:
            return None
        return WakeTime(epoch_ms=now_ms + duration, kind="relative")

    clock = _CLOCK_RE.match(stripped)
    if clock:
        hour = int(clock.group(1))
        minute = int(clock.group(2))
        if hour > 23 or minute > 59:
            return None
        now_dt = datetime.fromtimestamp(now_ms / 1000.0)
        today_target = now_dt.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if today_target > now_dt:
            target = today_target
        else:
            # Advance the calendar day (not +24h) so the wall-clock time holds
            # across a DST boundary.
            tomorrow = now_dt.date() + timedelta(days=1)
            target = datetime.combine(tomorrow, time(hour=hour, minute=minute))
        return WakeTime(epoch_ms=int(target.timestamp() * 1000), kind="local")
    if _LOCAL_PREFIX_RE.match(stripped):
        # Said ``local:`` and was not a clock: REFUSED, not passed on. The ISO
        # branch could not read the prefix either, so the observable result is
        # the same today — the explicit refusal is what keeps it true if that
        # branch ever loosens, and it is the caller's only signal that the
        # form, not the value, is wrong.
        return None

    # ISO-8601 (Python 3.11+ fromisoformat accepts offsets and a trailing Z).
    try:
        parsed = datetime.fromisoformat(stripped.replace("Z", "+00:00"))
    except ValueError:
        return None
    # An offset says which instant the writer meant. Without one, ``timestamp()``
    # reads the wall clock in THIS machine's zone — the very ambiguity ``HH:MM``
    # has — so the kind is not simply "iso".
    kind: WakeTimeKind = "absolute" if parsed.utcoffset() is not None else "local"
    return WakeTime(epoch_ms=int(parsed.timestamp() * 1000), kind=kind)


def parse_wake_at(text: str, now_ms: int) -> int | None:
    """Parse a wake time into epoch ms. Returns ``None`` on no match.

    ``HH:MM`` — and ``local:HH:MM``, its explicit spelling — is this machine's
    LOCAL wall clock resolved to its next occurrence. Resolution uses date
    arithmetic (``date + 1 day``) rather than ``+24h`` so a DST transition
    keeps the requested wall-clock time. An ISO-8601 timestamp carrying an
    offset is absolute. :func:`resolve_wake_at` is how a caller learns which of
    those readings applied; this wrapper is for callers that only need the
    instant.
    """
    moment = resolve_wake_at(text, now_ms)
    return None if moment is None else moment.epoch_ms


def format_duration(ms: int) -> str:
    """Render a duration compactly (``1h``, ``45s``, ``1h30m`` …).

    Since parse accepts compound durations, format must round-trip them: a
    wake created with ``every 1h30m`` would otherwise render as ``90m``, which
    is legal to parse again but reads nothing like what was asked for.
    Largest-unit-first decomposition, up to two terms — past that the string
    is longer than the value it carries.
    """
    units = ("w", "d", "h", "m", "s")
    # Exact single unit first, but only at the LARGEST unit the value reaches:
    # 8h30m is also exactly "510m", and rendering it that way round-trips
    # through parse while reading nothing like what was asked for.
    for i, unit in enumerate(units):
        step = _DURATION_UNITS_MS[unit]
        if ms < step:
            continue
        if ms % step == 0:
            return f"{ms // step}{unit}"
        # Two-term compound: split at this unit, then render the remainder
        # against a smaller unit. The second term must read as a NATURAL count
        # of its unit: for m/d/h/w that means below the next unit up (``30m``
        # not ``61m``, ``1h30m`` not ``1h61m``); for ``s`` (no smaller wake
        # unit) it means below one MINUTE, because ``1h61s`` reads as a carry
        # error (review round 4, m2). Anything else falls to the ``ms``
        # fallback. ``1h15s`` (15 < 60) and ``1h30m`` (30 < 60) still render.
        head, rem = divmod(ms, step)
        for smaller in units[i + 1 :]:
            sub_step = _DURATION_UNITS_MS[smaller]
            if rem % sub_step != 0:
                continue
            quotient = rem // sub_step
            cap = _DURATION_UNITS_MS["m"] // sub_step if smaller == "s" else step // sub_step
            if quotient < cap:
                return f"{head}{unit}{quotient}{smaller}"
        break
    # Unrepresentable as a clean one/two-term duration (e.g. a sub-second or
    # odd-millisecond value). ``ms`` is NOT a parseable unit, so this does not
    # round-trip — acceptable because every caller passes a schedule interval
    # (>= MIN_WAKE_INTERVAL_MS = 60 s), which always decomposes above. The
    # fallback exists so a stray value renders SOMETHING rather than raising.
    return f"{ms}ms"


# ---------------------------------------------------------------------------
# Build + advance (pure)
# ---------------------------------------------------------------------------


def _user_facing(rows: Sequence[Any]) -> list[Any]:
    """``rows`` minus the HIDDEN internal timers, for the user-facing cap.

    The cap exists so a person cannot fill their own schedule with rows they did
    not create; the patience and ask-deadline rows are mechanisms the user never
    asked for, so counting them would silently shrink that budget to as little as
    eight once eight asks are open — flag-on only, and the error still said
    "at most 16" while the list showed fewer (review round 1, MINOR 7).

    The subtraction comes from ``wakes.store``, the module that OWNS the
    predicate, and is imported INSIDE the function: ``harness.wake`` is on the
    CLI's import path and this is its only need for the wake store, so the import
    rides the one branch that can run only when someone is creating a wake.
    """
    from local_operator.wakes.store import scheduled_rows

    return list(scheduled_rows(rows))


def build_wake_schedule(
    request: dict[str, Any],
    existing: list[WakeSchedule],
    now_ms: int,
    *,
    pinned_due_ms: int | None = None,
) -> WakeBuildResult:
    """Validate a wake-create request. Returns ``{"schedule": WakeSchedule}``
    or ``{"error": str, "malformed": bool}`` — it returns the error text
    rather than raising, so the tool's failure path is a sentence the model
    can act on. ``malformed`` tells the caller whether the refusal was the
    model's fault (see :class:`WakeBuildFailed`); the caller uses it to pick
    the fault class, so a new error branch must set it deliberately.

    Recognized request keys: ``message`` (required), ``in`` or ``at`` (one
    required), plus optional ``every``, ``until``, ``limit``, ``notify``. Ids
    ``w1``..``w16`` are assigned automatically to the first free slot.

    ``pinned_due_ms`` is the EDIT case, and it is the only caller that is not
    a create: it supplies the row's existing instant so a request that changes
    only the message or the cadence keeps the time the row is already anchored
    to, and it SKIPS the past-time guard below — an overdue row is exactly the
    row a user most often wants to reword, and refusing it with "wake time is
    in the past" would make that text uncorrectable. Nothing that resolves its
    own instant may pass it.
    """
    message = request.get("message")
    if not isinstance(message, str) or not message.strip():
        return {"error": "wake requires a non-empty 'message'.", "malformed": True}
    message = message.strip()
    if len(message) > MAX_WAKE_MESSAGE_CHARS:
        return {
            "error": f"wake message must be at most {MAX_WAKE_MESSAGE_CHARS} characters.",
            "malformed": True,
        }
    if len(_user_facing(existing)) >= MAX_WAKE_SCHEDULES:
        return {
            "error": f"at most {MAX_WAKE_SCHEDULES} wake schedules are allowed.",
            "malformed": False,
        }

    in_val = request.get("in")
    at_val = request.get("at")
    if pinned_due_ms is not None:
        next_due_at = int(pinned_due_ms)
    elif in_val is not None:
        duration = parse_wake_duration(str(in_val))
        if duration is None:
            return {
                "error": f"invalid duration '{in_val}'; use e.g. 45s, 30m, 2h, 7d, 1w.",
                "malformed": True,
            }
        next_due_at = now_ms + duration
    elif at_val is not None:
        parsed = parse_wake_at(str(at_val), now_ms)
        if parsed is None:
            # No fallback anywhere — an unreadable `at` is refused, and the shared
            # ``WAKE_TIME_FORMS`` fragment is what makes the refusal name every
            # accepted form and the local rule the clock form depends on.
            return {
                "error": f"invalid time '{at_val}'; {WAKE_TIME_FORMS}.",
                "malformed": True,
            }
        next_due_at = parsed
    else:
        return {
            "error": "wake requires 'in' (e.g. '30m') or 'at' (e.g. '09:00').",
            "malformed": True,
        }

    # Past-at grace: up to PAST_AT_GRACE_MS in the past is accepted and fires
    # immediately; anything older is a user mistake worth surfacing. A pinned
    # instant is exempt (see the parameter's docstring).
    if pinned_due_ms is None:
        if next_due_at < now_ms - PAST_AT_GRACE_MS:
            return {"error": "wake time is in the past.", "malformed": False}
        if next_due_at < now_ms:
            next_due_at = now_ms

    every_ms: int | None = None
    every_val = request.get("every")
    if every_val is not None:
        every_ms = parse_wake_duration(str(every_val))
        if every_ms is None:
            return {"error": f"invalid 'every' duration '{every_val}'.", "malformed": True}
        if every_ms < MIN_WAKE_INTERVAL_MS:
            return {
                "error": f"wake interval must be at least {MIN_WAKE_INTERVAL_MS // 1000}s.",
                "malformed": True,
            }

    until_at: int | None = None
    until_val = request.get("until")
    if until_val is not None:
        until_at = parse_wake_at(str(until_val), now_ms)
        if until_at is None:
            # Same fragment as the ``at`` refusal above: ``until`` is read by the
            # same parser, so a bound that cannot be read is the same mistake and
            # must not describe the accepted forms differently.
            return {
                "error": f"invalid 'until' time '{until_val}'; {WAKE_TIME_FORMS}.",
                "malformed": True,
            }

    limit: int | None = None
    limit_val = request.get("limit")
    if limit_val is not None:
        try:
            limit = int(limit_val)
        except (TypeError, ValueError):
            return {"error": f"invalid 'limit' '{limit_val}'.", "malformed": True}
        if limit < 1:
            return {"error": "'limit' must be a positive integer.", "malformed": True}

    # §14.4: the delivery's control parameter, copied onto the schedule so the
    # session can read it off the delivery's ``details``. A wake is quiet unless
    # its arm asked to be told; an errored turn notifies regardless of this.
    notify = bool(request.get("notify"))

    # A one-shot already fires exactly once, so `until`/`limit` promise a
    # behaviour the schedule does not have. REFUSED HERE rather than in each
    # caller: the CLI had this rule to itself (``cli.py``), which meant the
    # agent's own tool silently accepted a bound that did nothing — and the
    # desktop arm/cancel/edit routes are the third caller that would have had
    # to remember it. One sentence, one place.
    if every_ms is None and (until_at is not None or limit is not None):
        return {
            "error": "'until' and 'limit' bound a repeat — add an 'every' interval.",
            "malformed": True,
        }

    used = {schedule.id for schedule in existing}
    wake_id: str | None = None
    for i in range(1, MAX_WAKE_SCHEDULES + 1):
        candidate = f"w{i}"
        if candidate not in used:
            wake_id = candidate
            break
    if wake_id is None:
        return {"error": "no free wake id.", "malformed": False}

    schedule = WakeSchedule(
        id=wake_id,
        message=message,
        next_due_at=next_due_at,
        every_ms=every_ms,
        until_at=until_at,
        limit=limit,
        notify=notify,
        fired_count=0,
        created_at=now_ms,
    )
    return {"schedule": schedule}


#: The request keys an edit may move. A key PRESENT with value ``None`` is a
#: deliberate clear (``limit: null`` drops the bound); an absent key keeps the
#: row's current value. That distinction is why the callers pass
#: ``model_dump(exclude_unset=True)`` rather than a plain dump.
_EDIT_KEYS = ("message", "in", "at", "every", "until", "limit", "notify")


def build_wake_edit(
    request: dict[str, Any],
    existing: list[WakeSchedule],
    wake_id: str,
    now_ms: int,
    *,
    editor_origin: WakeOrigin | None = None,
) -> WakeBuildResult:
    """Validate an EDIT of one existing row, addressed by ``wake_id``.

    A merge, then the SAME validator a create goes through — so the cap, the
    message bound, the interval floor and the bound-on-a-one-shot rule are
    enforced once, in :func:`build_wake_schedule`, for every writer (the
    agent's tool, the CLI, and the desktop arm/edit routes).

    Two things an edit does that a create cannot, and both are why this is a
    function rather than a flag on the caller's side:

    - **The id survives.** The validator allocates the first FREE slot, which
      is not necessarily the row's own id (a cancel+arm leaves holes; ``w5``
      alone in a list would be reissued ``w2``). The built row is re-pinned to
      the id the caller addressed, so an edit never renames the thing the user
      is looking at.
    - **The time is only moved when the request asks.** A request that changes
      the message and nothing else keeps the row's existing instant, past or
      future, through ``pinned_due_ms``; ``fired_count`` and ``created_at``
      ride along for the same reason (an edit is the same row, not a new one).
    - **A replaced message gets a new author.** ``editor_origin`` is the
      surface that is DOING the editing, and it is stamped only when the merged
      text differs from the row's: those are the editor's words. An operator
      re-wording a model-armed reminder used to keep ``origin="tool"``, so the
      delivery read as model-authored and the divergence guard told the
      operator their own sentence was absent from the session — the false
      notice this module exists to prevent (review round 6, R6-MAJOR-1). A
      bounds-only edit changes no words and keeps the row's author, and a writer
      that is not a person (the cadence engines) passes nothing and so keeps
      the row's own origin.
    """
    target = next((schedule for schedule in existing if schedule.id == wake_id), None)
    if target is None:
        ids = ", ".join(schedule.id for schedule in existing) or "none"
        return {
            "error": f"no wake schedule with id '{wake_id}' (known: {ids}).",
            "malformed": False,
        }

    merged: dict[str, Any] = {"message": target.message}
    if target.every_ms is not None:
        # Rendered and re-parsed rather than carried as an int: the validator
        # parses `every` from text, and routing the value through the same
        # formatter a user would see keeps ONE parser for intervals.
        merged["every"] = format_duration(target.every_ms)
    if target.until_at is not None:
        # An OFFSET-BEARING ISO string, not the naive local one: an ambiguous
        # wall-clock reading across a DST fold would move an untouched `until`
        # by an hour through a pure round trip.
        merged["until"] = datetime.fromtimestamp(target.until_at / 1000.0).astimezone().isoformat()
    if target.limit is not None:
        merged["limit"] = target.limit
    if target.notify:
        # Like the bounds above: an edit keeps the row's value unless the
        # request moves it (``notify: false`` is a PRESENT key and lands).
        merged["notify"] = True
    for key in _EDIT_KEYS:
        if key in request:
            merged[key] = request[key]

    moves_time = "in" in request or "at" in request
    if not moves_time:
        merged.pop("in", None)
        merged.pop("at", None)
    # THE WORDS, not the request: a caller may send ``message`` back unchanged
    # (the TUI posts its whole form, the desktop its whole body), and a request
    # that merely CARRIES the old text has not re-authored it.
    #
    # STRIPPED ON BOTH SIDES (round 7, QA minor): the request arrives raw, but
    # every stored row's message was stripped by ``build_wake_schedule`` on the
    # way in. Comparing them raw made a padding-only edit look like a reword, so
    # the row was re-stamped operator-authored while its bytes still matched the
    # model's — erasing the notice that should have fired. A non-str ``message``
    # is not a reword; the validator below rejects it.
    reported = merged["message"]
    reworded = isinstance(reported, str) and reported.strip() != target.message.strip()
    outcome = build_wake_schedule(
        merged,
        [schedule for schedule in existing if schedule.id != wake_id],
        now_ms,
        pinned_due_ms=None if moves_time else target.next_due_at,
    )
    if "error" in outcome:
        return outcome
    return {
        "schedule": outcome["schedule"].model_copy(
            update={
                "id": target.id,
                "fired_count": target.fired_count,
                "created_at": target.created_at,
                # THE ORIGIN RIDES ALONG TOO, for the same reason the three above
                # do and one more: `build_wake_schedule` builds a FRESH row, so
                # without this an edit ERASES which request armed the row. An edit
                # is not an arm, so it must not overwrite the origin — and clearing
                # it is worse than overwriting it, because the writer's identity
                # machinery keys on that field: `_roll_back` would stop recognising
                # the row as this request's, keep it, and tell the journal a retry
                # was safe, leaving one intent standing twice (review round 5,
                # R10 — the one strip site in the tree; advance/load/update/re-arm
                # all preserve it).
                "request_id": target.request_id,
                # THE AUTHOR SURVIVES AN EDIT unless the edit replaced the
                # words. ``build_wake_schedule`` builds a FRESH row, so without
                # carrying something here every edit turned an operator's own
                # scheduled instruction into model-authored text — and the
                # divergence guard then told the operator their own words were
                # absent from the session. Carrying the ORIGIN is what fixes
                # that for a bounds-only edit; it is wrong for a reword, because
                # ``origin`` is "who WROTE ``message``" (``wake_types.py``) and
                # the reworded text is the editor's. So: the editor's origin when
                # the text moved and the editor named itself, the row's own
                # origin otherwise. Unchanged, the desk and the TUI are the same
                # person who armed the row.
                "origin": (
                    editor_origin if (reworded and editor_origin is not None) else target.origin
                ),
            }
        )
    }


def advance_wake_schedule(schedule: WakeSchedule, now_ms: int) -> WakeAdvanceResult:
    """Advance a schedule after one fire. Returns ``{"next": WakeSchedule}`` or
    ``{"retired": reason}``.

    Missed occurrences are SKIPPED, not replayed: the next due time jumps to
    the first occurrence strictly after ``now_ms``, so a machine asleep six
    hours owes one hourly fire, not six.
    """
    fired = schedule.fired_count + 1

    if schedule.every_ms is None:
        return {"retired": "one-shot"}
    if schedule.limit is not None and fired >= schedule.limit:
        return {"retired": "limit"}

    every = schedule.every_ms
    base = schedule.next_due_at
    if base > now_ms:
        next_due = base
    else:
        # Skip every missed occurrence and land on the first one after now.
        missed = (now_ms - base) // every + 1
        next_due = base + missed * every

    if schedule.until_at is not None and next_due > schedule.until_at:
        return {"retired": "until"}

    next_schedule = schedule.model_copy(update={"fired_count": fired, "next_due_at": next_due})
    return {"next": next_schedule}


def due_while_down(schedule: WakeSchedule, now_ms: int) -> int:
    """How many of ``schedule``'s occurrences came due at or before ``now_ms``
    — the honest "this is how far behind we are" count, with NO clamp to the
    delivery budget.

    This is the count the agent should SEE (review round 2, M2): the SKIPPED
    occurrences, not the one the resume is about to deliver. For an
    ``every 1h, limit 1`` wake resumed five hours late, four occurrences came
    due strictly before the resume even though the schedule would only ever
    have delivered one of them — and "1 occurrence was missed" misinforms the
    model about how stale the wake's subject is. "Strictly before", not "at
    or before": an occurrence due exactly at ``now_ms`` is the one the resume
    delivers NOW, not a skip, so it is excluded. Occurrences past ``until_at``
    do not count (the schedule was already retired by then); a one-shot
    contributes at most its single occurrence.
    """
    if schedule.every_ms is None:
        # ``<`` matches the recurring arm's "strictly before now".
        return 1 if schedule.next_due_at < now_ms else 0
    if schedule.next_due_at >= now_ms:
        return 0
    due = (now_ms - schedule.next_due_at) // schedule.every_ms
    if schedule.until_at is not None and schedule.next_due_at <= schedule.until_at:
        due = min(due, (schedule.until_at - schedule.next_due_at) // schedule.every_ms + 1)
    return max(due, 0)


def missed_occurrences(schedule: WakeSchedule, now_ms: int) -> int:
    """How many of ``schedule``'s occurrences were strictly due before
    ``now_ms`` and will never be delivered, CLAMPED to the delivery budget
    (``limit - fired_count``).

    This is the DELIVERED-miss count: recurrence advance skips missed
    occurrences rather than replaying them, and a ``limit``-bounded schedule
    never had more deliveries to skip than its remaining budget, so the count
    the budget-consumed accounting reports is the clamped one. For the count
    the agent should see (how many times the wake actually came due while
    down) use :func:`due_while_down` — the two differ exactly when a ``limit``
    truncates a longer stretch of downtime. Occurrences past ``until_at`` do
    not count — the schedule was already retired then.
    """
    due = due_while_down(schedule, now_ms)
    if schedule.every_ms is not None and schedule.limit is not None:
        due = min(due, max(schedule.limit - schedule.fired_count, 0))
    return due


# ---------------------------------------------------------------------------
# Delivery formatting (pure; used by the session to build the self-prompt)
# ---------------------------------------------------------------------------


def format_wake_delivery_text(due: DueWake) -> str:
    """One envelope line then the verbatim message. The envelope always carries
    the handle, because an agent that has to guess its own wake id cannot honour
    "stop when the goal is met". A final delivery drops the cancel hint."""
    schedule = due.schedule
    bits: list[str] = []
    if due.planned_total is not None:
        bits.append(f"{due.occurrence}/{due.planned_total}")
    else:
        bits.append(str(due.occurrence))
    every_ms = getattr(schedule, "every_ms", None)
    if every_ms is not None:
        bits.append(f"every {format_duration(every_ms)}")
    meta = ", ".join(bits)

    if due.final:
        envelope = f"(alarm) Scheduled wake {schedule.id} ({meta})."
    else:
        envelope = (
            f"(alarm) Scheduled wake {schedule.id} ({meta}) — "
            f'cancel with wake({{op:"cancel",id:"{schedule.id}"}}) once its goal is met.'
        )
    # Hidden internal wakes (e.g. ``aida-greeting``, ``patience``, ``ask_timeout``,
    # ``cache_keepalive``) are not user-facing alarm deliveries and should not
    # carry an inbox ``notify`` / ``no_reply`` posture clause.
    if getattr(schedule, "hidden", False):
        return f"{envelope} {WAKE_SCRATCH_CLAUSE}\n\n{schedule.message}"
    # Runtime posture cue (0 base prompt token cost) placed AFTER
    # ``WAKE_SCRATCH_CLAUSE`` on the envelope line so ``wake_receipt_headline``'s
    # split on ``WAKE_SCRATCH_CLAUSE`` strips both model-facing clauses together,
    # leaving the user's message verbatim below the blank line.
    if (
        every_ms is None
        and getattr(schedule, "notify", False)
        and not str(schedule.id).startswith(_CADENCE_WAKE_PREFIXES)
    ):
        posture = (
            f'Requested alert/reminder: call notify(key="wake:{schedule.id}") '
            "if the operator should see this on return, or no_reply() if nothing needs attention."
        )
    else:
        posture = (
            "If nothing requires operator action, call no_reply() and do not notify; "
            f'otherwise call notify(key="wake:{schedule.id}").'
        )
    # Inside the ENVELOPE rather than the message: the message is the user's own
    # words and is rendered verbatim, while the envelope is the model-facing part
    # the human surfaces already strip.
    return f"{envelope} {WAKE_SCRATCH_CLAUSE} {posture}\n\n{schedule.message}"


def wake_skip_paragraph(count: int) -> str:
    """The ONE model-facing paragraph a nonzero skip count is rendered as.

    NEUTRAL on purpose: it states that occurrences were missed and collapsed into
    this delivery, and says nothing about WHY.  A clock jump, a sleeping laptop or
    an event-loop stall in a session that never closed is a live skip, and telling
    the model "the session was closed ... after the resume" about it is false
    (review round 1, D2); the full closed/resume sentence stays with the genuine
    load-time recovery in ``Session._missed_delivery_note``.  Zero has no
    paragraph — callers must not call this for it.
    """
    if count == 1:
        return "(1 occurrence was missed.)"  # i18n: ignore model-facing wake prompt
    return (  # i18n: ignore model-facing wake prompt
        f"({count} occurrences were missed and have been deduplicated into this single delivery.)"
    )


def render_wake_skip_text(text: str, *, previous_count: int, total_count: int) -> str:
    """Re-render a wake delivery ``text`` so it reports ``total_count`` skips.

    Shape invariant — the ENVELOPE IS ALWAYS THE FIRST ``\\n\\n`` SEGMENT::

        <unchanged envelope>\\n\\n<optional skip paragraph>\\n\\n<verbatim message>

    That ordering is not cosmetic.  ``wake_receipt_headline`` (rows.py), the TUI
    ``WakeBlock._summary`` and the phone fold all take the identity from the first
    segment and show the rest as the body.  A note placed FIRST became the
    headline, pushed ``w1`` off the collapsed row and leaked the cancel/posture
    envelope into the expansion (review round 1, D1).

    ``previous_count`` is how many skips ``text`` ALREADY reports as a generated
    paragraph (0 when it has none): the previous paragraph is removed by that
    STRUCTURAL count — its exact generated string, and only at the head of the
    body — never by searching the user's own message for similar words.
    ``previous_count == total_count`` (notably 0 -> 0) returns ``text``
    unchanged, so a delivery with nothing to report is byte-identical to one
    that never went through this function.
    """
    if previous_count == total_count:
        return text
    envelope, sep, body = text.partition("\n\n")
    if previous_count > 0:
        previous = wake_skip_paragraph(previous_count)
        if body == previous:
            body = ""
        elif body.startswith(previous + "\n\n"):
            body = body[len(previous) + 2 :]
    paragraph = wake_skip_paragraph(total_count) if total_count > 0 else ""
    if not sep:
        # An envelope with no body (an empty message): nothing to separate from.
        return f"{envelope}\n\n{paragraph}" if paragraph else envelope
    if paragraph and body:
        return f"{envelope}\n\n{paragraph}\n\n{body}"
    if paragraph:
        return f"{envelope}\n\n{paragraph}"
    return f"{envelope}\n\n{body}"


# ---------------------------------------------------------------------------
# Live scheduler
# ---------------------------------------------------------------------------


def _occurrence_signature(
    row: WakeSchedule,
) -> tuple[int, int | None, int | None, int | None, int, int]:
    """The fields that make a row THE occurrence :meth:`WakeScheduler.load` adopted.

    Timing (``next_due_at``), recurrence (``every_ms``), bounds (``until_at``,
    ``limit``), progress (``fired_count``) and identity (``created_at``) — but NOT
    ``message``/``notify``/``hidden``: rewording a wake does not make it a
    different occurrence, whereas retiming or re-bounding it does.
    """
    return (
        row.next_due_at,
        row.every_ms,
        row.until_at,
        row.limit,
        row.fired_count,
        row.created_at,
    )


@dataclass(frozen=True)
class _LoadedOccurrence:
    """What :meth:`WakeScheduler.load` remembers about ONE adopted occurrence.

    ``anchor_ms``: the row's ORIGINAL due time (an overdue row's persisted due, or
    an early-pulled row's own future due) — recurrence advances from it.
    ``reported_due``: the ``due`` count the load-time catch-up already told the
    agent for this id, subtracted at pump so only NEW skips are reported.
    ``signature``: :func:`_occurrence_signature` of the row AS ADOPTED (after the
    grace re-arm, which is the row every caller then sees). An update that
    changes it has replaced the occurrence, so the record no longer applies and
    must not be used to advance or count the replacement.
    """

    anchor_ms: int
    reported_due: int
    signature: tuple[int, int | None, int | None, int | None, int, int]


class WakeScheduler:
    """Owns the wake schedules plus a single armed asyncio timer.

    Three load-bearing properties are preserved:

    1. ``MAX_ARM_MS`` — a wake a week out arms a one-minute re-check tick
       rather than a 604,800,000 ms timeout, so sleep/clock-skew/timezone
       changes are absorbed by re-reading the wall clock.
    2. asyncio has no ``timer.unref()``; :meth:`dispose` cancels the armed
       handle so a pending wake NEVER keeps the event loop alive.
    3. ``LOAD_GRACE_MS`` — an overdue wake adopted at :meth:`load` fires
       shortly AFTER load, not inside it, so the UI has attached and the wake
       appears live in the conversation.

    A delivery that throws still advances the schedule (otherwise one broken
    wake becomes a hot loop).
    """

    def __init__(
        self,
        *,
        now: Callable[[], int],
        deliver: Callable[[DueWake], Awaitable[None] | None],
        persist: Callable[[list[WakeSchedule]], Awaitable[None] | None],
        on_retire: Callable[[WakeSchedule, WakeRetireReason], Awaitable[None] | None] | None = None,
        on_change: Callable[[], None] | None = None,
        on_removed: Callable[[list[WakeSchedule]], Awaitable[None] | None] | None = None,
        suspended: Callable[[], bool] | None = None,
    ) -> None:
        self._now = now
        #: Asked before due wakes fire. While it answers True nothing fires and
        #: nothing advances: the rows stay due, so what a session may not run now
        #: is neither lost nor run twice, and a repeating wake's missed
        #: occurrences fold into one fire. Asked again every ``SUSPENDED_RECHECK_MS``.
        self._suspended = suspended
        self._deliver = deliver
        self._persist = persist
        self._on_retire = on_retire
        self._on_change = on_change
        #: Told which schedules an ``update`` REMOVED. It exists for the state a
        #: schedule leaves behind that is not its own: a draining runtime spools
        #: one inbox row per fired occurrence, and cancelling the schedule stops
        #: the store entry and the supervisor's errand but not those already
        #: spooled. The session uses this to purge them (and any queued courtesy
        #: delivery) at the moment the user cancels. Reported, not owned: the
        #: hook is best-effort like ``on_retire``/``on_change``, because a purge
        #: that fails must not leave the scheduler holding stale schedules.
        self._on_removed = on_removed
        self._schedules: list[WakeSchedule] = []
        #: Handles whose one-shot successor re-arm is HELD for the next runtime
        #: instead of being armed here (``held_schedules``/``hold_pending``),
        #: keyed by handle id so a re-registration of the same fire replaces its
        #: own entry rather than growing a second row. This is the fix for the
        #: replacement loss: a held handle stays in ``schedules`` (so every
        #: creator's cap/allocation/cancel view still sees it occupied) while
        #: staying OUT of the runnable rows the timer arms over.
        self._held: dict[str, WakeSchedule] = {}
        #: Why each held handle is held. ``"drain"`` is the only current value
        #: (a fire whose occurrence a departing runtime owes its successor) and
        #: it is deliberately separate from the row itself: the REASON is current
        #: process state, not a durable property of the schedule, so it must
        #: never reach a persisted snapshot (see ``held_schedules``).
        self._held_reasons: dict[str, str] = {}
        self._timer: asyncio.TimerHandle | None = None
        # Tick tasks spawned by the armed timer; kept as a set so dispose()
        # cancels every in-flight pump. A single slot used to let a re-arm
        # orphan the previous tick, which then delivered a wake after
        # disposal.
        self._tick_tasks: set[asyncio.Task[None]] = set()
        # pump() and update() both mutate _schedules across await points;
        # without mutual exclusion an update landing inside a pump is
        # overwritten by the pump's pre-update snapshot (resurrecting
        # cancelled wakes, dropping new ones).
        self._write_lock = asyncio.Lock()
        # Set when ``_arm`` runs without a running loop; the session's async
        # init re-arms by calling ``pump()`` once.
        self.needs_rearm = False
        self._disposed = False
        # Schedules adopted overdue by load(), with their skipped-occurrence
        # counts. Held (not delivered) so the caller decides when to speak —
        # the session aggregates them into ONE catch-up delivery instead of
        # letting each overdue wake fire its own turn seconds apart.
        self._missed: list[MissedWakeOccurrence] = []
        #: id -> the ONE record :meth:`load` keeps for each row it adopted overdue
        #: or pulled forward: the ORIGINAL due time recurrence must advance from
        #: (the grace re-arm is only a delivery signal; advancing from it would
        #: re-phase every late load) AND the count the load-time catch-up already
        #: reported (so pump emits only the nonnegative delta).  One record per id
        #: rather than two parallel maps, because the two facts describe the SAME
        #: adopted occurrence and must be kept, replaced or dropped together — see
        #: :class:`_LoadedOccurrence` and :meth:`_update_locked`.
        self._loaded: dict[str, _LoadedOccurrence] = {}

    @property
    def schedules(self) -> tuple[WakeSchedule, ...]:
        """Every handle this runtime OWNS — runnable rows plus held ones.

        The complete owned view, and it is what every creator reads. A held
        handle (``held_schedules``) is a schedule this runtime still owns and
        must keep occupied: its successor one-shot has not been handed over yet,
        so a create that allocated its id would be silently discarded when that
        handover lands (the replacement loss). Consumers that ask "which ids are
        taken?" — the tool's create/cancel/edit, the video check-wake, the
        desktop owner helpers, the cap count — must therefore read THIS, not the
        runnable rows.

        Consumers that ask "what can this timer fire?" must read
        :attr:`armed_schedules` instead, or a held row that is already overdue
        pins the runtime for a fire that will not happen here.
        """
        if not self._held:
            return tuple(self._schedules)
        # The HELD row WINS for an id it shares with a runnable one, matching
        # ``Session._persist_wake_schedules``' retired supersession: after a fire
        # retires a schedule and reserves its one-shot, the one-shot — not the
        # pre-fire copy — is what that handle now means, so a persisted snapshot
        # keeps one row per id and it is the one-shot. (The pump already removes
        # the fired row, so the two rarely coexist; the rule is what a caller
        # that overlays a stale live copy needs, and it is stated once, here.)
        runnable = [row for row in self._schedules if row.id not in self._held]
        rows = [*runnable, *self._held.values()]
        rows.sort(key=lambda s: s.created_at)
        return tuple(rows)

    @property
    def armed_schedules(self) -> tuple[WakeSchedule, ...]:
        """The rows the timer may run: the owned view MINUS held handles.

        The other half of the owned/runnable split. ``_arm`` and every warmth /
        next-due probe read this, so a held overdue row never becomes a timer
        that loops on a fire this runtime will not deliver.
        """
        if not self._held:
            return tuple(self._schedules)
        # ``_schedules`` normally excludes held ids already; the filter also
        # covers the one window where it does not — ``hold_pending`` runs from
        # the deliver hook, BEFORE the pump removes the fired row it replaces,
        # and a transient same-id duplicate must not arm.
        return tuple(row for row in self._schedules if row.id not in self._held)

    @property
    def held_schedules(self) -> tuple[WakeSchedule, ...]:
        """The handles whose occurrence is owed to the NEXT runtime.

        A held row is a real one-shot successor an already-fired schedule left
        behind (``hold_pending``, called from the drain's delivery hook). It is
        owned by THIS runtime for bookkeeping — so its id stays occupied — but
        deliberately not armed here: the occurrence it stands for is delivered
        by whoever runs next, through the existing load/grace path.

        NEVER durable as a kind: what gets persisted is the plain schedule row,
        so a successor cannot tell a held row from an ordinary overdue one, which
        is exactly the point (see :meth:`load`).
        """
        return tuple(self._held.values())

    def pending_ids(self) -> frozenset[str]:
        """The owned handles currently held for the successor, by id.

        Ephemeral, scheduling-phase metadata for the list surface: it lets a
        renderer say "awaiting runtime handover" for a handle the timer will not
        fire, without inventing a durable ``pending`` field on ``WakeSchedule``.
        """
        return frozenset(self._held)

    def hold_pending(self, schedule: WakeSchedule, *, reason: str = "drain") -> bool:
        """Reserve one handle for the successor's single one-shot, synchronously.

        THE CENTRAL RESERVATION. A fire that RETIRES its schedule (``due.final``)
        leaves nothing the timer can engage, so the drain queues a one-shot due
        now for whoever runs next (``Session._queue_wake_rearm``). Before this,
        that queue lived outside the scheduler, so a create in the still-serving
        runtime allocated the same id and was silently superseded when the queue
        was written (the replacement loss). The rule is a PORCELAIN one: the same
        id may not be live twice, and a held id is still live for allocation.

        CALLED FROM THE DELIVERY HOOK, WHICH RUNS INSIDE ``pump``'s WRITE LOCK —
        so this must NOT take ``self._write_lock`` (taking it would deadlock
        against the lock the caller already holds). It only mutates the two maps
        and re-arms, both of which the single-threaded event loop makes safe here.

        ``schedules`` (the owned view) then reports this handle; ``_arm`` and
        every warmth probe skip it. ``reason`` is current process state, not a
        durable field, and is used only for diagnostics.

        Returns False when the scheduler is disposed (nothing to reserve).
        """
        if self._disposed:
            return False
        # The row is a real ``WakeSchedule``; validate so a malformed one can
        # never enter the owned view and blow up a later persist or pump.
        try:
            row = WakeSchedule.model_validate(schedule.model_dump()).model_copy(deep=True)
        except Exception:
            logger.warning("could not hold an invalid wake schedule %r", schedule.id)
            return False
        # The fired row is removed from ``_schedules`` by the pump AFTER this hook
        # returns, so a same-id entry here could momentarily duplicate it. The
        # owned view de-dupes (see ``schedules``); registering under the id keeps
        # exactly one held row per handle.
        self._held[row.id] = row
        self._held_reasons[row.id] = reason
        logger.info(
            "wake %s held for the successor (%s): its fire retired the schedule",
            row.id,
            reason,
        )
        self._arm()
        return True

    @property
    def disposed(self) -> bool:
        return self._disposed

    def load(
        self,
        schedules: list[WakeSchedule] | tuple[WakeSchedule, ...],
        *,
        pull_forward_ms: int = 0,
    ) -> None:
        """Adopt persisted schedules. NO persist (would duplicate per resume).
        Overdue schedules are pushed to ``now + LOAD_GRACE_MS`` so they fire
        shortly after load rather than inside it, and recorded via
        :meth:`take_missed` so the caller can aggregate them into a single
        catch-up delivery that names the skipped occurrences.

        ``pull_forward_ms`` (> 0 only in a runtime the wake supervisor started,
        see :func:`take_supervisor_started`): when at least one visible row is
        overdue, rows coming due within that window are folded into the same
        catch-up too (``early`` set), so the boot already paid for delivers them
        instead of a second cold boot minutes later. Each keeps its own id and
        original due time in the delivered text, fires exactly once, and — if
        recurring — advances from its OWN due time (``_loaded``), so its
        cadence does not drift. Operator-set (cli/desktop/tui), ``notify`` and
        internal/hidden rows are never pulled: a person's reminder, or one that
        pings the desktop, is promised at its time, and internal timers are
        mechanisms other code times against."""
        now = self._now()
        adopted: list[WakeSchedule] = []
        missed: list[MissedWakeOccurrence] = []
        overdue_ids: set[str] = set()
        #: id -> (original due, pre-re-arm row) of every overdue row: the
        #: pull-forward trigger set and the rows eligible for its catch-up fold.
        overdue: dict[str, tuple[int, WakeSchedule]] = {}
        #: id -> (original due, count the load-time catch-up reports) for EVERY
        #: row adopted overdue or pulled early; turned into :class:`_LoadedOccurrence`
        #: records once the adopted rows (and so their signatures) are final.
        pending: dict[str, tuple[int, int]] = {}
        early_pulled: set[str] = set()
        for schedule in schedules:
            # Persisted rows are untrusted input: a hand-edited or truncated
            # transcript can carry values the field constraints reject, and
            # load() must drop them rather than let a later pump() die.
            try:
                validated = WakeSchedule.model_validate(schedule.model_dump())
            except Exception:
                logger.warning("dropping invalid wake schedule %r", schedule.id)
                continue
            copy = validated.model_copy(deep=True)
            if copy.next_due_at <= now:
                original_due = copy.next_due_at
                reported = due_while_down(copy, now)
                # Every overdue row keeps its original cadence, not only rows in
                # a supervisor pull.  The baseline is unclamped like the `due`
                # count the session aggregates, including for hidden rows (whose
                # live delta is suppressed later).
                pending[copy.id] = (original_due, reported)
                skipped = missed_occurrences(copy, now)
                if skipped:
                    missed.append(
                        {
                            "schedule": copy.model_copy(deep=True),
                            "occurrences": skipped,
                            "due": reported,
                        }
                    )
                overdue[copy.id] = (original_due, copy.model_copy(deep=True))
                copy = copy.model_copy(update={"next_due_at": now + LOAD_GRACE_MS})
                overdue_ids.add(copy.id)
            adopted.append(copy)
        # Triggered by a VISIBLE OVERDUE row (the one the boot was paid for):
        # a hidden timer alone opens no visible catch-up to fold into.
        #
        # OVERDUE, NOT "IN ``missed``" (round 1, Q1). A RECURRING row overdue by
        # less than one period skips no occurrence (``due_while_down`` == 0), so
        # it never enters ``missed`` — and that is exactly the common agent wake
        # the supervisor cold-boots for (seconds overdue, every 30 min). Keying
        # the trigger on ``missed`` made every recurring-triggered boot pull
        # nothing, so its siblings paid their own boots minutes later.
        if pull_forward_ms > 0 and any(_visible(row) for _due, row in overdue.values()):
            horizon = now + pull_forward_ms
            # Rows load() just re-armed to now + grace are OVERDUE ones, already
            # folded above (or deliberately left out of the fold): never pull them.
            rearmed = overdue_ids
            for index, row in enumerate(adopted):
                if row.id in rearmed:
                    continue
                if now < row.next_due_at <= horizon and _pullable(row):
                    missed.append(
                        {
                            "schedule": row.model_copy(deep=True),
                            "occurrences": 1,
                            "due": 1,
                            "early": True,
                        }
                    )
                    early_pulled.add(row.id)
                    # ``reported_due`` 1 mirrors the ``due`` the entry above carries,
                    # so the baseline is always exactly what the catch-up told the
                    # agent for this id.
                    pending[row.id] = (row.next_due_at, 1)
                    adopted[index] = row.model_copy(update={"next_due_at": now + LOAD_GRACE_MS})
            pulled_any = bool(early_pulled)
            folded = {entry["schedule"].id for entry in missed}
            for wake_id, (_due, row) in overdue.items():
                if not _visible(row):
                    # Internal/hidden timers are mechanisms other code times
                    # against: never folded or pulled early.  Their universal
                    # original-due anchor still prevents cadence drift.
                    continue
                if pulled_any and wake_id not in folded:
                    # ONE TURN: an overdue visible row that skipped nothing (a
                    # recurring trigger, seconds late) joins the catch-up its
                    # pulled siblings are folded into, instead of firing its own
                    # turn beside it. ``due`` 0 is the honest count (nothing came
                    # due strictly before now but this occurrence), which the
                    # catch-up renders as a cold-boot delivery.
                    missed.append({"schedule": row, "occurrences": 0, "due": 0})
                # The original-due anchor was recorded for this row above,
                # independently of whether this supervisor boot folds it.
        adopted.sort(key=lambda s: s.created_at)
        self._schedules = adopted
        # The signature is taken from the row AS ADOPTED (grace re-arm applied),
        # because that is what an ``update`` caller reads back and writes again:
        # an edit that leaves it untouched still refers to this occurrence.
        adopted_by_id = {row.id: row for row in adopted}
        self._loaded = {
            wake_id: _LoadedOccurrence(
                anchor_ms=anchor,
                reported_due=reported_due,
                signature=_occurrence_signature(adopted_by_id[wake_id]),
            )
            for wake_id, (anchor, reported_due) in pending.items()
            if wake_id in adopted_by_id
        }
        # A RELOADED SNAPSHOT CARRIES NO HOLD, by construction: pending is a
        # current-owner EXECUTION phase (a fire this runtime owes the successor),
        # never a durable kind of row (see ``held_schedules``). A row this
        # runtime was holding for a successor that never came is written to disk
        # as an ordinary row by ``handover_pending``/``_persist_wake_schedules``,
        # so it arrives here as the active overdue wake it is — which is exactly
        # how the successor folds it as the one catch-up delivery. Clearing the
        # maps is therefore the correct load semantics, not a convenience.
        self._held = {}
        self._held_reasons = {}
        self._missed = missed
        self._arm()

    def take_missed(self) -> list[MissedWakeOccurrence]:
        """Return (and clear) the overdue schedules adopted by the last
        :meth:`load`. One-shot consumers: the session drains this once at
        resume to build the catch-up delivery."""
        missed, self._missed = self._missed, []
        return missed

    async def update(self, schedules: list[WakeSchedule] | tuple[WakeSchedule, ...]) -> None:
        """Caller-driven change: persist the full list then re-arm.

        Every removal path in the product goes through here — the ``wake`` tool's
        cancel, the desktop route, the ask-deadline retire, the patience sweep and
        the switch cleanup — so this is the ONE site that can tell what was removed
        whatever the caller was (see ``on_removed``). Removal is by ID: a caller
        that re-writes a row in place (``patience``'s ``armed_after`` flush) has
        removed nothing and the hook must not fire.

        THE CALLER PASSES THE OWNED VIEW (``schedules``), held handles and all,
        so this method splits it rather than assigning it wholesale. A held handle
        the caller still lists stays HELD — a create/cancel in the same runtime
        must not promote it onto the timer ("an unrelated create must not
        un-hold it"), and a copied list prepared before the fire landed (the
        interleaving the design calls out) must not reset the held one-shot back
        to its stale active row. So a held id keeps the held row's one-shot SHAPE
        (due-now, no bounds) and takes only the caller's CONTENT (message,
        notify): an edit rewords it in place, still held, and its occurrence is
        never repeated or discarded. UNLESS THE CALLER MOVED IT LATER: then the
        hold goes and the incoming row is an ordinary wake at that time. A stale
        pre-fire copy cannot look like that: a hold is due from the moment it fired.
        A held id the caller DROPS was cancelled:
        the hold goes, and the row is reported to ``on_removed`` so the spool and
        any queued delivery it left behind are purged like any other cancel.
        """
        async with self._write_lock:
            await self._update_locked(schedules)

    async def replace_rows(
        self,
        drop: Callable[[WakeSchedule], bool],
        add: Sequence[WakeSchedule] = (),
    ) -> None:
        """Drop the rows ``drop`` selects and append ``add``, read INSIDE the lock.

        :meth:`update` takes a list its caller built beforehand, so a caller
        that snapshots ``schedules`` while a pump is mid-delivery hands back the
        pre-advance copy of every row that pump fired, and the update re-arms
        them. A writer that only owns a few rows of its own (the cache
        keep-alive) needs the snapshot and the write under the one lock the
        pump also holds. Never call this from a deliver hook: the pump holds
        the lock for the whole delivery.
        """
        async with self._write_lock:
            kept = [row for row in self.schedules if not drop(row)]
            await self._update_locked([*kept, *add])

    async def _update_locked(
        self, schedules: list[WakeSchedule] | tuple[WakeSchedule, ...]
    ) -> None:
        """:meth:`update`'s body; the caller holds ``_write_lock``."""
        incoming = [schedule.model_copy(deep=True) for schedule in schedules]
        incoming.sort(key=lambda s: s.created_at)
        kept_ids = {schedule.id for schedule in incoming}
        removed = [s for s in self._schedules if s.id not in kept_ids]
        for held_id in list(self._held):
            if held_id not in kept_ids:
                removed.append(self._held.pop(held_id))
                self._held_reasons.pop(held_id, None)
        for row in incoming:
            held = self._held.get(row.id)
            if held is not None and row.next_due_at > held.next_due_at:
                del self._held[row.id]
                self._held_reasons.pop(row.id, None)
        # Runnable rows are the incoming ones that are NOT held; each held id
        # the caller kept is re-affirmed in place (content from the caller,
        # one-shot shape from the hold), so nothing resets it to a stale
        # active copy.
        self._schedules = [row for row in incoming if row.id not in self._held]
        # A load-time record belongs to the ADOPTED occurrence, not to the id: a
        # retime, recurrence/bounds edit, fired-count change or recreated row is a
        # different occurrence, and applying the old anchor/baseline to it advanced
        # it from the wrong due time and reported skips it never had (review
        # round 1, MAJOR 1). A removed or held id keeps nothing; a message- or
        # notify-only edit leaves the signature alone and keeps the record.
        runnable = {row.id: row for row in self._schedules}
        for wake_id in list(self._loaded):
            row = runnable.get(wake_id)
            if row is None or _occurrence_signature(row) != self._loaded[wake_id].signature:
                del self._loaded[wake_id]
        for row in incoming:
            held = self._held.get(row.id)
            if held is not None:
                self._held[row.id] = held.model_copy(
                    update={
                        "message": row.message,
                        "notify": row.notify,
                    }
                )
        try:
            await self._maybe_await(self._persist(list(self.schedules)))
        except Exception:
            logger.warning("wake persist failed", exc_info=True)
        self._arm()
        if removed and self._on_removed is not None:
            try:
                await self._maybe_await(self._on_removed(removed))
            except Exception:
                # Observation cannot break scheduling, and the schedules are
                # already persisted: a failed purge must not skip the change
                # notification below.
                logger.warning("wake on_removed failed", exc_info=True)
        self._notify_change()

    async def pump(self, now_ms: int | None = None) -> int:
        """Fire every due wake (delivering each and advancing it), persist if
        anything changed, and re-arm. Returns the number of wakes fired."""
        if self._disposed:
            return 0
        async with self._write_lock:
            now = now_ms if now_ms is not None else self._now()

            due = [s for s in self._schedules if s.next_due_at <= now]
            if due and self._suspended is not None and self._suspended():
                self._arm(floor_ms=SUSPENDED_RECHECK_MS)
                return 0
            kept = [s for s in self._schedules if s.next_due_at > now]
            fired = 0

            for schedule in due:
                occurrence = schedule.fired_count + 1
                if schedule.every_ms is None:
                    # A one-shot that has fired before is the last run of a
                    # bounded repeat, re-armed without its bounds by a departing
                    # runtime: its count is known, its total is not ("3/1").
                    planned_total: int | None = None if schedule.fired_count else 1
                else:
                    planned_total = schedule.limit
                record = self._loaded.pop(schedule.id, None)
                anchor = record.anchor_ms if record is not None else None
                load_reported = record.reported_due if record is not None else 0
                recurrence = (
                    schedule.model_copy(update={"next_due_at": anchor})
                    if anchor is not None
                    else schedule
                )
                # An early pull advances as the on-time fire it stands in for;
                # an overdue load advances from the same original anchor.  Use
                # these exact values for skip accounting as for recurrence.
                advance_now = max(now, anchor) if anchor is not None else now
                advanced = advance_wake_schedule(recurrence, advance_now)
                skipped = 0
                if schedule.every_ms is not None and _visible(schedule):
                    skipped = max(
                        due_while_down(recurrence, advance_now) - load_reported,
                        0,
                    )
                final = "retired" in advanced
                due_wake = DueWake(
                    schedule=schedule,
                    occurrence=occurrence,
                    planned_total=planned_total,
                    final=final,
                    skipped_occurrences=skipped,
                )
                try:
                    await self._maybe_await(self._deliver(due_wake))
                except Exception:
                    # A delivery that throws still advances the schedule,
                    # otherwise one broken wake becomes a hot loop.
                    logger.warning("wake delivery failed for %s", schedule.id, exc_info=True)
                fired += 1
                if "next" in advanced:
                    kept.append(advanced["next"])
                elif self._on_retire is not None:
                    try:
                        await self._maybe_await(self._on_retire(schedule, advanced["retired"]))
                    except Exception:
                        logger.warning(
                            "wake on_retire failed for %s",
                            schedule.id,
                            exc_info=True,
                        )

            if fired:
                kept.sort(key=lambda s: s.created_at)
                self._schedules = kept
                try:
                    # PERSIST THE OWNED VIEW, not the runnable rows: a held
                    # handle registered during this pump's delivery must reach
                    # disk in the same breath as the fire that produced it
                    # (review round 2, MINOR 1), and it must survive the retire
                    # that emptied its active row.
                    await self._maybe_await(self._persist(list(self.schedules)))
                except Exception:
                    # The schedules are already advanced in memory; a failed
                    # persist (disk full, transcript I/O) must not kill the
                    # scheduler — one OSError used to skip _arm() and leave
                    # every remaining wake dead for the life of the session.
                    logger.warning("wake persist failed", exc_info=True)
            self._arm()
            if fired:
                self._notify_change()
            return fired

    async def handover_pending(self) -> int:
        """Hand this runtime's pending handles to the successor. Strict.

        Takes the EXISTING write lock (the caller is ``process._hand_wakes_to_
        successor`` at the EXIT, not the delivery hook, so there is no re-entry
        risk), persists the complete owned view through the session's writer, and
        releases the holds ONLY once that write landed. Returns how many handles
        were handed over.

        STRICT WHERE ``update`` IS LENIENT — deliberately. ``update`` swallows a
        persist failure because it re-arms and keeps serving; a handover failure
        must NOT claim success, because the rows it could not write exist nowhere
        else the successor can see (a new runtime loads from the transcript). So
        a failed append RETAINS the holds and the rows, returns 0, and reports the
        failure loudly: the caller may retry, and a create in the meantime still
        sees the ids occupied. Idempotent: a second successful call finds nothing
        held and returns 0.

        The held flag is dropped only AFTER the write, so a crash between the two
        leaves the holds in place for a retry rather than orphaning the rows.
        """
        async with self._write_lock:
            if not self._held:
                return 0
            handed = len(self._held)
            try:
                await self._maybe_await(self._persist(list(self.schedules)))
            except Exception:
                # Ownership is RETAINED: the handle stays held, the caller is told
                # zero, and the loss is loud rather than silent (the alternative —
                # clearing the hold on a failed write — is the silent drop this
                # whole path exists to remove).
                logger.warning(
                    "could not hand %d pending wake(s) to a successor; ownership retained",
                    handed,
                    exc_info=True,
                )
                return 0
            self._held.clear()
            self._held_reasons.clear()
            logger.info("wake scheduler: handed %d pending wake(s) to the successor", handed)
            return handed

    async def release_pending(self) -> int:
        """Give held handles back to THIS timer: no successor is coming.

        The counterpart of :meth:`handover_pending` for a departure that was
        ABANDONED (``ServingSessionHandle.end_drain``). A hold is only right while
        a successor is on its way; a runtime that keeps serving is the only owner
        left, so a row still held would wait for as long as the process lives
        (measured 2026-12-22: 12 h, while every later wake in the same session
        fired on time).

        UNDER THE WRITE LOCK, so it must not be called from a deliver hook: a pump
        may be mid-delivery when the drain is abandoned, and it assigns
        ``_schedules`` from its own snapshot when it finishes. Waiting for it also
        picks up a hold that pump was still about to register.

        Nothing is persisted here. A hold a pump registered was written by that
        pump; one registered at a turn's end was not, and is only durable once the
        pump that fires it persists. The rows are due now, so ``_arm`` fires them on
        the next tick. Returns how many were released.
        """
        async with self._write_lock:
            if self._disposed or not self._held:
                return 0
            # ``schedules`` applies the held-row-wins rule, so an id is never live twice.
            rows = list(self.schedules)
            released = len(self._held)
            self._held.clear()
            self._held_reasons.clear()
            self._schedules = rows
            self._arm()
            self._notify_change()
            logger.info("wake scheduler: released %d held wake(s) to this runtime", released)
            return released

    def dispose(self) -> None:
        """Cancel the armed timer AND every in-flight tick task. asyncio has
        no ``unref``, so this is the only thing that stops a pending wake
        from keeping the loop alive."""
        self._disposed = True
        self._cancel_timer()
        for tick in list(self._tick_tasks):
            if not tick.done():
                tick.cancel()
        self._tick_tasks.clear()
        # A disposed scheduler holds nothing: the session is gone with it, and a
        # successor loads the durable rows regardless.
        self._held.clear()
        self._held_reasons.clear()

    # -- internals ----------------------------------------------------------

    def _notify_change(self) -> None:
        if self._on_change is None:
            return
        try:
            self._on_change()
        except Exception:  # noqa: BLE001 — observation cannot break scheduling
            logger.warning("wake on_change failed", exc_info=True)

    @staticmethod
    async def _maybe_await(value: Any) -> Any:
        if inspect.isawaitable(value):
            return await value
        return value

    def _arm(self, *, floor_ms: int = MIN_ARM_MS) -> None:
        self._cancel_timer()
        # RUNNABLE ROWS ONLY: a held handle is not a fire this runtime will make,
        # so arming for its overdue instant would set a tick that finds nothing
        # to pump and re-arms forever (a due-now loop) while pinning the runtime
        # warm for a wake a successor owns.
        runnable = self.armed_schedules
        if self._disposed or not runnable:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No running loop (constructed outside async, or called from a
            # sync callback): we cannot arm; warn and flag so the session's
            # async init re-arms with one ``pump()``.
            logger.warning(
                "wake scheduler armed without a running event loop; "
                "pending wake(s) will fire only after the next pump()"
            )
            self.needs_rearm = True
            return
        self.needs_rearm = False
        now = self._now()
        next_due = min(schedule.next_due_at for schedule in runnable)
        delay_ms = max(0, next_due - now)
        delay_ms = min(delay_ms, MAX_ARM_MS)
        delay_ms = max(delay_ms, floor_ms)
        self._timer = loop.call_later(delay_ms / 1000.0, self._on_timer)

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _on_timer(self) -> None:
        self._timer = None
        if self._disposed:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        # Track every tick so dispose() cancels all of them; a re-arm used to
        # overwrite the single slot and orphan the in-flight pump.
        task = loop.create_task(self._tick())
        self._tick_tasks.add(task)
        task.add_done_callback(self._tick_tasks.discard)

    async def _tick(self) -> None:
        await self.pump()
