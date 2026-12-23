"""Shared LaunchAgent plist helpers: addressability, staleness, and the repair.

WHY THIS MODULE EXISTS
----------------------
Three of the four installers (``mobile``, ``tunnels``, ``browser_bridge``) wrote
their plist at install time and never looked at it again, so a plist written by
an older build kept running that older build's interpreter for as long as the
job existed. ``wakes`` is the one that already repaired itself, "idempotent by
CONTENT, not by existence"; this module is that idea lifted out of it so the
other three can share the parts that are the same — and, more importantly, so
the parts that are dangerous are written once:

- **The addressability guard.** ``launchctl`` has no notion of a sandbox: it
  always addresses the calling user's live session, whatever ``Path.home()``
  has been redirected to. A test that patches ``home`` to a tmpdir — the
  ordinary way to test an installer — would otherwise rewrite and restart the
  operator's REAL daemon. ``wakes/install.py`` documents the incident that put
  this guard in (a live unit pointed at a pytest tmpdir). The test is
  IDENTITY, not location: the plist path must be the one the passwd home
  produces, because a containment test fails open whenever a redirected home
  lands inside the real one (``TMPDIR`` under ``$HOME`` is not exotic) — see
  :func:`is_own_plist`.

- **The config-dir guard.** A plist that records a config dir (``wakes``,
  ``tunnels``) must not be rewritten to point at a store that is outside the
  real home: that is how a sandbox run plants a supervised unit pointed at a
  directory that vanishes when the sandbox ends.

- **Bootout + bootstrap, never ``kickstart -k``, after a rewrite.** MEASURED on
  macOS with a scratch label, ``Program`` = the branded hardlink and
  ``ProgramArguments[0]`` = a label: after rewriting the plist on disk,
  ``launchctl kickstart -k`` returned 0, started a NEW pid, and kept running
  the PREVIOUS argv — its marker file was never written, the old one still was.
  launchd restarts from the in-memory job definition, so a re-write followed by
  a kickstart silently repairs nothing. ``bootout`` + ``bootstrap`` on the same
  scratch label did pick up the new argv. ``wakes``'s kickstart repair is
  correct for the different case it handles (the plist is right and the job is
  stopped) and is left alone.

- **A ``bootout`` + ``bootstrap`` pair is a RACE, so it is written once.**
  Measured on macOS 2026-09-17: issued back to back, the bootstrap fails with
  ``Bootstrap failed: 5: Input/output error`` on 8 attempts out of 8 (3 of 4
  with a ~50 ms gap) and succeeds at ~500 ms, because launchd is still tearing
  the previous job down. The bootout has already succeeded at that point, so
  the failure leaves the daemon DOWN. All four installers open-coded this pair;
  :func:`reload_job` is now the only copy — bootout tolerating an absent job,
  a bounded wait for the label to be released, bounded bootstrap retries, and
  a check that the job is registered before anything claims success.

- **A current plist is not a current BUILD, and its repair is a ``kickstart``.**
  Under the generation layout every daemon's plist names the stable shim, so it is
  byte-identical across builds and a content comparison cannot see a daemon that is
  still serving a generation the pointer has left — measured on the operator's
  machine 2026-09-24, where two of the four daemons were two and three generations
  behind while all four plists compared equal. What can see it is the running
  process's own argv (:func:`local_operator.update.stale_generation_of_process`),
  and the repair is :func:`restart_if_build_moved`: a ``kickstart -k``, which is
  correct HERE precisely because the plist did NOT change — launchd restarts the
  job from its in-memory definition, and that definition names the shim, which
  resolves ``current`` afresh at every exec. The rewrite-then-reload rule above is
  about a plist that CHANGED, and the two must not be confused: this is the
  narrower repair of the two (it never unregisters the label).

- **A loaded-but-stopped job is a NAMED decision, not a silent skip.** Both
  questions above decline for a daemon that is not running — correctly, each on
  its own terms — and nothing then owned the state. Measured 2026-09-27: the
  Radient tunnel connector was found loaded and stopped, ~12 hours down, with no
  park record and ``config.stopped: false``, while five ``lop update`` installs
  walked this refresh in silence. The missing arm is
  :func:`start_if_stopped`, wired where a caller can state the one policy it
  cannot know: whether a stop was the operator's own.

WHY THE REPAIR MUST RUN IN A NEW PROCESS
----------------------------------------
``lop update`` upgrading the wheel does not change the code its own process has
already imported. A repair run in-process would render the OLD plist shape and
therefore rewrite nothing — the pre-fix behaviour with more code. Everything in
this module is executed by a child started from the NEW wheel; see
``update.refresh_daemons_after_upgrade``.
"""

from __future__ import annotations

import logging
import os
import plistlib
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Literal

logger = logging.getLogger(__name__)

#: Where a user-level LaunchAgent lives. Both halves are needed by
#: :func:`is_own_plist`, which builds the expected path from the passwd home.
_PLIST_DIR = ("Library", "LaunchAgents")

PlistRefreshKind = Literal[
    "unsupported",
    "not-installed",
    "not-addressable",
    "current",
    "repaired",
    "restarted",
    "revived",
    "left-stopped",
    "failed",
    # The running process is provably on a superseded generation and a rule
    # forbade moving it (``detail`` says which). Reported, never silent: see
    # ``update._systemd_restart_if_build_moved``.
    "stale",
    # Restarted, but the new process's generation could not be read, so the
    # move is reported as unverified rather than claimed (review R1-2).
    "unverified",
]

ReloadOutcome = Literal["reloaded", "not-addressable", "failed"]

#: How long to wait for launchd to actually RELEASE a label after ``bootout``.
#:
#: MEASURED on macOS (2026-09-17, ``gui/501``, scratch label): bootout returns
#: before the job is gone. A bootout-then-bootstrap pair issued back to back
#: failed with ``Bootstrap failed: 5: Input/output error`` on **8 attempts out
#: of 8**; with a ~50 ms gap it still failed **3 times out of 4**; it succeeded
#: at ~500 ms and again at 5 s, on the same plist that never changed. So the
#: EIO is the teardown race, not a broken plist — which is why the fix is to
#: wait for the label and then STILL retry (see the bootstrap budget below),
#: rather than to treat the first failure as final.
_LABEL_RELEASE_DEADLINE_S = 2.5

#: Poll spacing for that wait. The label usually stops resolving immediately on
#: an idle machine, so this is the granularity of an early exit, not a delay.
_LABEL_RELEASE_POLL_S = 0.05

#: Bootstrap retry budget for ONE reload, and the first backoff between tries.
#: Sized from the measurement above (~500 ms was enough at the worst spacing)
#: with an order of magnitude of headroom, and corroborated on a real machine
#: (PR #1231's review round): a stubborn daemon's whole reload took 5.2 s, and
#: the four the upgrade refresh walks took 21 s together.
#:
#: WHAT THESE BUDGETS ARE, AND WHAT THEY ARE NOT. They bound the WAITING this
#: module does — 2.5 s + 6.0 s = 8.5 s per daemon, 34 s for four. They do NOT
#: bound the calls themselves: each ``launchctl`` invocation is bounded by the
#: RUNNER's own timeout (15 s in ``mobile``/``browser``/``wakes``, 20 s in
#: ``tunnels``), and a reload makes at least four of them (bootout, at least one
#: ``print``, at least one ``bootstrap``, one verifying ``print``). So a machine
#: on which launchctl answers NOTHING can spend more than
#: ``update._DAEMON_REFRESH_TIMEOUT_S`` (60 s — the cap on the child that
#: refreshes all four plists) on a single daemon and be killed mid-refresh,
#: leaving it booted out. That cap bounds how long an upgrade may be held
#: hostage; it cannot promise a reload finishes, which is exactly why the
#: recovery is a NAMED command (``lop <daemon> install``) rather than a longer
#: timeout here. The budgets below assume launchctl answers in milliseconds,
#: which is what it does when it is not wedged at all.
_BOOTSTRAP_DEADLINE_S = 6.0
_BOOTSTRAP_BACKOFF_S = 0.1
_BOOTSTRAP_BACKOFF_CAP_S = 1.0

#: How long to re-probe for registration after a bootstrap that exited 0, on
#: the same backoff. Far shorter than the bootstrap budget because it is not
#: waiting for a load to succeed — only for a load that already reported
#: success to become visible. A single probe here would report a GOOD reload as
#: STOPPED (see :func:`_await_registration`).
_REGISTRATION_DEADLINE_S = 1.5


@dataclass(frozen=True)
class JobReload:
    """What one supervised job's ``bootout`` + ``bootstrap`` reload did.

    A ``launchctl`` pair run back to back is a race on macOS: the bootstrap
    lands while launchd is still tearing the previous job down and fails with
    ``Bootstrap failed: 5: Input/output error``, which leaves the daemon DOWN
    and, in the silent case, says nothing at all. Every installer used to issue
    exactly that pair inline (four copies), so every installer had the defect.

    ``detail`` is launchd's OWN stderr, never a paraphrase: it is what
    :func:`reload_failure` turns into the sentence that names the recovery
    command. ``attempts`` is how many bootstraps it took, so a machine that
    needed the retries is visible in a log rather than invisible.

    Never an exception: the only callers that matter are a ``lop update``
    refresh that has already succeeded, and an installer whose failure is a
    message rather than a traceback.
    """

    label: str
    outcome: ReloadOutcome
    detail: str = ""
    attempts: int = 0

    @property
    def ok(self) -> bool:
        return self.outcome == "reloaded"

    def as_refresh_failure(self, *, name: str, path: Path, recovery: str) -> PlistRefresh:
        """The ``lop update`` outcome for a reload that did not happen.

        The two failure shapes are NOT the same and must not be reported as
        one: ``not-addressable`` never reached launchd at all — the guard
        (:func:`is_own_plist`) refused before anything was booted out — so it
        gets the same silent non-event the per-daemon guards report, whereas a
        genuine failure DID boot the job out and goes through
        :func:`reload_failure`, whose sentence says the daemon is STOPPED and
        names the command that brings it back.
        """
        if self.outcome == "not-addressable":
            return PlistRefresh(name=name, kind="not-addressable")
        return reload_failure(name, path, recovery, self.detail)


@dataclass(frozen=True)
class PlistRefresh:
    """What a per-daemon repair did. Never an exception — see ``update.py``.

    ``name`` is the daemon's human name ("mobile", "browser bridge", "tunnel",
    "wakes supervisor") because this is what the upgrade summary prints; the
    caller owns the vocabulary, this type only carries it.

    ``unsupported`` is the honest answer on a platform with no LaunchAgent to
    repair (Linux, where the unit is re-read on every start) and on a machine
    with no ``launchctl``; it is deliberately silent, because a platform that
    cannot have this problem must not read as a failure on every upgrade.

    ``detail`` carries the specifics whichever rung of the ladder produced them:
    the generation a ``restarted`` daemon was still running, launchd's own stderr
    on a ``failed`` rewrite. ``summary`` and ``warning`` are the two readers, and
    each uses the one that belongs to it.

    ``consequence`` is the one clause a daemon's repair site adds about what the
    operator may NOTICE, and only the tunnel and the network relay have one to
    give: theirs are the restarts a person can feel (remote access; the mesh —
    the relay joined the roll on 2026-10-04, design round 1, D1). It rides on the outcome
    rather than in the shared sentence because it is per-daemon knowledge — the
    repair site knows it and the shared template cannot — and it is deliberately
    absent for a restart that could not be confirmed
    (:func:`build_move_failure`), so it can never be printed over a move that did
    not happen. It DISPLACES the generation id where it exists (round 2 ruling).

    It must not promise an OUTCOME the summary cannot see (round 2, D5): a
    restarted connector can come up with remote access still down — `LOGIN_REQUIRED`,
    `REFUSED` on suspended billing and `LEASE_PENDING` are all states where it does
    not return by itself — so the clause describes what to expect, never that
    everything is well.
    """

    name: str
    kind: PlistRefreshKind
    detail: str = ""
    consequence: str = ""

    def summary(self) -> str:
        """The upgrade-summary line, or ``""`` when there is nothing to say.

        Only a repair speaks. A daemon that is absent, unaddressable from here
        or already current is the normal state of a machine and printing a line
        for it would turn every upgrade into a list of non-events — the same
        reason the mobile refresh stays silent when it skips.

        THE ``restarted`` LINE IS A SECOND REPAIR and says the one thing the
        ``repaired`` line cannot: no unit was rewritten. The reader's question is
        "why did my tunnel bounce on an upgrade that changed nothing?", and the
        answer is the generation the daemon was still running — so the line names
        where it went and where it was.

        THE WORDING IS THE DESIGNER'S, twice over (design review rounds 1 and 2), and
        each part of it is deliberate: no backticked ``current`` (that reads as a
        command the reader could run, and this is a concept); an em-dash for the
        consequence clause, as the sibling summary lines use; and "the new build"
        rather than the pointer's own vocabulary, because the generation id in the
        parentheses only makes sense to someone who has read this module. It claims
        the daemon was RESTARTED, never that it is now healthy, verified on the new
        build, or still up — the confirmation behind it proves a new PROCESS is
        behind the label, and launchd publishes a pid even for an attempt that dies
        instantly (QA round 2, Q5). A restart that launchd refused, or that brought
        no process back, is not reported as this at all
        (:func:`build_move_failure`).

        THE ``revived`` LINE REPORTS A THIRD REPAIR, and it names the one fact a
        reader cannot infer: the daemon was DOWN before this refresh looked, and
        nothing about the plist or the build said so. "stopping silently" is the
        part that matters — no rewrite happened, no generation moved, and
        launchd's own contract means nothing was retrying it, so until this line
        the stop was invisible (2026-09-27: ~12 hours down, five upgrades, no
        line). It carries the same discipline as ``restarted``: the confirmation
        proves a new PROCESS came up, never that everything is well, and the
        clause is the caller's. 78 columns with the tunnel's clause and 77 with
        the relay's, so each is still one row at 80.

        THE CONSEQUENCE CLAUSE DISPLACES THE GENERATION ID (round 2 ruling), rather
        than following it: following it put this line at 119 columns, which re-opened
        the width D2 had just closed, and the id is the one span a reader who has not
        read this module cannot decode — whether it is even actionable is the ruling's
        business, not this function's. The daemons with no clause keep the tail,
        so a block in which one of them moved still carries provenance on screen.
        """
        if self.kind == "repaired":
            return f"{self.name} daemon: refreshed a stale LaunchAgent and restarted it"
        if self.kind == "restarted":
            if self.consequence:
                return f"{self.name} daemon: restarted onto the new build — {self.consequence}"
            return f"{self.name} daemon: restarted onto the new build (was on {self.detail})"
        if self.kind == "revived":
            if self.consequence:
                return f"{self.name} daemon: restarted after stopping silently — {self.consequence}"
            return f"{self.name} daemon: restarted after stopping silently"
        return ""

    def warning(self) -> str:
        """The line for the upgrade summary's stderr, or ``""``.

        A failure DETAIL is a whole sentence rather than a token: the reload
        failures name the command that restores a stopped daemon, and that
        sentence is the point of the line, so it is printed as it stands.
        """
        if self.kind == "failed":
            return f"warning: {self.name} daemon was not refreshed: {self.detail}"
        if self.kind == "stale":
            # A LEFT-ON-PURPOSE daemon is still a daemon on an old build, so it
            # is a warning: silence here is what let three Linux daemons sit
            # one to two releases behind a "complete" update (2026-11-17).
            return f"warning: {self.name} daemon is still on an older build: {self.detail}"
        if self.kind == "unverified":
            return f"warning: {self.name} daemon move is unverified: {self.detail}"
        return ""


def _no_real_home_detail(path: Path, label: str) -> str:
    """Why a reload could not be addressed, WITHOUT reading the uid again.

    ``os.getuid`` is exactly what is unavailable on the platform this branch
    exists for — Windows — so it is best-effort in the sentence. A message that
    raised ``AttributeError`` while explaining why launchd could not be
    addressed would be the very failure this guard exists to prevent, and it
    did: the uid was interpolated here unconditionally.
    """
    uid = getattr(os, "getuid", None)
    who = f"uid {uid()}" if uid is not None else "this user"
    return (
        f"cannot read the passwd entry for {who}, so there is no way to tell "
        f"whether {path} is the real LaunchAgent for {label}"
    )


def reload_failure(name: str, path: Path, recovery: str, error: str) -> PlistRefresh:
    """Outcome for a repair that rewrote the plist but could not reload the job.

    THE ONE FAILURE IN THE LADDER THAT LEAVES THE MACHINE CHANGED **AND** THE
    SERVICE DOWN: ``bootout`` succeeded, so the daemon the operator had is no
    longer running, and a bare ``launchctl`` error reads like a stale-file
    problem rather than a stopped service. The ``recovery`` command named here
    is that daemon's own installer (``lop mobile install``, ``lop browser
    install``, ``lop tunnel install``, ``lop wake install``), which rewrites
    the same plist and loads it again. One helper so all four installers cannot
    drift in how they say this.

    ``error`` is :attr:`JobReload.detail`, which carries launchd's own stderr
    rather than a summary of it: the sentence is only useful if the reader can
    see what launchd objected to.
    """
    return PlistRefresh(
        name=name,
        kind="failed",
        detail=(
            f"rewrote {path} but launchctl could not load it: {error} "
            f"— the daemon is now STOPPED; run `{recovery}` to reinstall it"
        ),
    )


def build_move_failure(name: str, recovery: str, stale: Path, *, why: str) -> PlistRefresh:
    """Outcome for a daemon whose BUILD had moved and could not be restarted.

    THE SECOND FAILURE SHAPE, and it deliberately does not borrow
    :func:`reload_failure`'s sentence. That one is about a plist this repair just
    REWROTE and a ``bootout`` that has already landed, so it may say the daemon is
    STOPPED. Here nothing was written — the plist was already correct — and neither
    failure below tells us whether the job is still on the old build or has stopped,
    so the honest line is what both share: it WAS on an install that is not
    ``current``, and a command exists that fixes it. Past tense throughout, on
    purpose: "is still running" would claim something this code cannot see.

    ``why`` is what launchd's answer actually establishes, and it is a parameter
    because there are two shapes (review round 1, R3):

    * **the restart was refused** — ``kickstart -k`` answered non-zero, so nothing
      was asked to happen;
    * **the restart was accepted and brought no new process up** — the exit code was
      0 and the re-probe found no new pid, which is a daemon that exited
      immediately (a bad build, a port already taken, a shim that cannot resolve the
      pointer). Reporting THAT as a successful restart is what R3 was about: this is a
      separate sentence rather than the same one, because the operator's next move
      is the same but the reason is not.

    The reader of this line is deciding whether to touch anything, so it names the
    command that fixes either shape — the same four strings, for the same reason, as
    :func:`reload_failure`. The wording is the designer's (design review round 1,
    D3): the distinguishing fact leads, and the recovery verb is "move it onto this
    build" rather than a fourth purpose phrase.
    """
    return PlistRefresh(
        name=name,
        kind="failed",
        detail=(
            f"it was still on an older install ({stale.name}) and {why} "
            f"— run `{recovery}` to move it onto this build"
        ),
    )


def revive_failure(name: str, recovery: str, *, why: str) -> PlistRefresh:
    """Outcome for a daemon that had stopped and could not be started again.

    THE THIRD FAILURE SHAPE, and it deliberately borrows neither sibling's
    sentence. :func:`reload_failure`'s is about a plist this repair just rewrote
    ("the daemon is now STOPPED"); :func:`build_move_failure`'s is about an
    install that had moved. Here neither is true — nothing was written, no
    generation is named, and the daemon was already down before this refresh
    looked — so the honest line is what both failures share: it had stopped, the
    restart did not happen, and a command exists that brings it back.

    ``why`` is what the attempt actually establishes, and like
    :func:`build_move_failure` it is a parameter because there are two shapes:
    ``kickstart`` refused (nothing was asked to happen, so the operator's next
    move is what it always was), or ``kickstart`` accepted and no new process
    came up (a daemon that died on start — a bad build, a port already taken, a
    park flapping). The recovery command is the same installer spelling the
    other two sentences carry, for the same reason: the reader is deciding
    whether to touch anything, and the answer may not depend on which of the
    three shapes they hit.
    """
    return PlistRefresh(
        name=name,
        kind="failed",
        detail=f"it had stopped and {why} — run `{recovery}` to bring it back",
    )


def _text(value: object) -> str:
    """``str`` from whatever a ``launchctl`` wrapper captured.

    The helpers in this repo capture with ``text=True``, but that is a choice
    each caller makes and ``subprocess`` returns bytes without it — including
    from a test stub standing in for one. One adapter here is cheaper than a
    shape every reload caller has to remember.
    """
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return value if isinstance(value, str) else ""


def _launchctl_message(result: object) -> str:
    """launchd's own words for a failed call, NEVER discarded.

    ``stderr`` first (that is where launchd explains itself), then stdout, then
    the exit status — a bare "it failed" is the failure mode this whole module
    exists to delete, so there is always something to print.
    """
    message = (
        _text(getattr(result, "stderr", "")).strip() or _text(getattr(result, "stdout", "")).strip()
    )
    if message:
        return message
    return f"launchctl exited {getattr(result, 'returncode', '?')}"


def _call(run: Callable[..., object], *args: str) -> tuple[object | None, str]:
    """One guarded ``launchctl`` call: ``(result, "")`` or ``(None, why)``.

    ``reload_job`` answers with a structured failure and never raises, and a
    wedged launchd is exactly where a raise would be worst: the bootout has
    already succeeded by then, so an escaping ``TimeoutExpired`` hands the
    caller a traceback while the daemon is DOWN — the opposite of the recovery
    sentence this module exists to print. A runner that raises is therefore the
    same KIND of answer as one that exits non-zero; only the words differ, and
    they are kept verbatim.
    """
    try:
        return run(*args), ""
    except Exception as exc:  # noqa: BLE001 — the runner's failure IS the answer
        return None, f"launchctl did not answer ({exc.__class__.__name__}: {exc})"


def _monotonic() -> float:
    """Indirection over ``time.monotonic`` so a test can exhaust a deadline."""
    return time.monotonic()


def _sleep(seconds: float) -> None:
    """Indirection over ``time.sleep``, for the same reason."""
    time.sleep(seconds)


class JobDomainUnavailable(RuntimeError):
    """This host has no ``gui/<uid>`` launchd domain — it has no launchd at all.

    Raised by :func:`job_domain` on a platform without ``os.getuid``. It exists
    so that failure is a NAMED refusal rather than ``AttributeError: module 'os'
    has no attribute 'getuid'``, which is what a caller saw before. Nothing in
    this module's documented path can reach it: ``reload_job`` refuses on
    :func:`real_home` first, and every installer branches on
    :func:`local_operator.supervisors.supervisor` before touching launchd.
    """


def job_domain() -> str:
    """The per-user launchd domain every LaunchAgent in this module lives in.

    ``gui/<uid>`` is derived from the uid and NOT from ``$HOME``, which is the
    whole reason :func:`is_own_plist` is an identity test: launchd addresses
    the calling user's live session however the process has redirected its
    home. Supplying this domain explicitly is also what keeps the reload's
    probes addressable — ``launchctl print <plist path>`` is not a thing.
    """
    try:
        return f"gui/{os.getuid()}"
    except AttributeError as exc:  # pragma: no cover - no launchd off POSIX
        raise JobDomainUnavailable(
            "launchd has no domain on this platform (no os.getuid); macOS-only"
        ) from exc


def _pid_from_print(printed: str) -> int | None:
    """The pid in a ``launchctl print`` body, or ``None``.

    ``pid = 47545`` is printed only while a process is alive behind the label (the
    same reading ``wakes.install._parse_supervisor_state`` makes); a job that has
    exited prints ``last exit code`` instead and no pid line at all, which is the
    distinction this module needs and the one a bare ``state = running`` cannot
    give. Anchored per line and tolerant of the leading whitespace launchd's tree
    format uses.
    """
    match = re.search(r"^\s*pid = (\d+)", printed, re.MULTILINE)
    return int(match.group(1)) if match else None


class JobState(str, Enum):
    """The supervisor's ONE observation, not an inference from missing PID data."""

    LIVE = "live"
    ABSENT = "absent"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class JobObservation:
    state: JobState
    pid: int | None
    reason: str
    loaded_no_restart: bool | None = None


def _loaded_no_restart(body: str, target: str, pid: int) -> bool | None:
    """Loaded policy from a complete, supported job print, never disk bytes.

    launchd caches a plist at bootstrap: restoring KeepAlive=False on disk
    does NOT change the loaded job (review reproduced a real restart). Only
    this SAME target/PID snapshot can prove policy. Parse top-level entries,
    not substrings in arguments/environment/nested coalitions. Unsupported,
    duplicate or truncated shapes are unknown, and strong admission refuses.
    The supported neutral shape is the utility's actual full launchctl print;
    future fields/flags are unknown rather than assumed non-triggering.
    """
    lines = [line for line in body.splitlines() if line.strip()]
    if len(lines) < 3 or lines[0] != f"{target} = {{" or lines[-1] != "}":
        return None
    fields: dict[str, str] = {}
    structured = {
        "arguments",
        "environment",
        "inherited environment",
        "default environment",
        "resource coalition",
        "jetsam coalition",
        "event triggers",
        "event channels",
    }
    sections: list[int] = []
    section_key = ""
    for line in lines[1:-1]:
        if sections:
            # Recognizing a field NAME cannot certify its VALUE grammar:
            # scalar arguments/environment previously became positive proof.
            # Track every nested closure at its exact indentation. Arguments
            # are opaque leaf strings (including embedded braces), never map
            # headers; map sections use the supervisor's keyed grammar.
            depth = len(line) - len(line.lstrip("\t"))
            content = line[depth:]
            if section_key == "arguments":
                if line == "\t}":
                    sections.pop()
                elif depth != 2:
                    return None
            elif content == "}":
                if depth != sections[-1]:
                    return None
                sections.pop()
            elif depth != sections[-1] + 1:
                return None
            else:
                # Env uses => with an OPAQUE string value: a suffix " = {"
                # inside that value is not a map opener. Other supported map
                # sections use =; only its entire value { opens a child. Bind
                # the delimiter to section context, never skip arbitrary =>
                # text in a coalition/trigger or interpret payload substrings.
                environment = section_key in {
                    "environment",
                    "inherited environment",
                    "default environment",
                }
                key, delimiter, value = content.partition(" => " if environment else " = ")
                if not delimiter or not key.strip() or (" = " if environment else " => ") in key:
                    return None
                if not environment and value == "{":
                    sections.append(depth)
            continue
        if not line.startswith("\t") or line.startswith("\t\t"):
            return None
        entry = line[1:].split(" = ", 1)
        if len(entry) != 2 or not entry[0] or entry[0] in fields:
            return None
        key, value = entry
        if (key in structured) != (value == "{"):
            return None
        fields[key] = value
        if key in structured:
            section_key = key
            sections.append(1)
    if sections or fields.get("pid") != str(pid) or fields.get("state") != "running":
        return None
    # ``job state`` is launchd's own lifecycle reading, not a restart setting.
    # It is also not always present: sampling one live job's ``launchctl
    # print`` every 0.2 s on Darwin 27.0.1 (2026-10-26) showed the line from
    # t+0.4 s in one run and never across 16 s in the next. A real owner
    # (scripts/run_episode.py) was refused with the exact "no-restart policy is
    # unverified" sentence on an admission body whose only off-allowlist field
    # was ``job state = running``, while a trivial probe owner that admitted
    # inside the same window passed -- so treating the field as an unknown
    # shape refused genuine production owners. Only the running state this
    # body's pid/state proof already asserts is neutral here; any other value
    # is a shape this parser does not understand and stays unknown. KeepAlive
    # still has to be absent from ``properties`` and triggers from their own
    # fields, below.
    job_state = fields.get("job state")
    if job_state is not None and job_state != "running":
        return None
    properties = fields.get("properties")
    if properties is None:
        return None
    flags = [part.strip() for part in properties.split("|")]
    if any(not flag for flag in flags) or len(set(flags)) != len(flags):
        return None
    if "keepalive" in flags or any(
        key in fields
        for key in ("run interval", "event triggers", "event channels", "calendar interval")
    ):
        return False
    if not set(flags) <= {"runatload", "inferred program"}:
        return None
    neutral = {
        "active count",
        "path",
        "type",
        "state",
        "program",
        "arguments",
        "working directory",
        "stdout path",
        "stderr path",
        "inherited environment",
        "default environment",
        "environment",
        "domain",
        "asid",
        "minimum runtime",
        "exit timeout",
        "runs",
        "pid",
        "immediate reason",
        "forks",
        "execs",
        "initialized",
        "trampolined",
        "started suspended",
        "proxy started suspended",
        "checked allocations",
        "checked allocations reason",
        "checked allocations flags",
        "last exit code",
        "last terminating signal",
        "resource coalition",
        "jetsam coalition",
        "spawn type",
        "jetsam priority",
        "jetsam memory limit (active)",
        "jetsam memory limit (inactive)",
        "jetsamproperties category",
        "jetsam thread limit",
        "job state",
        "cpumon",
        "sanitizer flags",
        "properties",
    }
    required = {
        "active count",
        "path",
        "type",
        "state",
        "program",
        "arguments",
        "environment",
        "domain",
        "runs",
        "pid",
        "spawn type",
        "properties",
    }
    if not required <= fields.keys() or fields.get("type") != "LaunchAgent":
        return None
    return True if set(fields) <= neutral else None


#: ``launchctl print``'s exit code for a label that is not registered. Every other
#: non-zero code is a failure to answer, not an answer.
JOB_ABSENT_EXIT = 113


def observe_job(*, label: str, path: Path, run: Callable[..., object]) -> JobObservation:
    """One guarded launchctl snapshot: live, positively absent, or unknown.

    A failed PID reading is NOT death. A caller that probes twice can combine
    the first unavailable answer with a second running answer and still call
    the owner lost (the native-caller review reproduced exactly that). Keep
    state/PID/reason together from ONE call; legacy boolean/PID APIs below
    merely project it. Refusal, timeout and incomplete output remain unknown,
    never permission to tear down an owner or a physical descendant tree.
    """
    if not is_own_plist(path, label):
        return JobObservation(JobState.UNKNOWN, None, "job address is not verified")
    result, _ = _call(run, "print", f"{job_domain()}/{label}")
    if result is None:
        return JobObservation(JobState.UNKNOWN, None, "supervisor did not answer")
    code = getattr(result, "returncode", None)
    if code == JOB_ABSENT_EXIT:
        return JobObservation(JobState.ABSENT, None, "registration is absent")
    if code != 0:
        return JobObservation(JobState.UNKNOWN, None, "supervisor reading is unavailable")
    body = _text(getattr(result, "stdout", ""))
    pid = _pid_from_print(body)
    if pid is not None and pid > 0:
        return JobObservation(
            JobState.LIVE,
            pid,
            "supervisor reports a running PID",
            loaded_no_restart=_loaded_no_restart(body, f"{job_domain()}/{label}", pid),
        )
    state = re.search(r"(?m)^\s*state\s*=\s*([^\r\n]+)$", body)
    if state is not None and state.group(1).strip() in ("not running", "exited"):
        return JobObservation(JobState.ABSENT, None, "supervisor reports a stopped job")
    return JobObservation(JobState.UNKNOWN, None, "supervisor output has no conclusive PID/state")


def job_pid(*, label: str, path: Path, run: Callable[..., object]) -> int | None:
    """The pid launchd is running for ``label``, or ``None``.

    :func:`job_running`'s reading, KEPT rather than collapsed to a boolean: the
    build probe needs the pid to ask the running process what it loaded (see
    :func:`restart_if_build_moved`), and a second ``launchctl print`` regexp
    somewhere else is exactly the kind of duplicate this module exists to avoid.
    ``job_running`` is now the ``is not None`` of this.

    ``launchctl print`` and not a health probe, because only launchd knows which
    process it is running: a leftover FOREGROUND daemon on the same port answers
    every probe while the supervised one is dead (the trap
    ``mobile.install._our_daemon_listening`` was written for). A label that is not
    registered at all answers non-zero, which is also "no pid".

    TAKES THE PLIST PATH AND APPLIES :func:`is_own_plist`, exactly as
    :func:`reload_job` does and for the same reason: the LABEL is a fixed module
    constant in two of the three installers while the plist path moves with
    ``$HOME``, so asking about ``gui/<uid>/<label>`` from a redirected home is a
    question about the OPERATOR's job, not this run's. Round 1 (R-1) reproduced the
    inverse of the incident ``AGENTS.md`` records: a sandboxed install that found a
    loaded-but-stopped job issued ``kickstart -k gui/501/<label>`` against the
    operator's live daemon. A caller that forgot the guard cannot reach launchd
    through this function.

    ``None`` on a refusal, which sends callers down the path they took before this
    existed. Never raises: an unanswerable supervisor has no pid.
    """
    return observe_job(label=label, path=path, run=run).pid


def job_running(*, label: str, path: Path, run: Callable[..., object]) -> bool:
    """Whether launchd holds a LIVE PID for ``label`` right now.

    The question a compare-then-skip has to answer before it declines to
    reload: with the file already correct, a running job needs nothing, and a
    DEAD one needs the reload the old unconditional rewrite was silently
    providing. Getting this wrong is not cosmetic — skipping a needed reload
    leaves the daemon down.

    :func:`job_pid` is the reading; this is its boolean, kept because the question
    "is it running" is what most callers ask and because the two must never drift
    apart about what "running" means.

    False on a refusal, which sends the caller to :func:`reload_job` — which
    refuses too, and says so with its own sentence, so a sandboxed run declines
    loudly rather than silently. Never raises: an unanswerable supervisor
    returns False, and False means the caller does the work it did before.
    """
    return job_pid(label=label, path=path, run=run) is not None


def _registration(target: str, run: Callable[..., object]) -> tuple[bool, str]:
    """``(registered, why)`` for one guarded ``launchctl print``.

    ``print`` and only ``print``: it answers about the label launchd knows, and
    is what the reload waits on and verifies with. A job that has exited still
    prints (a real trap this codebase has already been bitten by — see
    ``wakes/install.supervisor_state``), which is exactly right here, where the
    question is "is the job registered", not "is it running".

    ``why`` is empty when registered, launchd's own words when it answered
    non-zero, and the runner's reason when it did not answer at all.
    """
    result, why = _call(run, "print", target)
    if result is None:
        return False, why
    if getattr(result, "returncode", 1) == 0:
        return True, ""
    return False, _launchctl_message(result)


def _wait_for_label_release(
    target: str, run: Callable[..., object], *, deadline_s: float = _LABEL_RELEASE_DEADLINE_S
) -> bool:
    """Wait, bounded, for ``bootout`` to actually release the label.

    Returns whether the label went away within the deadline. The first probe
    is immediate, so a job that was never loaded (the ordinary "bootout an
    absent job" case) costs one call and no sleep. A label STILL resolving at
    the deadline is not an error here: the bootstrap below retries on its own
    budget and reports launchd's own words if it truly cannot load, which is
    the honest answer rather than a timeout invented by this module. A probe
    that cannot be ANSWERED reads as released for the same reason — the
    bootstrap is where a wedged launchctl becomes a reported failure.
    """
    limit = _monotonic() + deadline_s
    while True:
        if not _registration(target, run)[0]:
            return True
        if _monotonic() >= limit:
            return False
        _sleep(_LABEL_RELEASE_POLL_S)


def _await_registration(
    target: str, run: Callable[..., object], *, deadline_s: float = _REGISTRATION_DEADLINE_S
) -> tuple[bool, str]:
    """Wait, bounded, for launchd to resolve the label after a ``bootstrap``.

    NOT a single probe, which is what this was: the bootstrap above retries for
    six seconds precisely because launchd answers inconsistently around a load,
    so one ``print`` that has not caught up yet turns a GOOD reload into
    :func:`reload_failure`'s sentence — "… the daemon is now STOPPED; run `lop
    mobile install` to reinstall it" — about a daemon that is running, and the
    installer paths would then skip their health checks. Same backoff, much
    shorter budget: this is not waiting for a load to succeed, only for one
    that already reported success to become visible.

    ``(registered, why)``, with ``why`` carrying the last probe's answer so an
    unverifiable load reports launchd's own words rather than "not registered".
    """
    limit = _monotonic() + deadline_s
    backoff = _BOOTSTRAP_BACKOFF_S
    while True:
        registered, why = _registration(target, run)
        if registered:
            return True, ""
        if _monotonic() >= limit:
            return False, why
        _sleep(backoff)
        backoff = min(backoff * 2, _BOOTSTRAP_BACKOFF_CAP_S)


#: How long a ``kickstart`` gets to show a NEW pid before this module reports that
#: nothing came up. Short, and for the same reason :data:`_REGISTRATION_DEADLINE_S`
#: is: this waits only for a replacement launchd has ALREADY started to become
#: visible in a ``launchctl print``, not for a service to come up.
_KICKSTART_PID_DEADLINE_S = 1.5

#: The poll interval while waiting for that pid.
_KICKSTART_PID_POLL_S = 0.05


def _await_new_pid(
    *, label: str, path: Path, previous: int | None, run: Callable[..., object]
) -> int | None:
    """The pid launchd reports once it DIFFERS from ``previous``, or ``None``.

    ``previous`` may be ``None``, for a job that had NO process at all: then any
    live pid is the new one (see :func:`start_if_stopped`, the one caller that
    starts from nothing).

    THE CONFIRMATION :func:`kickstart` CANNOT GIVE (review round 1, R3). Its exit
    code says launchd ACCEPTED the request — it kills and respawns — and a daemon
    that dies immediately afterwards (a build that cannot start, a port already
    taken, a shim that cannot resolve the pointer) still answers 0. Reporting
    "restarted onto the new build" from the exit code alone would be the one kind of
    claim this module's own principle forbids in the other direction: a fact asserted
    from a probe that did not establish it (``None`` means no move; the mirror is
    "no new process means no move").

    WHAT A CHANGED PID PROVES, NOTHING MORE: that launchd has a NEW PROCESS behind
    the label. It is not evidence the process survived its first seconds (measured:
    a pid is published even for an attempt that exits instantly) and it is not
    evidence the new build was reached (that rests on the plist naming the shim, the
    case :func:`restart_if_build_moved`'s own docstring names). The caller's sentence
    is scoped to exactly this.

    Bounded and POLLED rather than a single read, for the measured reason
    :func:`_await_registration` exists: launchd takes a moment to publish the pid of
    a process it has just spawned, so one immediate ``print`` can still show the OLD
    pid — or none — for a restart that is in fact happening. The first probe is
    immediate, so the ordinary case costs one ``launchctl print``.
    """
    limit = _monotonic() + _KICKSTART_PID_DEADLINE_S
    while True:
        pid = job_pid(label=label, path=path, run=run)
        if pid is not None and pid != previous:
            return pid
        if _monotonic() >= limit:
            return None
        _sleep(_KICKSTART_PID_POLL_S)


def kickstart(*, label: str, path: Path, run: Callable[..., object]) -> bool:
    """Restart a job launchd already has LOADED, from its in-memory definition.

    THE NARROW REPAIR for a stopped-but-loaded job: the plist is correct and the
    process is not running, which is the one state a compare-then-skip has to
    keep repairing rather than walk past (the unconditional
    ``bootout``+``bootstrap`` used to fix it as a side effect of the rewrite).
    ``kickstart -k`` does not briefly unregister the label, and it is what
    ``wakes.install`` already chose for this exact case.

    TAKES THE PLIST PATH AND APPLIES :func:`is_own_plist` — see
    :func:`job_running` for the reproduction (round 1, R-1): a ``kickstart`` by
    label ALONE is the destructive half of that finding, because it acts on the
    operator's daemon from a sandbox. False means the caller must fall through
    to :func:`reload_job`, which is right for the other reason a job is not
    running: launchd has forgotten the label entirely, and only a bootstrap
    registers it — and which refuses a foreign path in its own words.
    """
    if not is_own_plist(path, label):
        return False
    result, _ = _call(run, "kickstart", "-k", f"{job_domain()}/{label}")
    return result is not None and getattr(result, "returncode", 1) == 0


def bootout_job(*, label: str, path: Path, runner: Callable[..., object]) -> bool:
    """Unregister ONE loaded job, and never bring it back.

    :func:`reload_job` owns the bootout + bootstrap PAIR for the rewrite case;
    this is the single-purpose unregister for a caller whose job must stay
    gone -- the failed-start cleanup of a session-unique owner job, where a
    bootstrap would be the exact opposite of what is wanted. Wired from the
    same primitives (``_call`` + ``_wait_for_label_release``) so there is no
    second spelling of "has launchd let go yet".

    Applies :func:`is_own_plist` exactly as :func:`kickstart` does, and for
    the same reproduced reason: from a redirected home, addressing
    ``gui/<uid>/<label>`` by label alone reaches the OPERATOR's job. False on
    a refusal, an absent job, or a launchctl refusal; never raises.
    """
    if not is_own_plist(path, label):
        return False
    target = f"{job_domain()}/{label}"
    result, _ = _call(runner, "bootout", target)
    accepted = result is not None and getattr(result, "returncode", 1) == 0
    if accepted:
        _wait_for_label_release(target, runner)
    return accepted


def reload_job(
    *,
    label: str,
    path: Path,
    runner: Callable[..., object],
) -> JobReload:
    """Reload one LaunchAgent: ``bootout``, wait for release, ``bootstrap``.

    THE ONE PLACE THIS SEQUENCE IS WRITTEN. All four installers used to open
    code it inline and all four had the same defect (measured 2026-09-17):
    ``bootout`` then ``bootstrap`` back to back fails with ``Bootstrap
    failed: 5: Input/output error`` because launchd is still tearing the old
    job down, and since the bootout has ALREADY succeeded the failure leaves
    the daemon DOWN — silently, in the paths that discarded the result. Field
    cost: the post-upgrade plist refresh rewrote the tunnel plist, failed to
    load it back, and the operator's phone showed Cloudflare Error 1033 for
    ~7 hours while the connector was simply not running.

    The shape, and why each part is here:

    1. ``bootout`` by ``<domain>/<label>``, result IGNORED — an absent job is
       the ordinary case (a first install, a hand bootout, a reboot with the
       agent removed) and must not read as a failure.
    2. Wait, bounded, until ``print <domain>/<label>`` stops resolving, rather
       than assuming bootout is instantaneous. Addressed by domain and label,
       never by plist path: the path form answers a different question.
    3. ``bootstrap`` with bounded retries and backoff until a deadline, so the
       transient EIO above ends the attempt only when it is real.
    4. Verify the job is registered — re-probed on the same backoff, because
       a single probe reports a slow-but-successful load as a failure — and
       return launchd's own stderr either way so a failure can be reported as
       :func:`reload_failure`'s sentence naming the recovery.

    NOTHING IN THIS SEQUENCE RAISES. Every call goes through :func:`_call`, so
    a ``launchctl`` that stops answering — the case where the bootout has
    already landed — returns this function's failure with launchd's reason and
    the recovery command, rather than a traceback out of an installer that has
    just taken a daemon down.

    Scope, so the docstring is not read as more than it says: the ``bootout`` +
    ``bootstrap`` PAIR is written once, here. A caller that only needs "load
    this if it is absent" still issues a bare ``bootstrap`` after its own
    ``print`` (``mobile.service_action``, ``browser.action``); that is safe for
    its case because the plist has not changed and a failure is reported, but
    ``print`` is NOT a "launchd has let go" signal (measured: it kept
    resolving for 2.6 s into a teardown), so a reload after a REWRITE must come
    through here.

    ``bootout`` + ``bootstrap`` rather than ``kickstart -k`` because the
    callers reload after REWRITING the plist: a kickstart restarts the job
    from launchd's in-memory definition and keeps running the old argv (see the
    module docstring's measurement). Kickstart repairs for the stopped-job
    case, where the plist is already correct, are deliberate and stay.

    Refuses before touching launchd unless ``path`` is the plist the real
    passwd home produces for ``label`` (:func:`is_own_plist`): a redirected
    ``HOME`` would otherwise reload a REAL unit from a sandbox. This is a
    precondition rather than a convenience, so a caller that forgot the guard
    cannot reach launchd through this function. A host whose passwd entry
    cannot be read at all gets its OWN answer, because that is a broken host
    rather than a sandbox and an installer declining on it must say which of
    the two it hit.

    ``runner`` is REQUIRED and is the caller's own ``launchctl`` helper. Each
    installer owns its subprocess call, its per-call timeout (15 s in
    ``mobile``/``browser``/``wakes``, 20 s in ``tunnels``) and therefore its
    test seam — see the budget note on ``_BOOTSTRAP_DEADLINE_S`` for why that
    per-call bound is the one thing this function cannot size. There is
    deliberately no default: a second ``launchctl`` invocation with a second
    timeout inside this module would be a second budget that nothing checks.
    """
    if real_home() is None:
        return JobReload(
            label=label,
            outcome="not-addressable",
            detail=_no_real_home_detail(path, label),
        )
    if not is_own_plist(path, label):
        return JobReload(
            label=label,
            outcome="not-addressable",
            detail=f"{path} is not the LaunchAgent the real home owns for {label}",
        )
    try:
        domain = job_domain()
    except JobDomainUnavailable as exc:
        # Belt, because this function's contract is "nothing in this sequence
        # raises" and the bootout has not happened yet only by accident of
        # ordering: the real_home() guard above already refuses on a platform
        # without os.getuid, and a future reorder must not turn that into a
        # traceback out of an installer.
        return JobReload(label=label, outcome="not-addressable", detail=str(exc))
    target = f"{domain}/{label}"

    # 1. Tolerate an absent job: `launchctl bootout` on one exits non-zero, and
    # that is not a failure to report. A call that is not ANSWERED is not fatal
    # here either — the bootstrap below is what turns a wedged launchctl into a
    # reported failure, with launchd's words and the recovery command.
    _, bootout_reason = _call(runner, "bootout", target)
    if bootout_reason:
        logger.debug("launchctl bootout of %s did not answer: %s", target, bootout_reason)
    # 2. Wait for launchd to let go of the label (bounded; not fatal if not).
    _wait_for_label_release(target, runner)

    # 3. Bootstrap until the deadline. Every attempt is retried, not only one
    # that looks transient: launchd's messages vary by version, and a deadline
    # is a bound this module can defend where a message match is a guess. The
    # cost of being wrong is 6 s on a permanently broken plist, in exchange for
    # never again reading a teardown race as a finished reload.
    limit = _monotonic() + _BOOTSTRAP_DEADLINE_S
    backoff = _BOOTSTRAP_BACKOFF_S
    attempts = 0
    while True:
        attempts += 1
        result, why = _call(runner, "bootstrap", domain, str(path))
        if result is not None and getattr(result, "returncode", 1) == 0:
            break
        failure = why or _launchctl_message(result)
        if _monotonic() >= limit:
            return JobReload(
                label=label,
                outcome="failed",
                detail=f"bootstrap failed after {attempts} attempts: {failure}",
                attempts=attempts,
            )
        logger.debug("launchctl bootstrap of %s failed (%s); retrying", target, failure)
        _sleep(backoff)
        backoff = min(backoff * 2, _BOOTSTRAP_BACKOFF_CAP_S)

    # 4. A zero exit is launchd's claim, not evidence: `bootstrap` has been
    # observed to return 0 for a job it then does not resolve. The caller
    # claims success to the operator, so the claim is checked — and re-checked,
    # because one probe that has not caught up is not evidence either.
    registered, unverified = _await_registration(target, runner)
    if not registered:
        return JobReload(
            label=label,
            outcome="failed",
            detail=(
                f"bootstrap reported success but {target} is not registered"
                f" ({unverified or 'no answer from launchctl'})"
            ),
            attempts=attempts,
        )
    return JobReload(label=label, outcome="reloaded", attempts=attempts)


def recorded_install_prefix(data: object) -> Path | None:
    """The install prefix the plist's interpreter lives in, or ``None``.

    Reads the interpreter path from either plist shape: the branded ``Program``
    (``<prefix>/bin/Local Operator``) or, on a plist written before that key
    existed, ``ProgramArguments[0]`` when it is a path rather than a label.
    Used to answer "is this the SAME installation?" — see
    :func:`update.daemons_refresh_command`, where the repair may change how a
    daemon is NAMED but must never change WHICH INSTALL it runs.

    ``None`` means "cannot tell", which callers must treat as no objection: a
    plist this code cannot read is not evidence of a different install.
    """
    if not isinstance(data, dict):
        return None
    program = data.get("Program")
    candidates: list[str] = []
    if isinstance(program, str):
        candidates.append(program)
    argv = data.get("ProgramArguments")
    if isinstance(argv, list) and argv and isinstance(argv[0], str):
        candidates.append(argv[0])
    for candidate in candidates:
        if not candidate.startswith("/"):
            # A label, not a path: the branded shape carries the image in
            # ``Program``, and anything else here is not a candidate prefix.
            continue
        prefix = Path(candidate).parent.parent
        return prefix
    return None


def real_home() -> Path | None:
    """The uid's passwd home, or ``None`` when it cannot be read.

    NOT ``Path.home()``, and that difference is the whole guard: ``Path.home()``
    reads ``$HOME``, so an isolated run would compare its own redirected home
    against itself and conclude it is the real one.

    ``None`` is also the answer on a platform with no ``pwd`` at all. That is
    not hypothetical bookkeeping: the ``import pwd`` used to sit OUTSIDE the
    ``try``, so on Windows this raised ``ModuleNotFoundError`` — out of the one
    function whose answer decides whether launchd is addressed at all — and
    ``os.getuid`` would have raised ``AttributeError`` immediately after.
    """
    try:
        import pwd

        return Path(pwd.getpwuid(os.getuid()).pw_dir).resolve()
    except (ImportError, KeyError, OSError, AttributeError):
        # ImportError: no pwd module.                            (Windows)
        # AttributeError: a pwd module without os.getuid.        (theoretical)
        # KeyError/OSError: no passwd entry for this uid.        (broken host)
        return None


def is_own_plist(path: Path, label: str) -> bool:
    """Whether ``launchctl``'s answer about ``path`` would be about THIS run.

    True only when ``path`` is the plist path the real passwd home produces for
    ``label``. A redirected ``HOME`` therefore refuses: the file half of an
    installer stays fully testable, while the half that reaches outside the
    process declines to run. Unreadable passwd entry degrades to False, which
    is the safe direction — the cost of a wrongly-skipped repair is a stale
    plist; the cost of a wrongly-executed one is the operator's live daemon.
    """
    home = real_home()
    if home is None:
        return False
    try:
        expected = (home.joinpath(*_PLIST_DIR) / f"{label}.plist").resolve()
        return Path(path).resolve() == expected
    except (OSError, ValueError):
        return False


class JobNotOurs(ValueError):
    """A verb refused because the job it addresses belongs to another run.

    A ``ValueError``, because every caller that already catches that keeps
    working — a refusal is not a new failure mode for them — and a TYPE OF ITS
    OWN, because one caller has to tell two very different things apart (review
    round 3, QA Q-2): `lop tunnel stop` reads a ``ValueError`` from
    ``install.action("stop")`` as "there is no supervised job, the connector is
    running in the foreground" and prints "Stop requested …". That is right for
    the foreground case and a false success for a refusal, where nothing was
    called at all. Raised only through :func:`not_our_job_error`'s sentence, so
    the message a user reads stays one spelling.
    """


def not_our_job_error(path: Path, label: str) -> str:
    """Why a verb refused to address a job this run does not own.

    ONE SPELLING, the way :func:`reload_failure` is one spelling for the
    reload's failure: the identity test now guards four installers AND their
    operator verbs, and a refusal each site worded for itself would drift into
    as many accounts of one rule (review round 2, R-8).

    Names the path and the label together, because the whole failure is that
    they disagree: the label is a fixed module constant in ``mobile``/``tunnel``
    while the path moves with ``$HOME``, so a redirected home addresses
    ``gui/<uid>/<label>`` and reaches the OPERATOR's daemon.

    :func:`reload_job`'s ``JobReload.detail`` keeps the bare identity sentence
    (``is_own_plist``'s own wording) because that is the outcome record rather
    than a refusal printed to an operator.
    """
    return (
        f"{path} is not the LaunchAgent the real home owns for {label}; "
        "not addressing launchd from a redirected home"
    )


def unknown_identity_error(path: Path, label: str) -> str:
    """Why a verb cannot tell WHETHER ``path`` is this run's own LaunchAgent.

    The public spelling of :func:`_no_real_home_detail`, for the sites that report
    a message instead of raising. It has to say "cannot read the passwd entry",
    not "this is a redirected home": an operator on a broken host would otherwise
    go looking for a sandbox that does not exist (the doctrine
    ``_no_real_home_detail`` already states).
    """
    return _no_real_home_detail(path, label)


class IdentityUnverifiable(ValueError):
    """A verb refused because it cannot TELL whether the job is this run's.

    The third answer, and not the same case as :class:`JobNotOurs`: there the
    answer is known and is "not ours", while here the host cannot answer at all —
    :func:`is_own_plist` degrades to False when the passwd entry is unreadable.
    A caller that reads "not ours" as "nothing of the operator's is at stake"
    would unlink the REAL plist on such a host without booting its job out
    (review round 4). The conservative direction for a destructive verb is to
    decline and say which of the two cases it hit.
    """


def require_own_plist(path: Path, label: str) -> None:
    """Raise unless ``path`` is the plist the real passwd home owns for ``label``.

    ONE ENTRY POINT for the raising sites (``tunnels``' verbs), so the three-way
    answer — ours, not ours, cannot tell — cannot be collapsed by a site that
    remembers only two of them. The arms that return a message instead of raising
    (``mobile``, ``browser_bridge``) read :func:`not_our_job_error` and
    :func:`unknown_identity_error` themselves.
    """
    if real_home() is None:
        raise IdentityUnverifiable(unknown_identity_error(path, label))
    if not is_own_plist(path, label):
        raise JobNotOurs(not_our_job_error(path, label))


def config_lives_in_real_home(config_dir: Path) -> bool:
    """Whether a unit supervising ``config_dir`` would outlive this process.

    CONTAINMENT here, not the identity test :func:`is_own_plist` uses, and the
    difference is deliberate: the config dir is an ordinary path the user may
    legitimately place anywhere under their home, so only dirs OUTSIDE it are
    the sandbox shape (``/tmp``, a throwaway home). A unit pointed at one of
    those is a live launchd job watching a store that is deleted when the
    sandbox ends.

    NOT SUFFICIENT ON ITS OWN for the SHARED label — see
    :func:`shared_label_refusal`. A store under the real home but not the
    default one passes this test and still must not be handed the shared unit.
    """
    home = real_home()
    if home is None:
        return False
    try:
        return Path(config_dir).resolve().is_relative_to(home)
    except (OSError, ValueError):
        return False


def default_config_root() -> Path | None:
    """The config root the SHARED supervised label serves, or ``None``.

    The real passwd home, not ``$HOME``: this answers "which store does the
    user's one live supervisor watch", and an isolated run must never mistake
    its own redirected home for the operator's (see :func:`real_home`).
    """
    home = real_home()
    if home is None:
        return None
    # Function-local, like every other ``paths`` import in this module: launchd
    # is loaded by the CLI's cheapest paths, and this module's contract is
    # stdlib-at-import.
    from local_operator.paths import DEFAULT_CONFIG_DIRNAME

    return home / DEFAULT_CONFIG_DIRNAME


def shared_label_refusal(config_dir: Path) -> str | None:
    """Why the SHARED supervised label must not serve ``config_dir``, or ``None``.

    ONE unit per user (``com.local-operator.wakes``, the systemd unit, the
    Windows task), so exactly one config root can be the store it watches: the
    real user's DEFAULT one. Every other root — a sandbox, a worktree fixture,
    a QA scratch dir, an alternate store — must be refused rather than
    repointed, because the label is shared: installing for it hijacks whatever
    the operator already had running.

    WHY CONTAINMENT WAS NOT ENOUGH (the incident this exists for, 2026-10-08).
    :func:`config_lives_in_real_home` refuses a store OUTSIDE the real home, and
    that caught the earlier sandbox escapes. It does not catch a scratch store
    INSIDE it — ``~/local-operator-worktrees/qa-x/config`` is under the home, so
    containment passed, the desktop-managed backend (real ``$HOME``, the QA
    run's ``LOCAL_OPERATOR_CONFIG_DIR``) wrote the operator's own
    ``~/Library/LaunchAgents`` plist pointed at the throwaway store, and
    launchd was bootstrapped into the REAL ``gui/<uid>`` domain. The operator's
    live supervisor then served a config dir that was deleted minutes later,
    until another session re-pointed it by hand. Two independent facts had to
    hold for that, and the fix tests BOTH: the store must be the default one,
    and the unit path must live under the same home as that store.

    ANSWER SHAPE: a sentence to log and to return as an ``InstallOutcome``
    reason, or ``None`` when this process may act. Never raises: a caller that
    cannot read the home must decline, not crash the persist that called it.
    """
    try:
        expected = default_config_root()
        if expected is None:
            return (
                "the real user's home cannot be verified on this host; "
                "the shared unit is left alone"
            )
        try:
            root = Path(config_dir).resolve()
        except (OSError, ValueError):
            return f"the config dir {config_dir} cannot be resolved; the shared unit is left alone"
        expected = expected.resolve()
        if root != expected:
            return (
                f"the config dir {root} is not the default one the shared unit serves "
                f"({expected}); not repointing the shared unit at it — wakes for a store "
                "other than the default fire only while a session is open"
            )
        if not Path.home().resolve().is_relative_to(expected.parent):
            # A redirected $HOME with the REAL default config root: the unit file
            # this process would write is the sandbox's, while the bootstrap
            # would reach the operator's live domain and load it there — a unit
            # pointing at a plist that vanishes with the sandbox.
            return (
                f"this process's home ({Path.home()}) is not the real one ({expected.parent}); "
                "the shared unit is left alone"
            )
        return None
    except Exception:  # noqa: BLE001 — a guard that cannot read its facts declines
        logger.debug("shared-label guard could not read its facts", exc_info=True)
        return "the shared unit's ownership could not be verified; leaving it alone"


def plist_path_for(label: str) -> Path:
    """The plist path launchd would read for ``label`` under THIS process's home.

    ``Path.home()``, so an isolated run writes into its own home rather than the
    operator's — which is how the writers themselves can be exercised without
    touching the real ``~/Library/LaunchAgents`` (the guard is what decides
    WHETHER to write; this function decides WHERE).
    """
    return Path.home() / "Library" / "LaunchAgents" / f"{label}.plist"


def load(path: Path) -> dict[str, object] | None:
    """The parsed plist, or ``None`` for absent/corrupt/unreadable.

    One answer for all three on purpose: every caller wants "can I read what is
    there?", and an unreadable plist is a stale one.
    """
    try:
        parsed = plistlib.loads(Path(path).read_bytes())
    except Exception:  # noqa: BLE001 — a corrupt plist is "no evidence", not a crash
        return None
    return parsed if isinstance(parsed, dict) else None


def arg_value(plist: dict[str, object] | None, flag: str) -> str | None:
    """The value following ``flag`` in ``ProgramArguments``, if present.

    Reads argv for its ARGUMENTS, not for an interpreter: the plist's element 0
    is a label in the current shape and an interpreter path in the pre-branding
    one, which is exactly why nothing may parse it positionally (see
    ``procname.launchd_job``). ``--flag=value`` is accepted as well as
    ``--flag value``.
    """
    if not plist:
        return None
    argv = plist.get("ProgramArguments")
    if not isinstance(argv, list):
        return None
    for index, item in enumerate(argv):
        if not isinstance(item, str):
            continue
        if item == flag:
            following = argv[index + 1] if index + 1 < len(argv) else None
            return following if isinstance(following, str) else None
        if item.startswith(f"{flag}="):
            return item.partition("=")[2] or None
    return None


def int_arg(plist: dict[str, object] | None, flag: str, default: int) -> int:
    """``arg_value`` as an int, falling back to ``default``.

    A repair must never CHANGE a setting: a daemon installed on a non-default
    port is repaired on THAT port, which is only knowable from the plist being
    replaced. Anything unparseable keeps the default rather than inventing one.
    """
    raw = arg_value(plist, flag)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def config_dir_from_plist(plist: dict[str, object] | None) -> Path | None:
    """The config dir a plist's own ``EnvironmentVariables`` record, if any.

    Read from the file being repaired rather than from this process's ambient
    environment: the repair's job is to bring a unit up to date IN PLACE, not to
    migrate it to whatever store happens to be current here.
    """
    from local_operator.paths import CONFIG_DIR_ENV

    if not plist:
        return None
    environment = plist.get("EnvironmentVariables")
    if not isinstance(environment, dict):
        return None
    value = environment.get(CONFIG_DIR_ENV)
    return Path(value) if isinstance(value, str) and value else None


def rewrite_if_stale(*, name: str, path: Path, rendered: dict[str, object]) -> PlistRefresh:
    """Rewrite ``path`` when it does not already say what ``rendered`` says.

    The caller has ALREADY established that it may act on this path
    (:func:`is_own_plist`) and that the store it names is durable
    (:func:`config_lives_in_real_home`); this function only compares content and
    writes. It never restarts anything — the per-daemon module owns that,
    because the restart command differs per unit.

    Never raises: writing is done in the caller's try/except too, but a
    permission error on ``~/Library/LaunchAgents`` must not escape from here
    either, since the only caller that matters is an upgrade that has already
    succeeded.
    """
    if not path.exists():
        return PlistRefresh(name=name, kind="not-installed")
    current = load(path)
    if current == rendered:
        return PlistRefresh(name=name, kind="current")
    try:
        # ``write_bytes`` over an existing file keeps its mode, which is the
        # mode the installer that wrote it chose (0600 for the tunnel plist).
        # Nothing here chmods: a repair must not change permissions it was not
        # asked about.
        path.write_bytes(plistlib.dumps(rendered))
    except Exception as exc:  # noqa: BLE001 — a stale plist is not a failure
        logger.debug("could not rewrite %s", path, exc_info=True)
        return PlistRefresh(name=name, kind="failed", detail=f"could not rewrite {path}: {exc}")
    return PlistRefresh(name=name, kind="repaired")


def restart_if_build_moved(
    *,
    name: str,
    label: str,
    path: Path,
    recovery: str,
    run: Callable[..., object],
    consequence: str = "",
) -> PlistRefresh:
    """THE SECOND STALENESS QUESTION: is the RUNNING daemon's build current?

    WHY THIS EXISTS, measured rather than argued. A supervised unit names the
    STABLE shim (``~/.local/share/lop/bin/python3``), and the shim resolves
    ``current`` ONCE, at exec (the shim is :data:`local_operator.update._DAEMON_SHIM`,
    written verbatim). So under the generation layout the rendered plist is
    byte-identical across builds — ``Program`` is the shim, and
    ``ProgramArguments`` carries a role label and a module name and nothing else —
    which means ``rewrite_if_stale`` answers "current" for every generation at once,
    and a daemon that is already running stays on the generation it started with
    while the pointer moves a dozen times. Live on the operator's machine
    2026-09-24: the four supervised daemons' own launchd pids, with ``current``
    naming ``20260924T103058Z-509c7450dbf6`` (each line's module argv is elided for
    width; the home is elided to ``~``):

    .. code-block:: text

        59435   tunnel            …/generations/20260924T103058Z-509c7450dbf6/…
        60913   mobile            …/generations/20260924T103058Z-509c7450dbf6/…
        64865   wakes supervisor  …/generations/20260922T082114Z-aba13b8246fb/…
        67449   browser bridge    …/generations/20260923T114635Z-bfe5f78fbcf4/…

    (each line continues ``/tools/local-operator/bin/Local Operator -m <module>``,
    elided for width). Two daemons on the current generation and two two-and-three
    generations behind, with FOUR BYTE-IDENTICAL PLISTS. The consequence is why this
    was found at all: a released fix (PR #1509, v0.62.22) could not reach the tunnel
    connector until an explicit ``lop tunnel restart`` moved pid 1206 to pid 59435 —
    and the generation pid 1206 had been serving was by then PRUNED, so that
    connector had been importing from a deleted tree for three days.

    THE IMAGE'S FULL SHAPE MATTERS TO A READER, because two paths in this layout look
    plausible and only one is real: the generation's branded image is
    ``<gen>/tools/local-operator/bin/Local Operator`` (what the shim prefers and what
    ``ps`` shows), with that directory's ``python3`` as the shim's fallback. There is
    no ``<gen>/bin/Local Operator``.

    WHAT IT ASKS. The pid launchd holds (:func:`job_pid`), then that process's own
    argv (:func:`local_operator.update.stale_generation_of_process`), and it acts
    only when the generation named there is provably not ``current``. The argv is the
    READING and not a proxy for it: ``ps -o args`` names the generation the process
    was exec'd from, on the same axis the shim resolves, so the answer is the build
    in memory rather than an inference from timestamps.

    WHAT IT DOES NOT ACT ON — three shapes, all silent, all decisions rather than
    omissions:

    * **No generation layout** (no pointer, or a pointer this process cannot read).
      The question does not exist on a machine without the layout — a pip/pipx
      install, or a host before its first migration — so this declines BEFORE
      touching ``launchctl`` at all. Asked first because it is one ``readlink``, and
      because a machine that cannot have this problem should not pay for the repair.
    * **No live pid.** A stopped daemon has no build to compare, and the repair for a
      stopped-but-loaded job is the installers' own ``kickstart`` path
      (:func:`kickstart`), not this one. (On the refresh path the tunnel's arm for
      it is :func:`start_if_stopped`, wired in
      ``tunnels/install.refresh_plist_if_stale``.)
    * **A live pid whose build is current, or whose build cannot be established.**
      Two different facts with the same consequence, and the direction is chosen: a
      missed reload leaves a daemon where it is, while a reload reasoned from a
      failed probe interrupts a working one — for the tunnel connector, seconds of
      remote access.

    WHY A ``kickstart`` AND NOT :func:`reload_job`. The rule the module docstring
    states — ``bootout`` + ``bootstrap`` after a REWRITE, because a kickstart
    restarts from launchd's in-memory definition and would keep the old argv — is
    about a plist that CHANGED. Here nothing changed: the plist on disk is exactly
    what this build would render, and the in-memory definition is precisely what
    wants re-executing, because it names the shim, which resolves ``current``
    afresh. (A daemon started through the branded image directly, with no shim,
    shows its role label in argv instead of a generation and is therefore never
    touched here — correct: on such a machine the plist path is the one that
    repairs it.) A kickstart is also the NARROWER repair of the two — it never
    unregisters the label, so the job is not briefly absent for anything watching
    the same launchd domain.

    NO LOOP IS POSSIBLE, which is worth being explicit about because this acts on a
    RUNNING process: at most ONE kick per daemon per invocation. A daemon that fails
    to come up has no live pid when the next upgrade asks, so nothing is kicked
    again; a refused kickstart is reported (:func:`build_move_failure`) and never
    retried here; and the one shape that could ask again — a daemon that comes back
    on the old build anyway, i.e. a shim that did not resolve ``current`` — asks
    once per upgrade, which is a report, not a cycle. The confirmation below
    (:func:`_await_new_pid`) does not change that: it is a second READ of the same
    answer, never a second kick.

    WHAT "THE BUILD MOVED" REALLY MEANS, stated precisely because the obvious
    reading is wrong (review round 1, R2): the comparison is between generation
    NAMES, so this fires when the daemon is not on the generation ``current`` names,
    which is NOT the same as "the code changed". Two generations can carry the
    identical build — measured on the operator's machine on this very date,
    ``generations/20260923T033831Z-71e3e49a315a`` and
    ``generations/20260924T102951Z-71e3e49a315a`` both record ``.lop-source``
    ``71e3e49a315a…`` and ``local_operator-0.62.8`` — so re-installing the SAME
    commit into a new generation moves every daemon, the tunnel included, with no
    code change behind it.

    THAT IS THE CONTRACT, deliberately, and the alternative was rejected knowingly.
    The question this repair answers is "is the daemon on the generation ``current``
    names?", because that is the state the incident needed and the only one that also
    clears the pruned-tree exposure: a daemon can outlive the generation it started
    from, and pid 1206 in the incident had been importing from a DELETED tree for
    three days. A comparison by build stamp (``.lop-source``, or the installed
    version) answers a narrower question and answers it WRONGLY in two live shapes:
    it cannot read a generation that carries no source ref at all (a tree installed
    from a wheel), and it would decline to move such a daemon even though a released
    fix is sitting in ``current`` — the original defect, kept for the machines that
    can only be repaired this way. What the name comparison costs is one reload per
    daemon per POINTER MOVE rather than per build change; what the build comparison
    costs is a machine where the repair silently cannot fire. The narrower rule is
    the one for a repair that must not guess, and a same-build re-install onto a new
    generation is still a move onto a tree that will outlive the old one.

    The addressability guard has already run inside :func:`job_pid`, so a ``False``
    from :func:`kickstart` here is launchd refusing the restart rather than this run
    having no business touching the job. ``consequence`` is the per-daemon notice
    clause (:class:`PlistRefresh`); it rides onto the ``restarted`` outcome only, so a
    move that could not be confirmed never prints it.
    """
    # Function-local, this module's habit for the one edge it has into `update`
    # (see `procname.supervised_image`): `update` imports `launchd` at module level,
    # and this module is on the installers' startup path while `update` is not.
    from local_operator import update

    if update.current_generation() is None:
        return PlistRefresh(name=name, kind="current")
    pid = job_pid(label=label, path=path, run=run)
    if pid is None:
        return PlistRefresh(name=name, kind="current")
    stale = update.stale_generation_of_process(pid)
    if stale is None:
        return PlistRefresh(name=name, kind="current")
    if not kickstart(label=label, path=path, run=run):
        return build_move_failure(
            name,
            recovery,
            stale,
            why="launchctl would not restart it",
        )
    if _await_new_pid(label=label, path=path, previous=pid, run=run) is None:
        # THE RESTART WAS ACCEPTED AND NOTHING CAME UP. The exit code is not evidence
        # (R3): reporting this as a move would announce a daemon that is not there.
        #
        # WHAT THIS CONFIRMATION DOES AND DOES NOT PROVE (QA round 2, Q5). A pid that
        # changed proves a NEW PROCESS is behind the label; it does not prove the
        # process survived (launchd publishes a pid even for an attempt that dies
        # instantly, measured) and it does not prove the new BUILD was reached — that
        # half rests on the plist naming the shim, which is why the summary claims
        # "restarted" and never "healthy". The bound is in the sentence because it is
        # a claim about the world made at a deadline: a launchd slower than it has a
        # running daemon and an operator told otherwise.
        return build_move_failure(
            name,
            recovery,
            stale,
            why=(
                "the restart it accepted did not report a new process within "
                f"{_KICKSTART_PID_DEADLINE_S:g} s"
            ),
        )
    return PlistRefresh(name=name, kind="restarted", detail=stale.name, consequence=consequence)


InstallBuildKind = Literal["current", "restarted", "restarted-unconfirmed", "failed", "unconfirmed"]


@dataclass(frozen=True)
class InstallBuildCheck:
    """What an installer's "already current and serving" branch found about the BUILD.

    ``current`` — the running pid's generation was read and IS ``current``: the
    install's existing "already current" line is true and stands alone.
    ``restarted`` — proven stale, kicked, and a new pid came up; ``generation``
    names the build it was still running. ``restarted-unconfirmed`` — the build
    could not be read and the caller chose to restart rather than guess.
    ``failed`` — a restart was needed and launchd refused it or nothing came back.
    ``unconfirmed`` — the build could not be read and the caller chose NOT to
    restart: the line says so and names ``recovery`` instead of claiming current.
    """

    kind: InstallBuildKind
    recovery: str
    generation: str = ""

    def step(self) -> str:
        """The install step line for this outcome, or ``""`` for ``current``.

        Keyed copy (AGENTS.md "Internationalization is mandatory"); imported
        here rather than at module top because this module sits on every
        installer's startup path and only a non-current outcome needs it.
        """
        if self.kind == "current":
            return ""
        from local_operator.i18n.keys import cli_daemon_build as _k
        from local_operator.i18n.text import tr

        t = tr("cli.daemon_build")
        if self.kind == "restarted":
            return t(_k.install_restarted(generation=self.generation))
        if self.kind == "restarted-unconfirmed":
            return t(_k.install_restarted_unconfirmed())
        if self.kind == "failed":
            return t(_k.install_restart_failed(command=self.recovery))
        return t(_k.install_unconfirmed(command=self.recovery))


def check_running_build_on_install(
    *,
    label: str,
    path: Path,
    pid: int | None,
    recovery: str,
    run: Callable[..., object],
    restart_when_unproven: bool,
) -> InstallBuildCheck:
    """Ask the RUNNING daemon's build before an installer says "already current".

    WHY THIS EXISTS (field finding, 2026-11-18): after upgrading 0.96.5 →
    0.106.7, ``lop mobile install`` and ``lop tunnel install`` both answered
    "LaunchAgent already current" and left processes started days earlier
    serving the OLD code; only ``lop mobile restart`` / ``lop tunnel restart``
    picked up the new build. The plist under the generation layout names the
    stable shim, so it is byte-identical across builds (see
    :func:`restart_if_build_moved`) — "the plist is current and the daemon
    answers" says nothing about which build is answering. The update path has
    its own movers; an explicit install must not be the one command that keeps
    old code running while claiming everything is current.

    ``pid`` is the launchd pid the caller already read (:func:`job_pid`), so
    the liveness check and this one cost one ``launchctl print`` between them.

    THE TRI-STATE, read as :func:`local_operator.update.generation_staleness_of_process`
    documents it: ``False`` (both sides read, they match) is the only answer that
    leaves the daemon alone silently; ``True`` always restarts; ``None`` (a pip/uv
    in-place install with no generation layout, an argv without a generation, a
    pointer mid-rename) restarts only when the caller says that daemon can take
    an unrequested bounce (``restart_when_unproven``) — otherwise the outcome is
    ``unconfirmed`` and the step names the restart command, never "current".

    At most ONE kick, confirmed by a NEW pid (:func:`_await_new_pid`) exactly as
    :func:`restart_if_build_moved` confirms its own; never raises.
    """
    from local_operator import update

    # The repair's two-state reader first, so a proven move always carries the
    # generation it names; only when it declines is the surface's tri-state
    # asked to tell "proven current" from "could not tell". A True there (a
    # pointer that moved between the two reads) is treated as unproven.
    stale = update.stale_generation_of_process(pid) if pid is not None else None
    if stale is None:
        verdict = update.generation_staleness_of_process(pid) if pid is not None else None
        if verdict is False:
            return InstallBuildCheck(kind="current", recovery=recovery)
        if not restart_when_unproven:
            return InstallBuildCheck(kind="unconfirmed", recovery=recovery)
    # ``pid is None`` lands here on purpose: no pid means no build could be
    # read, which is "unproven", so a ``restart_when_unproven`` caller kicks.
    if not kickstart(label=label, path=path, run=run):
        return InstallBuildCheck(kind="failed", recovery=recovery)
    if _await_new_pid(label=label, path=path, previous=pid, run=run) is None:
        return InstallBuildCheck(kind="failed", recovery=recovery)
    if stale is not None:
        return InstallBuildCheck(kind="restarted", recovery=recovery, generation=stale.name)
    return InstallBuildCheck(kind="restarted-unconfirmed", recovery=recovery)


def start_if_stopped(
    *,
    name: str,
    label: str,
    path: Path,
    recovery: str,
    run: Callable[..., object],
    consequence: str = "",
    may_start: Callable[[], bool] | None = None,
) -> PlistRefresh | None:
    """Start a job launchd has LOADED but is not running — the stranded state.

    THE THIRD STATE ON THE REFRESH PATH, and until this arm existed nobody's: a
    daemon that exited CLEANLY is loaded-but-stopped, ``KeepAlive{SuccessfulExit:
    false}`` deliberately does not retry it, and BOTH questions this module
    already had decline for it in their own words — a rewrite cannot see it (the
    plist is content-identical), and :func:`restart_if_build_moved` declines
    before posting its probe ("a stopped daemon has no build to compare", its
    docstring naming the repair as "the installers' own ``kickstart`` path" — a
    path no caller on this refresh ever took).

    MEASURED, 2026-09-27, and why this exists: the Radient tunnel connector was
    found loaded and stopped at 14:47, ~12 hours down, with no park record and
    ``config.stopped: false``; five ``lop update`` installs in the window had
    each walked this refresh and printed nothing for it. ``lop tunnel install``
    brought it back instantly — its ``install()`` has always had the kickstart
    arm for a dead job — and that arm was simply unreachable from the refresh.

    WHAT IT ASKS, and what it does NOT touch, all silent (``None``):

    * **no generation layout** — the same first question, and the same
      ``readlink``, that :func:`restart_if_build_moved` opens with: this arm is
      part of that refresh's contract, not a second one. On a machine the
      layout has not reached, a stopped job is the installers' to repair and
      this walks on without consulting ``launchd`` at all.
    * **a plist this run does not own** (:func:`is_own_plist`) — the guard that
      keeps a sandboxed run (a test, a review worktree) away from the
      operator's real session; asked before any ``launchctl`` call.
    * **a label launchd does not have, or a runner that does not answer** — a
      job that was booted out entirely wants a ``bootstrap`` (the installers'
      reload), not a kickstart, and an unanswerable ``launchctl`` is a reading
      every other question here also declines on.
    * **a job that IS running** — :func:`restart_if_build_moved` owns that
      state, and starting a live job is not a repair.

    A LOADED LABEL WITH NO PID IS THE ONE STATE IT OWNS. One ``launchctl
    print`` answers both halves — exit 0 means the label is registered; the
    absence of the ``pid =`` line (:func:`_pid_from_print`) means no process is
    behind it — and the repair is :func:`kickstart`, the same choice
    ``wakes.install`` makes for a stopped supervisor and the tunnel's own
    ``install()`` makes for a dead job.

    ``may_start`` IS THE CALLER'S GATE, consulted only once the stopped state is
    established, because the policy it carries cannot be read off the system:
    the tunnel passes one that refuses a PARK (a person owns that —
    ``rearm_if_parked`` starts it when the login is fixed) and a deliberate
    ``config.stopped`` (starting would restore remote access against the
    operator's own decision). A refusal is the ``left-stopped`` outcome and
    prints nothing: neither state is news to the person who chose it.

    CONFIRMATION AND FAILURE follow the sibling repair's terms exactly. A
    changed pid is the only evidence a start happened — ``launchctl`` exits 0 for
    an attempt that dies instantly (see :func:`_await_new_pid`, whose
    ``previous`` is ``None`` here: there was no process to differ from) — and
    either failure shape is reported through :func:`revive_failure`, which names
    this daemon's installer. NOTHING THIS FUNCTION DECIDES RAISES, and every
    answer is an outcome, never an exception — the upgrade it is part of has
    already succeeded. ``may_start`` is the one call that is not this function's
    own, and it deliberately runs outside that guard: the refresh sites already
    wrap the repair, so a raise from the caller's code surfaces as a reported
    failure, where swallowing it here would answer ``left-stopped`` for a gate
    that never spoke. ONE kick: a revival that lands is running the next time
    this asks, and a revival that does not is reported rather than retried.

    WHY A SEPARATE FUNCTION rather than a branch inside
    :func:`restart_if_build_moved`: that repair stays policy-free (it is shared
    by all four daemons, and only one of them has a stop somebody can
    deliberately ask for), and the stopped case is a DIFFERENT question with a
    different answer line — so reverting or widening it here is a one-site
    decision instead of a new arm inside a function three other daemons call.
    """
    # Function-local, this module's habit for the one edge it has into `update`
    # (`update` imports `launchd` at module level; see `procname.supervised_image`).
    from local_operator import update

    if update.current_generation() is None:
        return None
    if not is_own_plist(path, label):
        return None
    result, _why = _call(run, "print", f"{job_domain()}/{label}")
    if result is None or getattr(result, "returncode", 1) != 0:
        # Not registered at all (or not answerable): this arm owns a job launchd
        # HAS and is not running — a booted-out label wants the installers'
        # reload, not a kickstart. See the docstring's declining list.
        return None
    if _pid_from_print(_text(getattr(result, "stdout", ""))) is not None:
        return None
    if may_start is not None and not may_start():
        return PlistRefresh(name=name, kind="left-stopped")
    if not kickstart(label=label, path=path, run=run):
        return revive_failure(name, recovery, why="launchctl would not restart it")
    if _await_new_pid(label=label, path=path, previous=None, run=run) is None:
        return revive_failure(
            name,
            recovery,
            why=(
                "the restart it accepted did not report a new process within "
                f"{_KICKSTART_PID_DEADLINE_S:g} s"
            ),
        )
    return PlistRefresh(name=name, kind="revived", consequence=consequence)
