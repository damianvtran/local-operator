"""Session directory liveness: who owns a session directory right now.

THIS MODULE NEVER DELETES ANYTHING. It used to. Three generations of
"safe" automatic cleanup lived here — age/count/byte ceilings, then an
empty-directory reaper, then an "unused session" backfill (#576) that
removed any directory whose transcript held no ``"role": "user"`` row —
and the last of them destroyed 225 of an operator's 244 named sessions
(296,617 model calls of history) in one night. Its opt-out setting was
written under a nested key and read under a flat one, so the toggle the
user was offered did nothing. The runtime exit path carried a fourth
deleter (``_remove_unwritten_session_dir``, #622) with the same production
evidence.

The invariant this module now states and the test suite enforces
(``tests/unit/session/test_no_session_deletion.py``): **no code path
outside** :mod:`local_operator.session.cleanup` **removes, renames or
replaces a directory under** ``sessions/``. Cleanup is one explicit policy,
OFF by default, that a user turns on in ``/settings`` or runs by hand with
``lop sessions cleanup``. Nothing here — no sweep, no startup hook, no
exit hook, no daemon — deletes a session on its own judgement, whatever
the directory holds, however old it is, however many siblings it has.

What survives here is the CLAIM: a starting session writes a liveness
marker (:func:`claim_session`) naming its pid, and drops it on dispose
(:func:`release_session`). The marker exists so that anything that scans
the store — the cleanup policy when the user enables it, the resume
picker, the mobile daemon — can tell "a live process owns this" from "a
dead run left this behind" without guessing. :func:`_is_claimed` answers
that question and :func:`_process_alive` is the shared liveness probe
(``tools/group_reaper.py`` imports it so the two never disagree).
"""

from __future__ import annotations

import json
import logging
import os
import stat
import sys
from pathlib import Path
from typing import Any

from local_operator import procstate
from local_operator.session.runtime.artefact_names import SIGNAL_REFUSALS_NAME

logger = logging.getLogger(__name__)

#: Directory under the config dir holding ephemeral per-run transcripts.
SESSIONS_DIRNAME = "sessions"

#: Written into a session directory while its run is alive; holds the owning
#: process id. Named with a leading dot so it never looks like session content
#: to a reader listing the directory.
#:
#: This is a LIVENESS marker, not content: it says "a process is using this
#: directory right now". It is what lets anything scanning the store — the
#: user-enabled cleanup policy, the resume picker, the mobile daemon — tell a
#: directory a live session owns from one a dead run left behind, without
#: guessing from mtimes. A hard-killed run (SIGKILL when its terminal closes)
#: leaves the marker behind; :func:`_is_claimed` probes the pid rather than
#: trusting the file, so a leftover marker never protects anything.
LIVE_MARKER_NAME = ".session.pid"

#: The attachment sidecar's name (``resume.ATTACHMENT_SIDECAR_NAME``), spelled
#: here for the same import-weight reason :data:`TRANSCRIPT_FILENAME` is.
ATTACHMENT_SIDECAR_FILENAME = "attachment.json"

#: Files a session directory may hold that are bookkeeping ABOUT the run rather
#: than content produced BY it. None of them says anything about when the user
#: last worked here, so none may move the activity clock
#: (:func:`_activity_mtime`):
#:
#: - the liveness marker and the lease/its recovery lock and tombstones;
#: - the attachment sidecar naming the ``/team``, ``/agent`` and ``/goal`` a
#:   resume re-stamps;
#: - ``origin.json`` / ``title.json`` and the two SCAN SENTINELS the startup
#:   backfills write into every directory with a transcript. The sentinels
#:   are the important ones: QA round 1 (Q2) found that one boot stamped
#:   ``title-scan.json`` into every session, after which a 40-day transcript
#:   read as idle for 0.0007 days, ``max_inactive_days`` became a no-op and
#:   the "10 most recent" guard no longer matched the picker's first page.
#:   The operator's real store has ``title-scan.json`` in 174 of 196 entries.
#: - the subagent roster sidecar and the origin-verdict cache.
#:
#: Spelled here as literals for the same import-weight reason as
#: :data:`TRANSCRIPT_FILENAME`; ``resume.py`` and ``session.py`` keep the
#: canonical constants and ``test_retention.py`` pins the two lists together.
_SIDECAR_NAMES = frozenset(
    {
        LIVE_MARKER_NAME,
        ATTACHMENT_SIDECAR_FILENAME,
        ".execution-lease",
        ".execution-lease.recovery",
        "origin.json",
        "title.json",
        "origin-scan.json",
        "title-scan.json",
        "subagent-roster.v1.json",
        # The tail anchor: a record about THIS journal's own bytes (inode and the
        # end of its last complete row), written by the pre-warm job so a
        # checkpointless journal can be read without scanning to BOF. Bookkeeping,
        # not user content, and meaningless in a replica — see ``network.sync``.
        "tail-anchor.v1.json",
        "origin-verdicts.json",
        # Birth metadata is bookkeeping, not user content: stamping a legacy
        # conversation must not push it across the cleanup size budget.
        "created_at.json",
        # The durable cwd record (``creation.CWD_RECORD_NAME``): rewritten when a
        # runtime STARTS in another folder, which is not the user working here, so it
        # must move neither the activity clock nor the size budget.
        "cwd.json",
        # The durable stop marker a killer stages before an irreversible step
        # (``registry.STOP_MARKER_NAME``): ~300 B of evidence ABOUT the run, in
        # every stopped session's directory. It belongs here for the reason
        # this list exists — the activity clock and ``cleanup._dir_bytes`` must
        # know a file is bookkeeping rather than content, and the last bug this
        # module recorded arrived as an unlisted file in a session directory.
        # Its mtime is a genuine interaction time and can never exceed the
        # transcript's latest write, so the clock is not moved by it.
        "runtime-stop.json",
        # The runtime's own signal receipt (``registry.SIGNAL_RECEIPT_NAME``): the
        # target-side twin of the marker above, bookkeeping ABOUT a run for the same
        # reason, so it moves neither the activity clock nor the size budget.
        "runtime-signal.json",
        # The runtime's own refusal record (``registry.SIGNAL_REFUSALS_NAME``): the
        # same class as the receipt above — bookkeeping ABOUT a run, so it moves
        # neither the activity clock nor the size budget. Listed through the constant
        # rather than as a literal so a rename cannot leave ``cleanup._dir_bytes``
        # counting evidence as content.
        SIGNAL_REFUSALS_NAME,
        # The runtime's own turn journal (``registry.TURN_JOURNAL_NAME``),
        # rewritten at every turn boundary in the session's directory. It lands
        # here for the same reason the stop marker does — this list exists so
        # ``cleanup._dir_bytes`` can tell bookkeeping from user content, and an
        # unlisted file in a session directory is the failure this list
        # remembers. It is NOT an activity file: its writes ride a turn the
        # transcript has already stamped.
        "turn-journal.json",
        # The queued-ask event log (``asks/store.py``, design §2.2). It is
        # BOOKKEEPING for the activity clock and the size budget — the clock is
        # moved by the transcript, and an ask log only ever grows in step with
        # the asks the TRANSCRIPT already records as tool calls. It is
        # deliberately not what keeps a session alive: ``cleanup._has_open_asks``
        # is the guard for that, and it asks about the asks rather than about the
        # file, so a session whose asks are all settled can still be swept.
        "asks.jsonl",
        # A desktop fork's pending auto-tag intent (``session/auto_tag.py``). It is
        # written at the fork and spent before or at the first accepted title;
        # it says nothing the transcript does not already date (a fork is a user
        # action), and it is not user content, so it moves neither clock nor
        # size budget.
        "auto-tag.json",
        # The listing cache written beside an archive at compression time
        # (``compression.PREVIEW_SIDECAR_NAME``): two condensed strings ABOUT the
        # transcript's tail, so a list row need not decompress the archive. It is
        # written once, at compression, so it can only ever be older than the
        # transcript it describes — bookkeeping, never activity.
        "preview.json",
        # The temporary-chat mark (``session/temporary.py``): bookkeeping ABOUT
        # a conversation's retention, written with the directory mtime restored,
        # so it is neither activity nor content bytes.
        "temporary.json",
        # C4 work-only Guard session sidecars: host-only scope/veto/seal markers,
        # never conversation activity or content bytes.
        ".guard-private",
        ".guard-sealed",
        ".guard-work-scope.json",
        # The owner runtime's team-attachment observation
        # (``resume.TEAM_STATE_SIDECAR_NAME``): rewritten by a restore or an
        # attach, which is not the user working here, and written with the
        # directory mtime restored. Bookkeeping, never activity or content.
        "team-state.json",
        # The post-restore compression cooldown stamp
        # (``compression.COOLDOWN_SIDECAR_NAME``): written when an archived
        # transcript is restored for write so a zero-turn wake cannot bounce
        # compress->wake->compress within 24h. Bookkeeping, never activity.
        ".compression-cooldown",
    }
)

#: The transcript file's name, exported for the cleanup policy's "has this
#: session got a transcript at all" question.
#:
#: Spelled here rather than imported from
#: ``local_operator.session.transcript``, matching ``resume.TRANSCRIPT_NAME``
#: which keeps its own copy for the same reason. This module is imported on the
#: session-construction path and is deliberately lean (115 modules, 13 ms);
#: importing ``transcript`` for one string literal pulls in the harness types
#: and attachment store with it (259 modules, 90 ms). The literal is stable — it
#: is the on-disk format's name — and a change to it would break far more than
#: this constant.
TRANSCRIPT_FILENAME = "transcript.jsonl"

#: The desktop draft marker: a session the HTTP frontend created that has no
#: transcript yet. Spelled here beside :data:`TRANSCRIPT_FILENAME` and for the
#: same import-weight reason — this module is the lean home for on-disk names,
#: and the two call sites that need it (``session.catalog``'s poll and
#: ``server.utils.desktop_sessions``' writer) sit on opposite sides of the
#: server/session layering, so neither can own the literal without one
#: importing the other.
#:
#: A constant rather than three copies of the string: the catalog's poll probes
#: for this file once per unlisted directory, so a rename that missed one site
#: would not fail loudly — it would silently stop listing every desktop draft.
DESKTOP_MARKER_NAME = "desktop.json"

#: The ``desktop.json`` key naming what a session was created FOR, when its
#: creator asked for something other than an ordinary conversation. Additive
#: exactly as ``model`` is (see ``server.utils.desktop_sessions.DRAFT_MODEL_KEY``):
#: a marker written before this key existed loads byte-for-byte as it did, and the
#: marker's other readers take the keys they know.
DESKTOP_PURPOSE_KEY = "purpose"

#: Additive session-shape key, independent of ``purpose`` and its hidden
#: agent-config origin semantics. Absent means an ordinary session and preserves
#: the marker bytes and behavior of every older writer.
DESKTOP_SHAPE_KEY = "shape"
COMPUTER_SHAPE = "computer"

#: Dedicated Computer sessions are stamped with ``computer-copilot`` (and legacy
#: PR #5447 sessions may carry an empty/missing origin until lazily migrated).
#: Every other non-empty origin belongs to a different authority domain and
#: fails closed.
COMPUTER_ORIGIN_ALLOWLIST: frozenset[str] = frozenset({"", "computer-copilot"})


class ComputerOriginError(ValueError):
    """A Computer marker and its origin/purpose sidecars disagree."""


def _current_uid() -> int | None:
    getuid = getattr(os, "getuid", None)
    if not callable(getuid):
        return None
    value: Any = getuid()
    return value if type(value) is int else None


def validate_computer_origin(session_dir: Path) -> None:
    """Reject every origin outside :data:`COMPUTER_ORIGIN_ALLOWLIST`.

    The sidecar is read with a no-follow open, owner check, and inode
    comparison.  A missing sidecar is the normal Computer state; a present but
    malformed, linked, non-regular, foreign-owned, or foreign-origin sidecar is
    never treated as ``user``.
    """

    path = session_dir / "origin.json"
    uid = _current_uid()
    try:
        published = path.lstat()
    except FileNotFoundError:
        return
    except OSError as error:
        raise ComputerOriginError("computer session origin is unavailable") from error
    from local_operator.atomic_files import stat_is_link

    if stat_is_link(published) or not stat.S_ISREG(published.st_mode):
        raise ComputerOriginError("computer session origin is not a regular file")
    if uid is not None and published.st_uid != uid:
        raise ComputerOriginError("computer session origin is not owned by current user")

    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = -1
    try:
        fd = os.open(path, flags)
        held = os.fstat(fd)
        if not stat.S_ISREG(held.st_mode) or (held.st_dev, held.st_ino) != (
            published.st_dev,
            published.st_ino,
        ):
            raise ComputerOriginError("computer session origin changed during open")
        if uid is not None and held.st_uid != uid:
            raise ComputerOriginError("computer session origin is not owned by current user")
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            fd = -1
            payload = json.load(handle)
        origin = payload.get("origin") if isinstance(payload, dict) else None
        if (
            not isinstance(payload, dict)
            or "origin" not in payload
            or not isinstance(origin, str)
            or origin not in COMPUTER_ORIGIN_ALLOWLIST
        ):
            raise ComputerOriginError("computer session origin is not allowed")
        # Re-check the published identity after parsing so a replaced sidecar
        # cannot be accepted on the strength of the first lstat alone.
        current = path.lstat()
        if (current.st_dev, current.st_ino) != (held.st_dev, held.st_ino):
            raise ComputerOriginError("computer session origin changed during read")
        if uid is not None and current.st_uid != uid:
            raise ComputerOriginError("computer session origin is not owned by current user")
    except ComputerOriginError:
        raise
    except (OSError, UnicodeError, ValueError) as error:
        raise ComputerOriginError("computer session origin is unreadable") from error
    finally:
        if fd >= 0:
            os.close(fd)


def validate_computer_session_dir(session_dir: Path) -> None:
    """Apply Computer's origin/purpose boundary before any runtime shaping."""

    from local_operator.resume import ORIGIN_COMPUTER_COPILOT, session_origin

    if (
        read_desktop_shape(session_dir) != COMPUTER_SHAPE
        and session_origin(session_dir) != ORIGIN_COMPUTER_COPILOT
    ):
        return
    validate_computer_origin(session_dir)
    if read_desktop_purpose(session_dir):
        raise ComputerOriginError("computer session purpose is not allowed")


#: The ``purpose`` value for a CONFIGURATION RUN: the supervised session the
#: Agents/Teams page starts to author agents and teams by conversation.
#:
#: THE TWO NAMES ARE NOT INTERCHANGEABLE, which is why both are stated here
#: rather than derived from one another. This one is what a CREATE sends; the
#: run's ORIGIN (``resume.ORIGIN_AGENT_CONFIG`` = ``"agent-config"``) is what the
#: session is STAMPED with, and the two answer different questions — "what did
#: the caller ask for" and "who does this directory belong to" — so a reader that
#: collapsed them would be guessing one from the other.
AGENTS_CONFIG_PURPOSE = "agents-config"


def read_desktop_purpose(session_dir: Path) -> str:
    """The ``purpose`` a desktop marker records, or ``""``.

    A deliberately SEPARATE reader from the desktop server's
    :func:`read_desktop_marker`, and the separation is the point: the value is
    consumed by the RUNTIME CHILD (``session_factory.create_session``, through
    ``session.runtime.process``), which must not import the server package — its
    whole dependency cost is the harness, and the desktop adapter is one front
    end of several. Same tolerant contract as that reader, for the same reason:
    this runs on a file a process can be killed mid-write, and a marker that
    cannot be parsed means "no purpose", never a failed session.

    Tolerant of the VALUE too, by shape: a purpose this build does not know is
    returned as-is and matches no branch in the caller, so a marker written by a
    NEWER build cannot silently become an ordinary conversation — it simply is
    not the one purpose this build acts on.
    """
    try:
        raw = (session_dir / DESKTOP_MARKER_NAME).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    try:
        payload = json.loads(raw)
    except ValueError:
        return ""
    if not isinstance(payload, dict):
        return ""
    value = payload.get(DESKTOP_PURPOSE_KEY)
    return value if isinstance(value, str) else ""


def read_desktop_shape(session_dir: Path) -> str:
    """The additive desktop ``shape``, or ``""`` when absent or unusable.

    This is the runtime-child reader for the same lean reason as
    :func:`read_desktop_purpose`: the session factory must not import the server
    package. It is deliberately independent of purpose/origin: Computer's
    copilot shape must never stamp or infer the hidden agent-config origin.
    """
    try:
        raw = (session_dir / DESKTOP_MARKER_NAME).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    try:
        payload = json.loads(raw)
    except ValueError:
        return ""
    if not isinstance(payload, dict):
        return ""
    value = payload.get(DESKTOP_SHAPE_KEY)
    return value if isinstance(value, str) else ""


#: The files whose mtime IS "when the user last worked here": the transcript
#: (every turn appends to it) and the peer-message spool (a note the user has
#: not read yet is activity waiting for them). Nothing else counts — see
#: :func:`_activity_mtime`.
#:
#: THE ARCHIVE NAMES ARE HERE BECAUSE COMPRESSION MUST NOT MOVE THE CLOCK.
#: ``session.compression`` renames ``transcript.jsonl`` to
#: ``transcript.jsonl.zst``/``.gz`` and stamps the archive with the original
#: mtime; without these two names the clock would read ``None`` for a
#: compressed session, and every ranking that uses it (the picker's order, the
#: cleanup policy's recent-N guard) would change the moment a pass ran. The
#: literal names rather than an import: this module is on the picker's hot path
#: and must stay stdlib-light, and ``tests/unit/session/test_compression.py``
#: pins the two lists equal so the spelling cannot drift.
_ACTIVITY_FILES = frozenset(
    {TRANSCRIPT_FILENAME, "inbox.jsonl", "transcript.jsonl.zst", "transcript.jsonl.gz"}
)

#: This module's view of the platform. A module-local copy rather than reading
#: ``sys.platform`` at the point of use, so a test can steer the Windows branch
#: by patching THIS name instead of the global ``sys.platform`` — patching that
#: would tell every other thread in the process it is on Windows for the
#: duration, and this suite runs with threads.
_PLATFORM = sys.platform

#: Whether this platform can actually answer "is that process alive?". Named
#: rather than inlined because two decisions read it and must agree: liveness
#: itself, and whether a claim needs an age bound.
_LIVENESS_IS_VERIFIABLE = _PLATFORM != "win32"

#: How long a claim is trusted after the session's last WRITE, where liveness
#: cannot be probed (Windows, see :func:`_process_alive`). On POSIX the pid
#: probe is authoritative and this is never consulted, so a session of any
#: length keeps its protection there. Measured against activity rather than the
#: marker, this is not a cap on session length — a session writing every few
#: minutes is never stale — it is the answer to "nothing has touched this
#: directory for half a day and we cannot ask the OS whether its owner still
#: exists", where the alternative is trusting a leaked claim forever.
CLAIM_TRUST_S = 12 * 3600.0


def _process_alive(pid: int) -> bool:
    """Is ``pid`` a process this user can still see?

    ``os.kill(pid, 0)`` is the portable liveness probe: it delivers no signal
    and raises ``ProcessLookupError`` when nothing owns the id. ``PermissionError``
    means the id IS taken (by another user's process), so it counts as alive —
    "alive" is always the safe answer for a caller deciding whether a
    directory is in use.

    Windows has no signal 0 — ``os.kill`` there TERMINATES the target — so the
    probe is unavailable and this returns ``True``. That answer alone would
    make every crashed run's claim permanent, so :func:`_is_claimed` bounds a
    claim by its own age wherever liveness cannot be established (see
    ``CLAIM_TRUST_S``); this function answers only the liveness question.

    Pid REUSE is the residual risk on every platform: a leaked marker whose id
    has since been recycled reads as alive. That over-protects a directory
    until the unrelated process exits; it never under-protects one, which is
    the direction every caller of this probe errs in.

    The probe itself is ``procstate.pid_liveness`` rather than a local
    ``os.kill(pid, 0)``: on Windows that call TERMINATES the process it is
    probing, and the shared tri-state is where that distinction is owned. Its
    ``None`` — "could not prove either answer" — counts as alive here, again
    for the safe direction.
    """
    if pid <= 0:
        return False
    return procstate.pid_liveness(pid) is not False


def _is_session_store_dir(directory: Path) -> bool:
    """Is ``directory`` one of the session directories under ``sessions/``?

    The marker belongs only under ``sessions/``. With ``--train`` (or a named
    agent) a transcript lives in ``agents/<id>/``, which retention never
    scans, so a marker there protects nothing — and it does not merely waste a
    file: ``AgentRegistry.export_agent`` zips every file in an agent directory
    and that archive is published to the Agent Hub and copied into importing
    users' agent directories.
    """
    return directory.parent.name == SESSIONS_DIRNAME


def claim_session(session_dir: Path, pid: int | None = None) -> None:
    """Mark ``session_dir`` as owned by a running process, BEFORE anything else
    creates it.

    Called once when a session is built, so that anything scanning the store
    can tell "a directory a dead run left behind" from "a directory a live run
    owns and is one syscall from writing to". Nothing deletes on the strength
    of the answer by default; when the user enables the cleanup policy
    (:mod:`local_operator.session.cleanup`), the claim is one of the guards
    that keep a live session out of its reach whatever else the policy says.

    ``claim_session`` creates the directory itself and writes the marker in one
    step, so a caller that claims FIRST is never observable as unclaimed — this
    is why call sites claim ahead of their own ``mkdir``.

    Best-effort by design: a claim that cannot be written must not stop a
    session from starting. A missing claim means the directory reads as
    unowned to a scanner, which costs nothing while cleanup is off.

    Confined to ``sessions/`` (see :func:`_is_session_store_dir`): a marker in
    an agent directory protects nothing and escapes into published agent
    bundles.
    """
    if not _is_session_store_dir(session_dir):
        return
    try:
        session_dir.mkdir(parents=True, exist_ok=True)
        (session_dir / LIVE_MARKER_NAME).write_text(
            str(os.getpid() if pid is None else pid), encoding="utf-8"
        )
    except OSError as exc:
        logger.debug("session retention: cannot claim %s: %s", session_dir, exc)


def release_session(session_dir: Path) -> None:
    """Drop the claim on ``session_dir``; the run that owned it has finished.

    Wired into session dispose. Not required for correctness — a claim naming
    a dead pid is ignored anyway — but releasing it promptly means a scanner
    reads the directory as unowned the moment its run ends rather than when
    the operating system happens to reuse the process id. That matters most
    for a HOST running several sessions in one process, where the owning pid
    stays alive long after an individual session is gone.

    Gated on the directory being under ``sessions/``, for the same reason
    :func:`claim_session` is: an agent directory must never receive this file,
    because ``AgentRegistry.export_agent`` zips every file it finds there and
    publishes the result. The gate lives INSIDE both functions rather than at
    the call sites so the two sides cannot drift apart.
    """
    if not _is_session_store_dir(session_dir):
        return
    # A leased session releases its compatibility mirror through the lease's
    # compare-token hook. Unconditional unlink here could erase a successor's
    # mirror after an in-process generation handoff.
    if (session_dir / ".execution-lease").exists():
        return
    try:
        (session_dir / LIVE_MARKER_NAME).unlink()
    except OSError:
        pass


def _is_claimed(directory: Path, now: float) -> bool:
    """Does a live process still own ``directory``?

    The one question the liveness marker answers. Consulted by the cleanup
    policy as a hard guard — a claimed directory is never a candidate, whatever
    the policy says — and by anything else that needs to know whether a
    directory is in use.

    A marker holding an unparseable value is treated as NOT claimed: it is
    corrupt bookkeeping, and honouring it forever would make the directory
    immortal.

    Where :func:`_process_alive` can actually probe, its answer is
    authoritative: a session stays protected for as long as it runs, however
    long that is. Where it cannot (Windows), the claim is bounded by
    ``CLAIM_TRUST_S``, measured against the LATER of two clocks — the
    directory's last write and the marker itself — so a fresh claim on an old
    resume is not read as abandoned, and a long active session is not expired
    mid-conversation.
    """
    marker = directory / LIVE_MARKER_NAME
    try:
        raw = marker.read_text(encoding="utf-8").strip()
    except OSError:
        return False
    try:
        pid = int(raw)
    except ValueError:
        return False
    if not _process_alive(pid):
        return False
    if _LIVENESS_IS_VERIFIABLE:
        return True
    try:
        claimed_at = marker.stat().st_mtime
        stamp = max(_activity_mtime(directory, claimed_at), claimed_at)
    except OSError:
        return False
    return now - stamp < CLAIM_TRUST_S


def session_activity(directory: Path) -> float | None:
    """When the user last worked in this session, or ``None`` if never.

    THE ONE RANKING CLOCK. ``resume.recent_sessions`` (the ``/resume``
    picker) and ``session.cleanup`` (the ``max_sessions`` / ``RECENT_KEEP``
    ordering and the ``max_inactive_days`` limit) both call this, so "the N
    most recent" means the same N directories on both surfaces. Two rankings
    were the defect class behind UX round 2 U11: the policy fell back to the
    directory mtime for a transcript-less directory, so every idle
    open-and-quit launch ranked as the MOST recent session and displaced a
    real conversation from the top-N — eleven launches emptied an 8-session
    store.

    THE CLOCK IS THE TRANSCRIPT (and the unread-mail spool), NOTHING ELSE.
    An earlier version took the newest non-sidecar file anywhere under the
    directory, which meant any bookkeeping the harness wrote — the startup
    backfills' ``title-scan.json`` above all — restamped "last activity" to
    "now" on every boot (QA round 1, Q2). The directory mtime is never
    consulted: it moves whenever any entry is added or removed.

    ``None`` means NO ACTIVITY: a directory with neither file has never been
    worked in, is outside the ranked set entirely, never counts toward
    ``max_sessions`` or the recent-N guard, and is only ever a
    ``remove_empty`` candidate. Stdlib-only and import-light because the
    picker calls it per directory on every open.

    A thin adapter over :func:`session_activity_path`, which holds the actual
    rule. The two must never grow separate implementations — see that
    function's note on why the clock is single-sourced.
    """
    return session_activity_path(os.fspath(directory))


def session_activity_path(
    directory: str,
    seen: dict[str, os.stat_result] | None = None,
    *,
    complete_only: bool = False,
    only_files: tuple[str, ...] | None = None,
) -> float | None:
    """:func:`session_activity` taking a plain path string. THE clock's body.

    Identical rule, identical answer; only the argument type differs. It exists
    because the sidebar's 2-second catalog poll calls this once per session
    directory, and building two ``Path`` objects per candidate to stat two
    fixed names is pure overhead there: profiling the poll against a
    1,946-directory store attributed 1.21 s of a 6.47 s run to ``pathlib``
    plumbing (``__fspath__``, ``__str__``, ``drive``, ``with_segments``) that
    exists only to reach ``posix.stat``. ``os.stat(f"{directory}{os.sep}{name}")``
    reaches the same syscall with none of it.

    **This is deliberately the ONLY body, with the ``Path`` form delegating to
    it, rather than a faster copy for the hot caller.** The clock is shared
    with ``session.cleanup`` precisely so the picker's "most recent" and the
    retention policy's "most recent" are the same directories (see
    :func:`session_activity`); a second implementation is exactly how those two
    answers drift apart again, and the failure mode is the policy deleting rows
    the picker is still showing (QA round 1 Q2, UX round 2 U11). Optimising the
    call shape is safe; forking the rule is not.

    ``seen``, when given, is filled with the ``os.stat_result`` of every activity
    file this call stat-ed, keyed by file NAME. It is the SAME stat the clock used
    — no second syscall, and no second implementation of the rule — for the one
    caller that needs a specific file rather than the maximum: ``resume``'s scan
    hands the transcript's entry to ``session.catalog``, whose row cache is keyed
    on that file's ``(mtime, size)`` and otherwise stats it again once per listed
    session on every poll. Absent or unreadable files are simply not in the map,
    exactly as they contribute nothing to the clock. With ``complete_only``
    a failed probe other than absence invalidates the entire observation:
    search must not mistake an inaccessible plain file for permission to
    reuse an older archive. The ranking clock itself is unchanged.

    ``only_files``, when supplied by a caller that has already validated the
    directory's POSIX ``(dev, ino, mtime_ns, ctime_ns)`` entry set, narrows the
    stat loop to the subset of :data:`_ACTIVITY_FILES` known to exist in this
    directory (still re-statting each of them on every call so in-place appends
    update the ranking clock immediately).
    """
    newest: float | None = None
    sep = os.sep
    names = _ACTIVITY_FILES if only_files is None else only_files
    for name in names:
        try:
            info = os.stat(f"{directory}{sep}{name}")
        except OSError as error:
            if complete_only and seen is not None and not isinstance(error, FileNotFoundError):
                seen.clear()
                seen = None
            continue
        if seen is not None:
            seen[name] = info
        stamp = info.st_mtime
        newest = stamp if newest is None else max(newest, stamp)
    return newest


def _activity_mtime(directory: Path, fallback: float) -> float:
    """:func:`session_activity` with ``fallback`` for a never-active directory.

    Used on the unverifiable-platform branch of :func:`_is_claimed` to bound
    how long a claim is trusted after real activity; the marker's own mtime
    is the best remaining signal there. The cleanup policy does NOT use this
    form — a fallback is exactly what let empty directories rank (U11).
    """
    activity = session_activity(directory)
    return fallback if activity is None else activity
