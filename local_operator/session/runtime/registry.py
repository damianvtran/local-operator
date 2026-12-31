"""Discovery records: how every lop session, and every ``serve`` daemon,
becomes findable.

One JSON file per live process at ``<config root>/<dirname>/<pid>.json``, mode
0600 under a 0700 directory — for a session the file is the only place its
control key exists outside the process that owns it, so the permissions ARE
the authorization model: anything that can read the record is already the
owning account, and the daemon needs no credential of its own to adopt a
session.

Publication is staged-write + rename so a scanner never reads a torn record,
and every write rewrites the heartbeat, so "is this process alive" is two
checks with no coordination: pid liveness (a SIGKILLed process leaves its
record behind) and heartbeat freshness (a live pid whose owner has stopped
reporting).

**Freshness is EVIDENCE, not a verdict.** The beat is authored by the
runtime's own event loop, so on the in-process kinds (``daemon``, ``exec``)
a long turn or a starved scheduler stalls it while the process is
demonstrably working — measured on this host at 105.8 s and 205.8 s against a
45 s timeout. A stale beat therefore says the owner is not answering, and
nothing more: not that it is dead, not that its workload stopped. The words
on every surface follow that rule (:func:`classify`).

**A dead record is evidence, not litter.** ``scan`` used to unlink a record as
soon as its pid was proven gone, which is precisely the file the attention
classifier reads to say what a dead run was — and ``scan`` IS the mobile
daemon's discovery loop, so a sweep that happened to run first destroyed the
answer before anyone asked the question. Stale records are now MOVED to
``reaped/`` (bounded by count and age, invisible to discovery); see
:data:`REAPED_DIRNAME`. The same module also carries the DURABLE STOP MARKER a
killer stages before an irreversible step (:data:`STOP_MARKER_NAME`), because
both exist to make one runtime death attributable from the artifacts alone.

**Two namespaces share this one implementation.** A session publishes to
``RUN_DIRNAME`` and a ``serve`` daemon to ``SERVE_RUN_DIRNAME`` (see its
comment in :mod:`types` for why they are separate directories); everything
after the directory is identical, so the ``dirname`` parameter below is the
only difference between them. Deliberately NOT a second copy of the staged
write, the permissions or the ``live``/``wedged``/``stale`` rule: two copies
would be free to disagree about what "alive" means, and the reader that
disagreed would be the one nobody was looking at.

Stdlib-only and import-light: the runtime sits on the CLI startup path.
"""

from __future__ import annotations

import json
import logging
import math
import os
import stat
import sys
import tempfile
import threading
import time
from concurrent.futures import Future
from contextlib import AbstractContextManager, nullcontext
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Literal, NamedTuple, TypeVar

from local_operator import procstate
from local_operator.paths import config_dir
from local_operator.procstate import is_zombie, process_samples
from local_operator.session.runtime import artefact_names
from local_operator.session.runtime.types import (
    HEARTBEAT_INTERVAL_S,
    HEARTBEAT_TIMEOUT_S,
    RUN_DIRNAME,
    DiscoveryRecord,
    SessionRecord,
)
from local_operator.stat_cache import StatDirCache, StatSig, stat_sig

#: Narrower than :class:`DiscoveryRecord` on purpose: the caller's own record
#: type comes back out of :func:`scan`, so a typed caller (the picker, the
#: attach client, ``lop sessions``) keeps its precise field access instead of
#: being handed the three members the shared path happens to read.
T = TypeVar("T", bound=DiscoveryRecord)

#: Where a scan MOVES a record whose owner it has proven dead, instead of
#: deleting it.
#:
#: A SUBDIRECTORY of the run directory, and that placement is load-bearing
#: rather than tidy. Every discovery reader globs ``*.json`` in the run
#: directory itself (``scan`` here, and everything downstream of it), so a
#: sidecar is invisible to ``lop sessions``, the picker and the phone while
#: staying readable by the one reader that must see it: the attention
#: classifier, which is asked "why did this run die" *after* some sweep has
#: already reaped the record. Deleting on reap destroyed exactly that evidence
#: — ``registry.scan`` is the mobile daemon's discovery loop, so a run whose
#: record was reaped before the classifier read it landed on the no-evidence
#: arm and reported "the cause could not be determined" for a death that HAD a
#: determined cause (INCIDENT 2026-09-13, session ``5e109d459222``). A record
#: here is evidence only; it is never a source for discovery, so a sidecar
#: must not be added to any listing's glob.
REAPED_DIRNAME = "reaped"

#: Retention for the sidecar, by COUNT and by AGE. The evidence is worth one
#: look after the death (the classifier runs at the next engage), not
#: indefinite storage: without a bound this directory would grow one file per
#: session death forever, and a host that has been up for months is exactly
#: where someone would be reading it. 200 entries is past any plausible burst
#: (the incident was twelve) and a day is past any plausible reading delay.
REAPED_MAX_FILES = 200
REAPED_MAX_AGE_S = 24 * 60 * 60.0

logger = logging.getLogger(__name__)


def run_dir(root: Path | None = None, dirname: str = RUN_DIRNAME) -> Path:
    """The record directory AS A PATH — creates NOTHING; see :func:`ensure_run_dir`.

    A READ MUST NOT BE THE REASON A NAMESPACE EXISTS. This used to mkdir, which
    made every reader that only wanted to NAME a path - or to LIST one - the thing
    that brought ``run/`` and its namespaces into being. Measured on a fresh
    isolated root against the desktop plane (review round 1, R1-1 on #1666): five
    GET routes created it - ``/v1/desktop/info``, ``/networks``, ``/runtimes``,
    ``/sessions`` and ``/sessions/{id}`` produced ``run/mobile``, ``run/peers``
    and ``run/viewers`` - because each reached a SCAN, and ``scan`` opened with
    this call.

    ``server/utils/desktop_feed.py`` had already ruled on this exact shape twice
    (its review round 1, MAJOR 1 / QA Q2) and compensated by SKIPPING THE SCAN
    while the directory is absent. This is that rule applied at the source, so
    every scanner inherits it instead of each caller re-deriving the guard.

    The mode behaviour of the creating spelling is unchanged, including the
    pre-existing detail that a NESTED ``dirname`` (``run/peers``) leaves its
    implied parent at the umask's mode: tightening that is a separate change to
    the run plane's permissions, not part of closing this class.
    """
    return (root or config_dir()) / dirname


def ensure_run_dir(root: Path | None = None, dirname: str = RUN_DIRNAME) -> Path:
    """``run_dir``, created 0700 on first use — the WRITERS' spelling.

    The daemon creates it at startup too, so the very first session on a fresh
    machine is caught. The split exists so a writer has to SAY that it is creating
    and a reader cannot do it by accident.
    """
    path = run_dir(root, dirname)
    path.mkdir(parents=True, exist_ok=True)
    # Only chmod when mode drifts so 15 s heartbeats do not dirty inode ctime.
    if (path.stat().st_mode & 0o777) != 0o700:
        os.chmod(path, 0o700)
    return path


def record_path(pid: int, root: Path | None = None, dirname: str = RUN_DIRNAME) -> Path:
    """Where one process's record lives. Keyed by pid, like every reader here.

    The ``<pid>.json`` spelling was inline in three places (publish, unpublish,
    and every caller that wanted to NAME the file). It is named once now
    because a host that publishes a record may need to tell an external
    supervisor where to read it — ``exec --control`` prints exactly this path
    on stderr so the supervisor can pick the control key out of a file only
    the owning account can open, rather than being handed the key in a log.

    Creating the directory is :func:`ensure_run_dir`'s job, and it is deliberately
    NOT done here: this is a RESOLVER, and the readers that only want to name or
    read a record (``network/store.run_record_path``, ``journal.read_boot_record``,
    ``info.collect``, ``unpublish``, ``exec_mode``'s printed path) must not bring
    the namespace into being. :func:`publish` — the writer — asks for the
    directory itself.
    """
    return run_dir(root, dirname) / f"{pid}.json"


def publish(record: DiscoveryRecord, root: Path | None = None, dirname: str = RUN_DIRNAME) -> Path:
    """Write (or refresh) a process's record, staged so scanners see either
    the old file or the new one, never a half-written one.

    A busy record is also a turn-admission edge. Share the relay-restart fence
    for this write so an exclusive member restart cannot read idle and then call
    its supervisor while this publication lands between those two steps.
    """
    admission = _admission(root, busy=bool(getattr(record, "busy", False)))
    with admission:
        record.heartbeat_at = time.time()
        return _write_record(record.pid, record.to_json(), root, dirname)


def _admission(root: Path | None, *, busy: bool) -> AbstractContextManager[None]:
    """The relay-restart fence for a BUSY record; nothing for an idle one."""
    from local_operator.session.runtime import restart_fence

    return restart_fence.shared(root) if busy else nullcontext()


@lru_cache(maxsize=1)
def _publisher_birth(pid: int) -> dict[str, object] | None:
    """Sample only our own process, once even when identity is unavailable.

    A fork inherits the cache, but the child's PID cannot hit the parent's
    entry. A failed probe leaves discovery on the legacy lease-only path for
    this process without making every heartbeat pay for another probe.
    """
    scheme = procstate.birth_scheme()
    token = procstate.self_birth_token() if scheme else None
    if not procstate.valid_birth_token(scheme, token):
        return None
    return {"pid": pid, "birth_scheme": scheme, "birth_token": token}


def _write_record(pid: int, payload: dict[str, Any], root: Path | None, dirname: str) -> Path:
    """Stage one record payload into the namespace, creating it if needed."""
    directory = ensure_run_dir(root, dirname)
    target = directory / f"{pid}.json"
    # Include the identity in the SAME atomic publication, for both direct
    # and background writes. Never attribute a foreign record to this writer.
    if dirname == RUN_DIRNAME and pid == os.getpid():
        birth = _publisher_birth(pid)
        if birth is not None:
            payload["_publisher_birth"] = birth
    _staged_write(target, payload, prefix=f".{pid}.")
    if dirname == RUN_DIRNAME:
        _invalidate_cwd_snapshot(directory)
    return target


def _staged_write(target: Path, payload: Any, *, prefix: str) -> None:
    """Write ``payload`` as JSON to ``target`` staged, 0600.

    The one write shape every runtime artifact here uses — a temp file in the
    SAME directory (so the rename cannot cross a filesystem), ``json.dump``,
    chmod 0600, ``os.replace`` — so a reader of any of them sees either the
    old bytes or the new ones and never a torn file. Extracted when the stop
    marker became the second artifact to need it: two copies of this are free
    to disagree about the mode, and the mode is the authorization model for
    the record that carries a control key.

    The target's directory is NOT created here: a writer that invented a
    directory would let, say, a stop marker conjure a conversation directory
    that every session listing then shows as an empty session.

    NO FSYNC, AND THE GUARANTEE IS STATED AT THAT STRENGTH. There is no
    ``fsync`` between the write and the rename, so what is guaranteed is
    PROCESS-durability: the bytes are in the page cache and every reader sees
    the old file or the new one, which is the semantics all of these artifacts
    need (the process that dies is the ARTIFACT'S SUBJECT; the host does not).
    Host-durability would be a different contract, and it is not this shape: a
    power loss between the write and the rename is uncovered. Adding it here
    would put an fsync on every heartbeat of every live session, which the one
    artifact that would arguably want it (the stop marker) does not justify.
    A writer killed mid-call leaves a ``.<name>.*.tmp`` sibling: bounded, tiny,
    and never read as the artifact itself (readers name the file, not a
    pattern).
    """
    directory = target.parent
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=prefix, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(payload, handle)
        os.chmod(tmp, 0o600)
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def unpublish(pid: int, root: Path | None = None, dirname: str = RUN_DIRNAME) -> None:
    """Remove a process's record on clean exit. Best-effort: an exit path
    must never raise over a missing file."""
    path = record_path(pid, root, dirname)
    try:
        path.unlink()
    except OSError:
        pass
    if dirname == RUN_DIRNAME:
        _invalidate_cwd_snapshot(path.parent)


#: The DURABLE STOP MARKER: the evidence a process leaves in a conversation
#: directory immediately BEFORE it takes an irreversible step against that
#: conversation's runtime.
#:
#: WHY A MARKER AND NOT A LOG LINE. The one fact nobody could recover after the
#: 2026-09-13 kill wave was "who took this runtime down, and was it asked for".
#: At the SIGKILL rung the target is not executing and cannot record anything:
#: the ONLY process that can attest to a kill is the one issuing it, and the
#: only moment it can do so is before the signal. Everything downstream is
#: reconstruction from absence — a missing record, a silent socket — which is
#: why one event reached the operator as three incompatible verdicts
#: (``runtime-killed``, no cause at all, and ``owner-lost``).
#: ``runtime-stop.json`` sits in the conversation directory rather than the run
#: directory because it must outlive the record it describes: the record is
#: unpublished by a clean stop and reaped by a scan, while the transcript
#: directory survives both. Its contents are documented by
#: ``control._stop_marker_payload``, the one writer.
STOP_MARKER_NAME = "runtime-stop.json"


def stop_marker_path(conversation_dir: Path) -> Path:
    """Where one conversation's durable stop marker lives."""
    return conversation_dir / STOP_MARKER_NAME


def write_stop_marker(conversation_dir: Path, payload: dict[str, Any]) -> Path:
    """Stage-write the durable stop marker (0600, :func:`publish`'s shape).

    Raises only when the write itself fails — a stop must be able to report
    that it could not leave evidence — so the caller decides whether a missing
    marker aborts the step. Deliberately does NOT create the conversation
    directory: see :func:`_staged_write`, which is also where the strength of
    the "durable" in this name is stated (process-durable; no fsync).

    Deliberately NOT a permanent write either: ``control`` withdraws its own
    marker when the ladder refuses, so :func:`remove_stop_marker` exists and is
    the only supported way to take one back.
    """
    target = stop_marker_path(conversation_dir)
    _staged_write(target, payload, prefix=f".{STOP_MARKER_NAME}.")
    return target


def remove_stop_marker(conversation_dir: Path) -> None:
    """Take one conversation's stop marker back. Best-effort.

    The ONLY caller is the ladder's refusal path
    (``control._withdraw_staged_stop_marker``), and it checks the file's own
    run key and killer before calling: a marker attests to an act, so a stop
    that ends up acting on nothing must not leave one behind — the target is
    still alive and its later, involuntary death would read as the user's own
    stop. Never raises: a refusal must not fail over evidence cleanup.
    """
    try:
        stop_marker_path(conversation_dir).unlink()
    except OSError:
        pass


def read_stop_marker(conversation_dir: Path) -> dict[str, Any] | None:
    """The durable stop marker as a dict, or ``None`` when there is none.

    Tolerant by design: an unreadable or malformed marker means "no usable
    evidence", never an exception on a classification path that runs at
    session boot.
    """
    try:
        data = json.loads(stop_marker_path(conversation_dir).read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


#: THE SIGNAL RECEIPT: what a RUNTIME writes about a termination signal the
#: moment it ARRIVES — the target-side half of the pair whose acting-side half is
#: the stop marker above.
#:
#: WHY A SECOND FILE AND NOT A FIELD IN ``runtime-stop.json``. The marker's whole
#: value is that it is written by the party that ACTS and never by the target
#: (see :func:`stop_marker_path`'s neighbours): a target that wrote into it would
#: overwrite, last-writer-wins, the very statement of the sanctioned sender it
#: exists to preserve. So the target gets its own artifact, and a reader pairs the
#: two (``signal_receipt``) — a signal with a covering marker was sanctioned, one
#: without was not.
#:
#: WHY IT EXISTS AT ALL. On 2026-09-30 at 18:14 twelve exec workers and two
#: runtimes were signalled inside seventeen seconds and the only surviving facts
#: were an exit code and one journal row that a later boot overwrote: nothing
#: recorded WHEN the signal arrived, WHICH signal, or that nobody had staged a
#: stop for it. The journal could not carry it (written at exit only, one
#: overwritten row, no row at all for an idle runtime or an exec worker).
#:
#: THE SENDER IS NOT IN IT, and cannot be on this platform: the stdlib exposes no
#: siginfo (``signal.sigwaitinfo`` is absent on macOS) and asyncio discards it, so
#: the receipt says ``sender: unavailable`` rather than guessing. Never removed by
#: a runtime: evidence persists until a NEW run (different run key) replaces it.
SIGNAL_RECEIPT_NAME = "runtime-signal.json"


def signal_receipt_path(conversation_dir: Path) -> Path:
    """Where one conversation's signal receipt lives."""
    return conversation_dir / SIGNAL_RECEIPT_NAME


def write_signal_receipt(conversation_dir: Path, payload: dict[str, Any]) -> Path:
    """Stage-write the signal receipt (0600, :func:`publish`'s shape, no fsync).

    Raises only when the write itself fails; the caller (``signal_receipt.record``)
    is what makes it best-effort, because this runs on a signal-arrival path that
    must never be delayed or failed by an instrument. Deliberately does NOT create
    the conversation directory, for :func:`write_stop_marker`'s reason — and a
    runtime whose directory is not materialised yet falls back to a log line.
    There is no ``remove_`` counterpart on purpose: see :data:`SIGNAL_RECEIPT_NAME`.
    """
    target = signal_receipt_path(conversation_dir)
    _staged_write(target, payload, prefix=f".{SIGNAL_RECEIPT_NAME}.")
    return target


def read_signal_receipt(conversation_dir: Path) -> dict[str, Any] | None:
    """The signal receipt as a dict, or ``None`` when there is none.

    Tolerant like :func:`read_stop_marker`: unreadable or malformed means "no
    usable evidence", never an exception on a classification path run at boot.
    """
    try:
        data = json.loads(signal_receipt_path(conversation_dir).read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


#: THE REFUSALS FILE: arrivals a runtime recorded and then did NOT obey.
#:
#: WHY IT IS NOT IN THE RECEIPT. A receipt with no ``signals`` list is a shape today's
#: tree does not produce (``merge_into`` always appends one), and the readers that
#: consume the receipt treat it as impossible in ways that are deliberate:
#: ``signal_receipt.covers_run`` refuses an empty-signal receipt so its caller falls
#: through to other evidence, while ``rescue._receipt_covers_run`` accepts on the run
#: key alone and ``rescue._death_class_receipt`` answers ``unclassified/
#: receipt-no-signals`` — TERMINAL, refusing recovery — for exactly that shape. A run
#: that refused an anonymous SIGTERM and was then SIGKILLed is precisely a run whose
#: recovery matters, so the refusal must not be able to reach that classifier at all.
#: Separate file, same directory, same run key: every existing reader is untouched by
#: construction, and "the receipt exists" keeps meaning "a signal reached this run and
#: its pairing is in here".
#:
#: COALESCED PER RUN by its writer (``signal_receipt.record_refusal``): a sender
#: looping SIGTERM at one runtime must not grow a file on the signal path without
#: limit. Never removed by a runtime, for the receipt's reason: evidence persists
#: until a NEW run (different run key) replaces it.
SIGNAL_REFUSALS_NAME = artefact_names.SIGNAL_REFUSALS_NAME


def signal_refusals_path(conversation_dir: Path) -> Path:
    """Where one conversation's refusal record lives."""
    return conversation_dir / SIGNAL_REFUSALS_NAME


def write_signal_refusals(conversation_dir: Path, payload: dict[str, Any]) -> Path:
    """Stage-write the refusals record (0600, :func:`write_signal_receipt`'s shape).

    Raises only when the write itself fails; ``signal_receipt.record_refusal`` is what
    makes it best-effort, because this runs on a signal-arrival path.
    """
    target = signal_refusals_path(conversation_dir)
    _staged_write(target, payload, prefix=f".{SIGNAL_REFUSALS_NAME}.")
    return target


def read_signal_refusals(conversation_dir: Path) -> dict[str, Any] | None:
    """The refusal record as a dict, or ``None`` when there is none. Tolerant."""
    try:
        data = json.loads(signal_refusals_path(conversation_dir).read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


#: THE EXIT REQUEST: the file an EXPLICIT DELETE leaves in a conversation
#: directory to ask that conversation's runtime to leave.
#:
#: WHY NOT A SIGNAL, which is the obvious alternative and was rejected on
#: evidence. SIGTERM cannot express this: its handler deliberately DRAINS a
#: runtime with work in flight (bounded by ``types.SIGNAL_DRAIN_S``), so a
#: delete that refused would still have left a runtime that cuts its work two
#: minutes later — destruction from a request that was never granted. A NEW
#: signal (SIGUSR2, SIGUSR1 being the stack-dump switch) fails the other way: a
#: mixed-version fleet answers an unknown signal with its DEFAULT disposition,
#: which is fatal, so the delete would kill an older build outright.
#:
#: So the request is a FILE, and the runtime decides: it is honoured ONLY inside
#: the idle drain, which is the one place the runtime has already proved that no
#: turn, job, gate or wake is in flight. An older build simply never reads it,
#: and the delete falls back to today's refusal. The requester is named in the
#: payload for the same reason ``control``'s stop marker names its author: the
#: artifact should say who asked.
#:
#: Deliberately NOT fsynced, exactly like the stop marker (see
#: :func:`_staged_write`): this is a request between two processes on one host
#: and the 0.25 s reaper tick it is read on is far longer than the write.
#:
#: ``requested_at`` IS LOAD-BEARING, not evidence: the reader acts on a request
#: only while it is fresh (``process._EXIT_REQUEST_FRESH_S``, review round 2
#: R2-2/R2-5). The write and the requester's withdrawal are not atomic with the
#: runtime's read, so without an age bound a file could be honoured after the
#: delete had given up, and a requester that died between the two would leave a
#: request that ended the NEXT runtime for that conversation.
EXIT_REQUEST_NAME = "runtime-exit-request.json"


def exit_request_path(conversation_dir: Path) -> Path:
    """Where one conversation's exit request lives."""
    return conversation_dir / EXIT_REQUEST_NAME


def write_exit_request(conversation_dir: Path, payload: dict[str, Any]) -> Path:
    """Stage-write an exit request (0600, :func:`publish`'s shape).

    Raises when the write fails, so a caller can report that it could not ask
    rather than waiting on a request nobody made. Does NOT create the
    conversation directory: the requester holds one already (it is asking about
    a directory it can see), and creating one here would be a cleanup path
    writing a session store into existence.
    """
    target = exit_request_path(conversation_dir)
    _staged_write(target, payload, prefix=f".{EXIT_REQUEST_NAME}.")
    return target


def read_exit_request(conversation_dir: Path) -> dict[str, Any] | None:
    """The exit request as a dict, or ``None`` when there is none.

    Tolerant like :func:`read_stop_marker`, and it must be: the reader is a
    runtime's own reaper tick, so an unreadable or malformed file means "no
    usable request" rather than an exception in a loop that runs every 250 ms.
    """
    try:
        data = json.loads(exit_request_path(conversation_dir).read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def remove_exit_request(conversation_dir: Path) -> None:
    """Take one conversation's exit request back. Best-effort.

    The requester withdraws its own request when the runtime does not leave —
    a request that outlives the act it belonged to would end the NEXT runtime
    for that conversation at its first idle drain, which is a lost optimisation
    rather than a wrong exit, but it is not a thing to leave behind.
    """
    _unlink_quietly(exit_request_path(conversation_dir))


#: The TURN JOURNAL: the conversation-scoped row a runtime opens when a turn
#: starts and closes when it ends.
#:
#: WHY THE RUNTIME HAS TO SAY SOMETHING ABOUT ITS OWN TURN. The attention
#: taxonomy (``session/attention.py``) can classify a death from what a process
#: LEFT BEHIND — a stop marker, a dead record — and every one of those signals
#: is authored by somebody OTHER than the process that died. A SIGKILLed
#: runtime's own turn therefore left no statement at all, so the answer was
#: always an inference: "the runtime disappeared without exiting cleanly" was
#: the best available, and once a sweep had reaped the record it degraded to
#: "the cause could not be determined". An OPEN row is the missing statement:
#: *turn N was in flight and never ended*, written by the runtime before it did
#: any of that turn's work.
#:
#: A CONVERSATION-SCOPED FILE, in the conversation directory, for exactly the
#: reason the stop marker is: it must outlive the record that describes the
#: same run, because a clean stop unpublishes the record and a sweep moves a
#: dead one into ``reaped/``, while the transcript directory survives both.
#:
#: It is ONE row, not a log: the file is the runtime's current turn, overwritten
#: in place (staged, so a reader sees the old row or the new one). A row left
#: open by the LAST turn a process ran is the whole artifact, and a successor
#: reading it asks one question — is the pid that wrote this gone?
TURN_JOURNAL_NAME = "turn-journal.json"


def turn_journal_path(conversation_dir: Path) -> Path:
    """Where one conversation's turn journal lives."""
    return conversation_dir / TURN_JOURNAL_NAME


def write_turn_journal(conversation_dir: Path, payload: dict[str, Any]) -> Path:
    """Stage-write the turn journal row (0600, :func:`publish`'s shape).

    Raises only when the write itself fails. The CALLER is what makes this
    best-effort: a journal write is evidence ABOUT a turn and must never be a
    gate in front of one, so the runtime's writers swallow a failure and log
    it (see ``session/runtime/journal.py``).

    Deliberately does NOT create the conversation directory — same rule as
    :func:`write_stop_marker`, and for the same reason: an instrument that can
    conjure a session directory would make a process that never ran a turn
    appear in every listing.
    """
    target = turn_journal_path(conversation_dir)
    _staged_write(target, payload, prefix=f".{TURN_JOURNAL_NAME}.")
    return target


def read_turn_journal(conversation_dir: Path) -> dict[str, Any] | None:
    """The turn journal row as a dict, or ``None`` when there is none.

    Tolerant by design, like :func:`read_stop_marker`: an unreadable or
    malformed row means "no usable evidence", never an exception on a
    classification path that runs at session boot.
    """
    try:
        data = json.loads(turn_journal_path(conversation_dir).read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def pid_alive(pid: int, *, check_zombie: bool = False) -> bool:
    """Signal-0 liveness, the cheapest check that answers "is there a process
    with this pid" without disturbing it. EPERM means alive-but-not-ours,
    which for our purposes is alive.

    A ZOMBIE IS NOT ALIVE. `kill(pid, 0)` succeeds against a process that has
    exited but not yet been reaped, so a `kill -9`'d runtime kept reporting
    `live` — with `0B` RSS — until the heartbeat aged it out 45 s later, and
    `lop sessions`, the one place a user checks to understand the failure,
    actively misled them (round 3, U10). The window is real rather than
    theoretical: a runtime's parent is often the shell that launched it and
    has since exited, so nothing reaps the entry promptly.

    Deliberately NOT psutil: this module is stdlib-only by contract (it is on
    the CLI startup path), and `/proc` does not exist on macOS.

    **The zombie probe is opt-in via `check_zombie`**, because on macOS it
    costs a platform probe (see ``procstate.is_zombie`` for the measured cost
    of the ``sysctl`` read and its ``ps`` fallback) against ~1 µs for signal-0 — and
    `scan()` runs on every `lop` invocation. Paying that per live session on
    startup would trade a rare stale row for a routine slowdown.
    :func:`classify` derives the policy (probe only where the answer changes
    what a user is told) and `scan` delegates to it, so the rule has one home
    for every reader.

    The probe itself lives in :func:`local_operator.procstate.is_zombie`, which
    is the one implementation the lease and the resume path share: a holder
    that is a zombie must be reported dead by all three, or discovery reaps the
    record while the claim that keeps the session un-attachable survives it.

    The cheap existence probe is likewise shared — :func:`procstate.pid_alive`
    — because signal 0 is a KILL on Windows and a probe on POSIX, and this one
    runs on every `lop` invocation.
    """
    if pid <= 0:
        return False
    # THE PROBE IS NOT `os.kill(pid, 0)` HERE, AND MUST NOT BECOME IT AGAIN.
    # On Windows signal 0 is not a signal: CPython's `os.kill` falls through to
    # `TerminateProcess`, so the liveness probe every `scan()` calls — this one
    # runs on every `lop` invocation — would KILL the session it was asked
    # about and then report it alive. `procstate.pid_alive` asks the kernel the
    # right question per platform (see it for the CPython citation).
    if not procstate.pid_alive(pid):
        return False
    return not check_zombie or not is_zombie(pid)


class Liveness(NamedTuple):
    """One record's liveness verdict, plus the two facts behind it.

    The FIELDS are as load-bearing as the state: a caller that wants the age
    without re-deriving it (the sidebar tooltip, ``/info``'s row, the wake
    supervisor's sentence) reads it here rather than deciding for itself what
    a clock step or a future-dated stamp means.
    """

    state: Literal["live", "wedged", "stale"]
    # The PID may be alive while the publication is stale. Only the PID
    # fact licenses a physical sweep. Consumers of session state use state.
    pid_alive: bool
    heartbeat_age_s: float


def read_record_payload(path: Path, *, for_display: bool) -> dict[str, Any]:
    """Use the same clock policy on full scans and feed-only record reads."""
    data = json.loads(path.read_text())
    if for_display and isinstance(data, dict):
        # SessionRecord's writer-side default is time.time(). Letting it
        # fill a missing key here would mint a fresh beat on every read.
        # Zero denotes an unknown stamp for display and keeps the file
        # readable, outside the sweep for unparseable records.
        data.setdefault("heartbeat_at", 0.0)
    return data


def heartbeat_age_s(
    record: DiscoveryRecord, *, now: float | None = None, for_display: bool = False
) -> float | None:
    """Age without re-probing a PID already classified by the registry scan.

    Lists tolerate one heartbeat interval of skew. Beyond that a backward
    clock jump could give an abandoned record hours of apparent freshness.
    A missing or malformed timestamp is equally inconclusive. Report no
    measured age in these cases, keeping the occupied PID visible without
    letting it claim to be answering. Action paths retain their usual clamp.
    """
    moment = time.time() if now is None else now
    beat = record.heartbeat_at
    if for_display and (
        type(beat) not in (int, float) or not 0 < beat <= moment + HEARTBEAT_INTERVAL_S
    ):
        return None
    return max(0.0, moment - beat)


def zombie_probe_due(record: Any, now: float, *, for_display: bool = False) -> bool:
    """Whether the DERIVED zombie-probe policy spends a probe on this record.

    ONE HOME for the gate, because two callers need the same answer: the
    classifier below decides whether to ask, and :func:`scan` needs the same
    decision UP FRONT so it can ask for the whole quiet set in one probe (see
    :func:`local_operator.procstate.process_samples`). A second copy of the
    ``HEARTBEAT_INTERVAL_S * 1.5`` rule would be exactly the drift this module's
    single-owner contract exists to prevent.

    An untrustworthy display timestamp takes the same batched identity
    check as a quiet owner. It can never prove PID reuse by itself.
    """
    age = heartbeat_age_s(record, now=now, for_display=for_display)
    return age is None or age > HEARTBEAT_INTERVAL_S * 1.5


def _birth_mismatch(sample: procstate.ProcessSample, scheme: str | None, token: str | None) -> bool:
    """Only a pair of canonical tokens measured the same way can prove reuse."""
    return (
        sample.is_birth(scheme, token) is False
        and procstate.valid_birth_token(scheme, token)
        and procstate.valid_birth_token(scheme, sample.birth)
    )


def _legacy_foreign_pid(
    record: SessionRecord, root: Path, sample: procstate.ProcessSample, now: float
) -> bool:
    """Display only. A pre-token discovery file can outlive a reboot and its lease.

    The kernel must name a different account AND a process born after the
    last publication. Neither an old wall time nor a different UID alone is
    enough. Require the exact start and both UIDs from the same native macOS
    sample, leaving a setuid process or a partial probe inconclusive. Check
    the file only for a plausible mismatch, never on fresh or tokenized rows.
    """
    start = sample.started_us
    uid = sample.real_uid
    if (
        type(record.pid) is not int
        or record.pid <= 0
        or type(start) is not int
        or type(uid) is not int
        or not 0 <= uid < 2**32 - 1
        or type(sample.effective_uid) is not int
        or uid != sample.effective_uid
        or type(record.started_at) not in (int, float)
        or type(record.heartbeat_at) not in (int, float)
        or not 0 < record.started_at <= record.heartbeat_at < start / 1_000_000 <= now
    ):
        return False
    try:
        info = record_path(record.pid, root).lstat()
    except OSError:
        return False
    # A fresh replacement on this PID path or a copied/backdated heartbeat
    # cannot corroborate the old record. Leave a full heartbeat timeout of
    # slack between its last write and the start of today's occupant.
    return (
        stat.S_ISREG(info.st_mode)
        and info.st_uid != uid
        and abs(info.st_mtime - record.heartbeat_at) <= HEARTBEAT_TIMEOUT_S
        and max(info.st_mtime, record.heartbeat_at) + HEARTBEAT_TIMEOUT_S < start / 1_000_000
    )


def _reused_session_pid(
    record: DiscoveryRecord,
    root: Path,
    sample: procstate.ProcessSample,
    *,
    for_display: bool,
    now: float,
) -> bool:
    """A quiet runtime's birth token can prove that a PID now belongs to a stranger.

    Discovery files survive a crash or reboot. Reuse the kernel sample that already
    answered the zombie question and the same birth-token contract as resume. The
    heartbeat only tells us WHEN to ask. Wall times alone cannot displace a
    real writer after clock changes or a coarse timestamp.
    """
    if not isinstance(record, SessionRecord) or not isinstance(sample.birth, str):
        return False
    sid = record.session_id
    if not isinstance(sid, str) or sid in ("", ".", "..") or Path(sid).name != sid:
        return False
    from local_operator.session_lease import LEASE_NAME, _read_claim

    # A successor can acquire and release the session lease while the old
    # PID file remains. Only absence permits relying on the publisher alone.
    # A torn, unreadable or contradictory lease leaves the owner in doubt.
    published = None
    if for_display and hasattr(record, "_publisher_birth"):
        publisher = record._publisher_birth
        if not isinstance(publisher, dict) or type(publisher.get("pid")) is not int:
            return False
        scheme, token = publisher.get("birth_scheme"), publisher.get("birth_token")
        if (
            type(record.pid) is not int
            or record.pid <= 0
            or publisher["pid"] != record.pid
            or not isinstance(scheme, str)
            or not isinstance(token, str)
            or not _birth_mismatch(sample, scheme, token)
        ):
            # A matching or unprovable publication stays wedged. No lease
            # read is needed on this path, including for a real quiet owner.
            return False
        published = (scheme, token)

    path = root / "sessions" / sid / LEASE_NAME
    try:
        claim = _read_claim(path, strict_identity=True, raise_missing=for_display)
    except FileNotFoundError:
        return for_display and (
            published is not None or _legacy_foreign_pid(record, root, sample, now)
        )
    # A successor's well-formed lease does not identify the legacy publisher.
    # Never override a matching PID, a torn lease, or conflicting typed tokens.
    if (
        for_display
        and published is None
        and claim.pid is not None
        and claim.pid > 0
        and claim.pid != record.pid
        and claim.generation
        and claim.birth_scheme == procstate.birth_scheme()
        and procstate.valid_birth_token(*claim.birth)
    ):
        return _legacy_foreign_pid(record, root, sample, now)
    if claim.pid != record.pid or not claim.generation:
        return False
    if published is not None:
        return published == claim.birth
    return _birth_mismatch(sample, *claim.birth)


def classify(
    record: DiscoveryRecord,
    *,
    now: float | None = None,
    check_zombie: bool | None = None,
    zombie: bool | None = None,
    sample: procstate.ProcessSample | None = None,
    session_root: Path | None = None,
    for_display: bool = False,
) -> Liveness:
    """The single owner of the ``live`` / ``wedged`` / ``stale`` vocabulary.

    Two facts, no more: pid liveness and heartbeat freshness.

    - ``stale`` — the original owner is gone. For a quiet session, callers
      holding a process ``sample`` and its ``session_root`` can prove PID reuse
      against its lease. Only observational callers (``for_display``) can use
      the publication alone after lease release, or corroborate a legacy
      publication with kernel account and start evidence. Automated rescue, deletion
      and other action gates still require the previous evidence.
    - ``wedged`` — the pid exists and the owner has not written a beat inside
      ``HEARTBEAT_TIMEOUT_S``. For display this includes an occupied PID
      with no trustworthy heartbeat time. **DEGRADED-RESPONSIVENESS EVIDENCE, and that is
      the whole of the claim.** The beat is authored by the runtime's own
      event loop, so for the in-process kinds a long turn, a starved
      scheduler or a loop parked in a blocking call produces exactly this
      reading while the process executes work — measured on this host at
      105.8 s and 205.8 s gaps against a 45 s timeout, with CPU time
      advancing. It is therefore NOT proof the process is dead, NOT proof its
      workload stopped, and NOT a diagnosis; every surface that renders it
      says the owner is not ANSWERING rather than that it is broken (see
      ``session.catalog.CatalogEntry.status`` and the wake supervisor's
      sentence).
    - ``live`` — the pid exists and the beat is fresh. The converse caveat
      applies: it says the owner reported recently, and nothing about whether
      its control socket is free this instant.

    The word ``wedged`` is kept as the STATE because ~15 call sites and the
    desktop catalogue's ``status.code`` branch on it, and a rename would
    change a wire value to restate a sentence; the honesty lives in the words
    a person reads, which is where it was missing.

    ``check_zombie=None`` derives the probe policy rather than making every
    caller restate it (a ``ps`` fork on macOS, so it is spent only where the
    answer changes what a user is told): probe when the heartbeat has already
    gone quiet, which is either an owner that stopped reporting or a process
    that died without being reaped. Pass a bool to force it.

    ``sample`` supplies zombie state and identity. ``zombie`` supplies
    only the ANSWER to the zombie question, for a caller that has already
    asked it: :func:`scan` asks ONCE for a whole quiet population, and a caller
    holding the answer must not be sent back for it one pid at a time. That is
    not a nicety — QA round 2 (Q5) measured the batch's ``True`` ("this pid is a
    zombie") arriving here as the POLICY ``check_zombie=True``, so every corpse in
    the population was re-probed with its own ``ps``: 201 forks per probe at 200
    zombie records and a 0.5 Hz doorbell, i.e. round 1's Q1 symptom on the
    sub-population whose owner is already gone. Pass the answer INSTEAD of the
    policy, never both. The signal-0 read below stays this function's own, so
    existence is always freshly checked; only the ``ps`` question the caller has
    already answered is skipped.
    """
    moment = time.time() if now is None else now
    age = heartbeat_age_s(record, now=moment, for_display=for_display)
    quiet = age is None or age > HEARTBEAT_TIMEOUT_S
    if sample is not None:
        zombie = sample.zombie
    if zombie is not None:
        alive = pid_alive(record.pid, check_zombie=False) and not zombie
    else:
        zombie_probe = (
            zombie_probe_due(record, moment, for_display=for_display)
            if check_zombie is None
            else check_zombie
        )
        alive = pid_alive(record.pid, check_zombie=zombie_probe)
    if not alive or (
        quiet
        and sample is not None
        and session_root is not None
        and _reused_session_pid(record, session_root, sample, for_display=for_display, now=moment)
    ):
        state: Literal["live", "wedged", "stale"] = "stale"
    elif quiet:
        state = "wedged"
    else:
        state = "live"
    return Liveness(state=state, pid_alive=alive, heartbeat_age_s=age or 0.0)


_CWDS: StatDirCache[tuple[str, str]] = StatDirCache(maxsize=1024)
_CWD_SNAPSHOT_TTL_S = 5.0
_CWD_SNAPSHOT_MAX_ROOTS = 32
_CWD_SNAPSHOT_LOCK = threading.Lock()
# Keyed by run_dir path -> (dir_stat_sig, monotonic_ts, by_session, pairs).
# Only session_id and cwd are cached; control_key is never retained.
_CWD_SNAPSHOTS: dict[
    str,
    tuple[StatSig, float, dict[str, str], list[tuple[str, str]]],
] = {}


def _invalidate_cwd_snapshot(directory: Path) -> None:
    """Drop the cached directory-level cwd snapshot for ``directory``."""
    dir_key = os.fspath(directory)
    with _CWD_SNAPSHOT_LOCK:
        _CWD_SNAPSHOTS.pop(dir_key, None)


def _cwd_snapshot(root: Path | None = None) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """Return ``(by_session, pairs)`` validated by ``run_dir``'s stat signature.

    Every write/unpublish in ``run_dir`` uses staged write + ``os.replace`` or
    ``unlink``, bumping the directory's ``mtime_ns``. Validating the directory's
    stat signature (plus a 5 s fallback TTL for coarse filesystems) turns
    per-session cwd lookups from an O(N) ``scandir`` + N ``stat``s into 1
    ``os.stat(run_dir)`` + O(1) dict lookup, without ever creating or reaping
    ``run_dir``.
    """
    directory = run_dir(root)
    dir_key = os.fspath(directory)
    try:
        dir_st = os.stat(dir_key)
    except OSError:
        if dir_key in _CWD_SNAPSHOTS:
            with _CWD_SNAPSHOT_LOCK:
                _CWD_SNAPSHOTS.pop(dir_key, None)
        return {}, []

    dir_sig = stat_sig(dir_st)
    now = time.monotonic()
    cached = _CWD_SNAPSHOTS.get(dir_key)
    if cached is not None and cached[0] == dir_sig and (now - cached[1]) < _CWD_SNAPSHOT_TTL_S:
        return cached[2], cached[3]

    def load(path: Path) -> tuple[str, str] | None:
        try:
            record = SessionRecord.from_json(json.loads(path.read_text()))
            return record.session_id, record.cwd
        except Exception:  # noqa: BLE001 — one entry costs itself, never its neighbours
            return None

    # No copies: a pair of strings cannot be changed by a caller.
    pairs = [found for _name, found in _CWDS.scan_entries(directory, load, copy_fn=None)]
    by_session: dict[str, str] = {}
    for sid, cwd in pairs:
        if sid not in by_session and cwd:
            by_session[sid] = str(cwd)

    with _CWD_SNAPSHOT_LOCK:
        _CWD_SNAPSHOTS[dir_key] = (dir_sig, now, by_session, pairs)
        if len(_CWD_SNAPSHOTS) > _CWD_SNAPSHOT_MAX_ROOTS:
            oldest_key = min(_CWD_SNAPSHOTS, key=lambda k: _CWD_SNAPSHOTS[k][1])
            _CWD_SNAPSHOTS.pop(oldest_key, None)

    return by_session, pairs


def recorded_cwds(root: Path | None = None) -> list[tuple[str, str]]:
    """``(session_id, cwd)`` of every readable record, in :func:`scan`'s order.

    What the records SAY, with no verdict on whether their owners run: a caller that
    acts on that must use :func:`scan`. ``scan`` opens and parses every file and signals
    every pid on each call; asked once per session by the library indexer for a folder
    name, that was the server's constant ``open``/``kill`` traffic. Here an unchanged
    directory costs one ``stat`` on ``run_dir`` (backed by per-file stat validation on
    miss): every write replaces the file, so both directory and file identities move.

    Only these two fields are cached. A record also holds its session's ``control_key``,
    which has no business outliving the read. Nothing is removed, and a record that
    cannot be parsed is skipped, as ``scan(reap=False)`` does.
    """
    return list(_cwd_snapshot(root)[1])


_DEFAULT_RECORDED_CWDS = recorded_cwds


def recorded_cwd_for_session(root: Path | None, session_id: str) -> str:
    """O(1) cached lookup of one session's recorded ``cwd``, or ``""`` when absent.

    Backed by the directory-mtime-validated snapshot cache (1 ``os.stat(run_dir)``
    plus a dict lookup on warm hits), never creates or reaps ``run_dir``, and
    never retains ``control_key``. Falls back to :func:`recorded_cwds` if a caller
    or test monkeypatched ``recorded_cwds``.
    """
    if recorded_cwds is not _DEFAULT_RECORDED_CWDS:
        for recorded_id, cwd in recorded_cwds(root):
            if recorded_id == session_id and cwd:
                return str(cwd)
        return ""
    return _cwd_snapshot(root)[0].get(session_id, "")


def display_records(scanned: list[tuple[T, str]]) -> list[tuple[T, str]]:
    """One representative per session for the catalogue and its change feed.

    Atomic files are named by PID, so neither PID order nor the last filename
    identifies a current owner. An occupied PID with a credible heartbeat
    outranks an occupied one with an unusable clock, even when the credible
    beat establishes a stall. Keep even a sole stale row for feed invalidation.
    Among credible owners prefer an answering one. A newer heartbeat breaks
    ties, then runtime start, then PID for deterministic handling of equal
    timestamps. This is a presentation rule, never a way to resolve conflicting
    writers. The CLI and roster retain every distinct process for diagnosis.
    """
    priority = {"live": 2, "wedged": 1, "stale": 0}
    now = time.time()

    def stamp(value: object) -> float:
        if (type(value) is int or type(value) is float) and 0 < value < math.inf:
            return value
        return 0.0

    def rank(pair: tuple[T, str]) -> tuple[bool, bool, int, float, float, float]:
        record, state = pair
        credible = heartbeat_age_s(record, now=now, for_display=True) is not None
        return (
            state != "stale",
            credible,
            priority.get(state, -1),
            stamp(record.heartbeat_at) if credible else 0.0,
            stamp(getattr(record, "started_at", None)),
            stamp(getattr(record, "pid", None)),
        )

    selected: dict[str, tuple[T, str]] = {}
    for pair in scanned:
        sid = getattr(pair[0], "session_id", None)
        if not isinstance(sid, str) or not sid:
            continue
        current = selected.get(sid)
        if current is None or rank(pair) > rank(current):
            selected[sid] = pair
    return list(selected.values())


def scan(
    root: Path | None = None,
    dirname: str = RUN_DIRNAME,
    parse: Callable[[dict[str, Any]], T] = SessionRecord.from_json,
    *,
    check_zombie: bool | None = None,
    reap: bool = True,
    unreadable_ttl_s: float = 0.0,
    strict: bool = False,
    for_display: bool = False,
) -> list[tuple[T, str]]:
    """Read every record in one namespace, classifying each as ``live`` /
    ``wedged`` / ``stale``.

    ``for_display`` enables discovery-only PID reuse evidence for listings
    and roster probes. Never use it for action eligibility (see :func:`classify`).

    - ``stale``: the owner is gone. A dead PID permits moving its record
      aside. A reused live PID may publish a replacement at any time, so
      its old record stays in place until the PID exits or republishes.
    - ``wedged``: pid alive but the owner has not reported for longer than
      the timeout. The daemon keeps the record and shows it degraded; the
      verdict's exact weight is :func:`classify`'s to state, and it is not a
      claim that the process is dead.
    - ``live``: pid alive and heartbeating.

    Unparseable records are deleted, not moved, when this call sweeps: a torn
    file has no pid to key a sidecar on and nothing an "why did this die"
    reader could use. ``reap=False`` leaves it alone too (see below).

    THE RESCUE IS ``except Exception``, PER ENTRY, and the list it replaced was a
    latent version of the round-1 BLOCKER one layer down (review round 2, MINOR 3).
    ``(OSError, ValueError, TypeError)`` covers every ``from_json`` in the tree
    today, but the contract this function offers is per record — one entry costs
    itself — and a parser that raised ``KeyError`` (the exact shape
    ``update._entries_in_directory`` was widened for) would walk out of here and be
    swallowed by the caller's outer handler, losing the WHOLE namespace's records
    rather than one. Measured with such a parser: the reader reported
    ``complete=False`` AND ``roots=[]``. The direction was safe — nothing was
    deleted that the missing roots had protected — but "held by a live session"
    went silent for every session, and the asymmetry with the other reader had no
    reason behind it.

    It stays the one implementation of the state rule — the tuple shape is
    deliberate, because ~15 call sites read it positionally and most want
    only the state. A caller that also wants the AGE asks the same record's
    :func:`classify` rather than widening this return type.

    ``parse`` is what makes the rule above usable by both namespaces without a
    second copy of it: generic classification requires only ``pid`` and
    ``heartbeat_at``. Only quiet session records additionally consult the
    lease named by ``session_id`` to detect PID reuse. The caller supplies the
    deserializer for its own type and gets its own type back. It defaults to
    the session record, which is what every existing caller means.

    A STALE RECORD IS EVIDENCE, SO IT IS REPLACED, NOT DESTROYED. This
    function is the daemon's discovery loop as well as `lop sessions`, so a
    caller that classified after its own sweep used to find the record already
    deleted and could only report "no cause determined" for a death whose
    cause was on disk a moment earlier. The move is a rename within the run
    directory, so it costs the same unlink it replaced; see
    :data:`REAPED_DIRNAME` for why the sidecar is invisible to discovery.

    TWO ADDITIVE SWITCHES, both keyword-only and both defaulting to what this
    function has always done, because one reader cannot pay for them and must
    not inherit them by accident:

    * ``check_zombie`` is handed straight to :func:`classify`. ``None`` keeps
      the classifier's DERIVED policy (probe only where the answer changes
      what a user is told), which is what every existing caller means; a
      caller that already knows its verdicts must match another reader's — the
      desktop feed's, which shares its rows with ``decorate_rows`` — passes it
      through rather than re-deciding it here. On the DERIVED path the probe is
      spent ONCE FOR THE WHOLE QUIET SET (:func:`local_operator.procstate.
      process_samples`): the policy is per record but the answer is per pid, and
      this function is the one place that has the population in hand, so a
      1 Hz reader over a hundred quiet records costs one fork rather than a
      hundred. The verdicts are the same ones the per-record probe returned,
      which is what keeps the batch an optimisation rather than a second rule.
    * ``reap=False`` is READER MODE: this function removes nothing at all.
      The default is the reaping behaviour every discovery caller wants; the
      desktop feed passes ``False`` because it is a READER that must leave
      ``run/mobile`` byte-identical, and a sweep running at 1 Hz on the feed's
      poller would unlink another process's evidence behind its back (see
      :data:`REAPED_DIRNAME` for why that evidence matters). It covers the
      proven-dead record — whose verdict comes back either way, because
      reaping is a SIDE EFFECT of the classification and never an input to it
      — and the unparseable file above, which is deleted only when this
      function was called to sweep, and only once it has outlived
      ``unreadable_ttl_s`` (see below). A record that is skipped is simply absent
      from the return value; the caller sees the same state it would have seen
      one sweep later, with nothing removed in between.
    * ``unreadable_ttl_s`` is the RETENTION WINDOW FOR A FILE THAT WILL NOT PARSE,
      and it defaults to ``0.0`` — delete on sight, which is what this function
      has always done and what ``run/mobile``'s discovery callers still want
      (review round 3, MINOR 2). ``run/serve``'s reaper passes
      :data:`REAPED_MAX_AGE_S` instead, so the SAME shape is treated the SAME way
      in both namespaces that have a reaper: ``run/host``'s torn boot record is
      kept for a day because "evidence is worth one look soon after it lands", and
      until this parameter existed the serve half of that finding deleted a
      seconds-old torn record at the first daemon boot, losing the one artifact an
      explanation would have started from. The other direction is not the smaller
      one either: the record this KEEPS pins the generation prune to
      "incomplete", and the same reaper clears it once the window is out.
    """
    # Strict is opt-in for consent: missing/unreadable inventories are unknown,
    # while a successfully read empty directory positively proves no records.
    config_root = root or config_dir()
    directory = run_dir(config_root, dirname)
    if not directory.is_dir():
        if strict:
            raise FileNotFoundError(directory)
        # A READ MUST NOT CREATE THE NAMESPACE IT READS (see :func:`run_dir`).
        # ``glob`` over an absent directory yields nothing, so this answers what
        # the caller would have got from an empty one, minus the mkdir — and it is
        # the rule ``server/utils/desktop_feed.py`` applied by hand (review round
        # 1, MAJOR 1 / QA Q2) now enforced where every scanner inherits it.
        return []
    out: list[tuple[T, str]] = []
    now = time.time()
    # PARSE FIRST, CLASSIFY AFTER, so the derived policy can ask about every
    # quiet pid in ONE probe (see the ``check_zombie`` note above). The order a
    # caller sees is unchanged — records come back in the same sorted order, and
    # a reaping scan still removes what it proves dead — because the two loops
    # walk the same sorted list.
    parsed: list[tuple[Path, T]] = []
    # Consent checks need a complete inventory; glob can hide unreadable roots.
    paths = directory.iterdir() if strict else directory.glob("*.json")
    for path in sorted(p for p in paths if p.suffix == ".json"):
        try:
            record = parse(read_record_payload(path, for_display=for_display))
        except Exception as exc:  # noqa: BLE001 — one entry costs itself, never its neighbours
            if strict:
                raise
            # READER MODE REMOVES NOTHING (see ``reap`` below), including a file
            # it could not parse: a reader that deleted what it could not read
            # would be the only mutator on this path, and the record is the one
            # artifact a later "why did this die" question is answered from.
            if reap and _unreadable_expired(path, now, unreadable_ttl_s):
                # THE FILE IS NAMED, and the exception type with it: this used to be
                # a silent unlink, so a record that failed to parse — including one
                # whose failure was OUR bug, now that the rescue above is
                # ``except Exception`` — left no trace of what went (review round 3,
                # MINOR 5). ``debug`` rather than ``warning`` because the boot path's
                # readers already WARN about the condition they can see; this is the
                # sweep's own record of what it took.
                logger.debug("removed unparseable record %s (%s)", path, type(exc).__name__)
                try:
                    path.unlink()
                except OSError:
                    pass
            continue
        parsed.append((path, record))
    # The zombie probe is the CLASSIFIER's policy, not this function's: it costs
    # a `ps` fork on macOS, so it is spent only on records whose heartbeat has
    # already gone quiet — a healthy runtime beats every 15 s, so a quiet stamp
    # means either an owner that stopped reporting or a process that died
    # without being reaped. That is exactly the case that used to report `live`
    # with 0B RSS for 45 s (round 3, U10), and it keeps the common path (every
    # session, every `lop` invocation) fork-free. The reaping stays HERE, because
    # it is this function's contract with its callers rather than a fact about
    # the record.
    #
    # Take the process identity from the SAME probe as the zombie answer.
    # Missing answers keep the per-record zombie fallback. Explicit cheap reads
    # and a population of fresh beats do not need any process-table sampling.
    samples: dict[int, procstate.ProcessSample] = {}
    if check_zombie is not False:
        quiet = [
            record.pid
            for _path, record in parsed
            if (check_zombie or zombie_probe_due(record, now, for_display=for_display))
            and pid_alive(record.pid)
        ]
        if quiet:
            samples = process_samples(quiet)
    session_root = config_root if dirname == RUN_DIRNAME else None
    for path, record in parsed:
        sample = samples.get(record.pid)
        verdict = classify(
            record,
            now=now,
            check_zombie=check_zombie,
            sample=sample,
            session_root=session_root,
            for_display=for_display,
        )
        # A birth mismatch makes the record stale, but a live holder could
        # republish between any final read and a rename of its PID path.
        # The sweep therefore remains strictly a dead-PID operation.
        if not verdict.pid_alive and reap:
            _reap_dead_record(directory, path, record.pid)
        out.append((record, verdict.state))
    return out


def reaped_dir(root: Path | None = None, dirname: str = RUN_DIRNAME) -> Path:
    """:func:`run_dir`'s sidecar, created 0700 on first use.

    For the WRITER path and for tests asserting retention. The reader
    (``attention._run_record_evidence``) intentionally does NOT call this: it
    opens the run directory it was pointed at and globs ``REAPED_DIRNAME``
    beneath it, because a READ must never create a directory on a machine whose
    only problem is that something died.
    """
    path = ensure_run_dir(root, dirname) / REAPED_DIRNAME
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    return path


def _unlink_quietly(path: Path) -> None:
    """Best-effort delete, the shape every reaper here ends in."""
    try:
        path.unlink()
    except OSError:
        pass


def _unreadable_expired(path: Path, now: float, ttl_s: float) -> bool:
    """Whether an unparseable record has outlived its retention window.

    The mtime IS the age, because a file that will not parse has no heartbeat and no
    start stamp to read one from — the same reasoning :func:`_prune_reaped` applies to
    the sidecar. A stamp in the FUTURE is expired rather than immortal (review round
    3, MINOR 1): ``os.utime``, a restore and clock skew produce one, and the count
    bound cannot catch it either, because it keeps the newest entries. An unreadable
    stat (the file went away under this sweep) is not expired — there is nothing to
    delete and nothing to age.
    """
    if ttl_s <= 0:
        return True
    try:
        age = now - path.stat().st_mtime
    except OSError:
        return False
    return age > ttl_s or age < 0


def _reap_dead_record(directory: Path, path: Path, pid: int) -> None:
    """Move one proven-dead record into the sidecar instead of deleting it.

    Best-effort in the same direction :func:`scan` always was: a sidecar that
    cannot be written (a full disk, a read-only root) falls back to the old
    delete, because failing the whole classification to preserve evidence
    would break `lop sessions` on exactly the machine under stress. The
    fallback loses the evidence, so it is the second choice, not the default.
    """
    sidecar = directory / REAPED_DIRNAME
    try:
        sidecar.mkdir(parents=True, exist_ok=True)
        os.chmod(sidecar, 0o700)
        # Keyed by pid like every record here, and REPLACED rather than
        # uniquified: two deaths of the same pid are two different processes,
        # and the newer one (a recycled pid) is the one the classifier is
        # being asked about.
        os.replace(path, sidecar / f"{pid}.json")
    except OSError:
        _unlink_quietly(path)
        return
    _prune_reaped(sidecar)


def _prune_reaped(directory: Path) -> None:
    """Keep the sidecar bounded by AGE first, then by COUNT.

    Age is applied first so a burst cannot evict today's evidence in favour of
    yesterday's; count still bounds a machine that dies faster than a day,
    keeping the newest :data:`REAPED_MAX_FILES`. Best-effort throughout — this
    runs inside a discovery sweep, and a listing must never fail over
    housekeeping.
    """
    try:
        entries: list[tuple[float, Path]] = []
        for path in directory.glob("*.json"):
            try:
                entries.append((path.stat().st_mtime, path))
            except OSError:
                continue
    except OSError:
        return
    cutoff = time.time() - REAPED_MAX_AGE_S
    fresh: list[tuple[float, Path]] = []
    for mtime, path in entries:
        if mtime < cutoff:
            _unlink_quietly(path)
        else:
            fresh.append((mtime, path))
    fresh.sort()
    for _, path in fresh[: max(0, len(fresh) - REAPED_MAX_FILES)]:
        _unlink_quietly(path)


class RecordPublisher:
    """A process's side of the contract: publish on start, heartbeat on a
    timer, unpublish on exit. Held by the runtime and by the ``serve`` daemon.

    **Where the write runs.** A record write is a mkdir, sometimes a ``flock``,
    a mkstemp, a chmod and a rename: seconds, not microseconds, on a host whose
    disk is saturated, and longer still while a relay restart holds the fence.
    With ``background=False`` (the default; the ``serve`` daemon calls it from a
    worker thread) :meth:`heartbeat` performs it on the calling thread. With
    ``background=True`` (the session runtime, whose callers ARE its event loops)
    :meth:`heartbeat` only applies the fields and hands the write to this
    publisher's one writer thread.

    **Ordering.** Fields are applied on the CALLER's thread, in call order, under
    ``_state``; every write, whoever performs it, serialises the record's
    CURRENT fields while holding ``_lock``. So the file can only move forward:
    there is no queued older payload that could land after a newer one, and a
    burst of transitions coalesces into the last state instead of a backlog.
    A caller that needs the bytes on disk before it proceeds (turn admission
    under the restart fence) waits on :meth:`settled`.

    Typed on the shared protocol rather than on ``SessionRecord`` because the
    daemon's record is not a session: this class touches the pid, the
    heartbeat and the payload, and nothing else. It stays non-generic — no
    caller reads a session-specific field off a publisher, and widening only
    the input is what keeps the two namespaces on one implementation.
    """

    def __init__(
        self,
        record: DiscoveryRecord,
        root: Path | None = None,
        dirname: str = RUN_DIRNAME,
        *,
        defer_publish: bool = False,
        background: bool = False,
    ) -> None:
        self.record = record
        self._dirname = dirname
        self._background = background
        # ``_state`` guards the record's fields, the counters and the waiters,
        # and is NEVER held across I/O: an event loop takes it on every
        # transition. ``_lock`` below is the I/O lock. Order: ``_lock``, then
        # ``_state``; nothing takes ``_lock`` while holding ``_state``.
        self._state = threading.Condition(threading.Lock())
        self._requested = 0
        self._written = 0
        self._waiters: list[tuple[int, Future[None]]] = []
        self._writer: threading.Thread | None = None
        # WRITES AND ``close`` SHARE ONE LOCK, and the pair is what lets a
        # failed boot promise "no publisher, no readable record": the rollback
        # in ``_serve`` runs ``close`` while a session thread can still be
        # inside a heartbeat that read ``_publisher`` before the attribute was
        # nulled. Unserialised, that write lands AFTER the unpublish and
        # re-creates the record with no publisher behind it (agent review
        # round 1, R1-1). Serialised, a writer either completes before the
        # unlink or finds ``_closed`` and skips — never both late.
        self._lock = threading.Lock()
        self._closed = False
        # RESOLVE THE DIRECTORY ONCE, HERE, and use that resolution for the
        # rest of this publisher's life. ``root=None`` means "whatever
        # ``config_dir()`` says now", and ``config_dir()`` deliberately reads
        # the environment on every call (see its docstring: tests re-point it
        # after import) — so leaving ``self._root`` as None made every later
        # ``heartbeat``/``close`` re-resolve it. A runtime that outlived its
        # own config dir then rewrote its record into whatever directory was
        # current at that moment, and deleted THAT file on close, leaving its
        # own record behind: records are keyed by pid alone, so the file it
        # clobbered belonged to a different session. Measured in this suite,
        # where the autouse fixture hands every test a fresh HOME: a runtime
        # whose shutdown landed after the NEXT test had started removed that
        # test's record, which is how two unrelated tests read "no session
        # matches <name>" and "the record still says started=False".
        #
        # Pin the CONFIG dir rather than the run dir so ``root`` keeps meaning
        # what every caller already passes.
        self._root = root if root is not None else config_dir()
        # The path is named whether or not the write happens here, so a
        # deferred publisher still hands callers that print or dial it
        # (``RuntimeServer.record_path``) the file it will own.
        self.path = record_path(record.pid, self._root, self._dirname)
        # ``defer_publish`` is for the caller that must INSTALL this instance
        # before the record may become readable; publishing from here would
        # put a readable file on disk ahead of that installation. See
        # :meth:`publish` for the window that ordering closes.
        if not defer_publish:
            publish(record, self._root, self._dirname)

    def publish(self) -> None:
        """Write this publisher's record NOW — first time or again.

        The deferred half of the constructor, for the caller that must not let
        the record become READABLE before it can install this instance. The
        session runtime writes through its publisher from other threads
        (``note_leaving``, ``set_record_started`` — via ``RuntimeServer.
        _republish``), and a write-through that lands while ``_republish``
        still sees no publisher is applied to the record object and then lost
        to every reader: the file on disk keeps its earlier state until the
        next 15 s heartbeat. The constructor's own publish made that window
        real — the file was readable BEFORE the installer's assignment — so
        the record could be read (and a write-through silently no-op behind
        it) with a pre-write file in hand; that is the intermittent CI failure
        this deferral removes — the cold-join arm
        (``test_a_draining_session_hands_a_cold_facade_its_canonical_sync``)
        read ``leaving == ''``, and ``test_started_survives_the_republish``
        read ``started`` False.

        With the write owned by the caller, the invariant is total: a readable
        record implies the publisher is installed, so a write-through can
        never no-op against a record that has already been read.

        A CLOSED publisher writes nothing (see :meth:`close`): an unpublish
        that raced a write must win, or the record the unpublish removed
        would reappear behind a publisher the process no longer holds.
        """
        with self._state:
            self._requested += 1
        self._write_current()

    def _write_current(self) -> None:
        """Write the record's current fields. Raises what the write raised."""
        with self._lock:
            covered = 0
            try:
                with self._state:
                    if self._closed:
                        return
                    covered = self._requested
                    # STAMPED WITH THE SNAPSHOT, not after the fence or the disk
                    # let the write through: the beat is evidence that the owner
                    # was reporting THEN, and a write that waited a minute must
                    # not claim the owner was alive at the end of it.
                    self.record.heartbeat_at = time.time()
                    # Inside the ``try``: a record that cannot be serialised is a
                    # failed attempt like any other, and must release its waiters.
                    payload = self.record.to_json()
                # The fence is chosen from the SNAPSHOT, so a payload that says
                # busy is always written under it even if the live record moves
                # on meanwhile (that move has its own request, written next).
                with _admission(self._root, busy=bool(payload.get("busy"))):
                    _write_record(self.record.pid, payload, self._root, self._dirname)
            finally:
                self._settle(covered)

    def _settle(self, covered: int) -> None:
        """Release waiters whose requests ``covered`` reached an ATTEMPT.

        Failure settles too: the synchronous path never retried either, and a
        full disk must not park a turn forever.
        """
        with self._state:
            self._written = max(self._written, covered)
            due = [future for goal, future in self._waiters if goal <= self._written]
            self._waiters = [entry for entry in self._waiters if entry[0] > self._written]
        for future in due:
            future.set_result(None)

    def settled(self) -> Future[None]:
        """Resolves once every update applied so far has been written (or refused).

        ``await asyncio.wrap_future(...)`` from a loop, ``.result()`` from a
        thread. Marked running at birth so an awaiting task's cancellation
        cannot cancel it under the writer, which would then raise resolving it.
        """
        future: Future[None] = Future()
        future.set_running_or_notify_cancel()
        with self._state:
            if self._written < self._requested and not self._closed:
                self._waiters.append((self._requested, future))
                return future
        future.set_result(None)
        return future

    def _writer_loop(self) -> None:
        """The one background writer: parked on the condition, never polling."""
        serve_qos = sys.modules.get("local_operator.server.serve_qos")
        promote = getattr(serve_qos, "prioritize_worker_thread", None)
        if callable(promote):
            promote()
        while True:
            with self._state:
                while self._written >= self._requested and not self._closed:
                    self._state.wait()
                if self._closed:
                    return
            self._attempt_write()

    def _attempt_write(self) -> None:
        """One background-mode write: a failure is logged, and the next beat heals it."""
        try:
            self._write_current()
        except Exception:  # noqa: BLE001 — a missed record write is self-healing
            logger.debug("background record write failed", exc_info=True)

    def _ensure_writer(self) -> bool:
        """Start the writer thread if there is none; ``False`` when it cannot start.

        Called under ``_state``. ``_writer`` is assigned only AFTER ``start()``
        returned: an instance that never ran would be notified for ever, so the
        record would freeze and :meth:`settled` (which turn admission awaits
        while holding the restart fence) would never resolve. A host out of
        threads or memory is asked again on the next update.
        """
        if self._writer is not None:
            return True
        # A parked thread for the publisher's life rather than one per write
        # (``Thread.start`` waits for the new thread to be scheduled) or a shared
        # pool (a pool full of slow work would delay the busy bit). Daemon:
        # exiting never waits on a beat, exactly as a beat never outlived the loop.
        writer = threading.Thread(target=self._writer_loop, name="lop-record-writer", daemon=True)
        try:
            writer.start()
        except (RuntimeError, MemoryError):
            logger.warning("record writer thread could not start; writing inline", exc_info=True)
            return False
        self._writer = writer
        return True

    def heartbeat(self, **updates: object) -> None:
        """Rewrite the record with fresh liveness plus any changed fields
        (model switch, conversation rename, new session id after /resume).

        Skips entirely once :meth:`close` has run — the skip and the lock
        together are what ``RuntimeServer``'s failed-boot rollback relies on
        while a session thread can still be inside a write it read the
        publisher for.

        On a ``background`` publisher this returns once the fields are applied
        and the write is requested; see the class docstring.
        """
        with self._state:
            if self._closed:
                return
            for key, value in updates.items():
                if hasattr(self.record, key):
                    setattr(self.record, key, value)
            self._requested += 1
            if self._background and self._ensure_writer():
                self._state.notify()
                return
        if self._background:
            # No thread to hand the write to. Slow on this caller's loop, but a
            # record that says idle during a turn lets a restart kill the turn.
            self._attempt_write()
        else:
            self._write_current()

    def close(self) -> None:
        """Unpublish this publisher's record and refuse further writes.

        Idempotent, and best-effort like the unpublish itself (a missing file
        is fine). Takes the write lock so a heartbeat already in flight either
        completes before the unlink or — not yet started — sees ``_closed``
        and skips: no write lands after this returns, which is what keeps "no
        publisher, no readable record" true for the failed-boot rollback that
        runs while a session thread may still hold this instance (agent review
        round 1, R1-1).
        """
        with self._lock:
            with self._state:
                self._closed = True
                self._state.notify_all()
            unpublish(self.record.pid, self._root, self._dirname)
        # Nothing further will be written, so nobody may keep waiting for it.
        self._settle(self._requested)
