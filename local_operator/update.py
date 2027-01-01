"""PyPI-facing updater for the installed ``local-operator`` distribution.

WHY THIS EXISTS
---------------
End users install from PyPI (``uv tool``, pipx, or pip). They need one
command that upgrades whatever they actually have, without being pointed at
``lop-update`` — that script archives local git ``main`` into the uv-tool
env, which is the opposite audience.

"Latest" is the newest readiness-checked release observed by the existing
project JSON / simple-file / conditional exact-release discovery graph (see
:func:`_fetch_pypi_read`), compared to the installed distribution version
— but only once that release is DOWNLOADABLE (see
:func:`_ready_pypi_version`): PyPI names the version before its files finish
uploading, and advertising that window sends the installer after artifacts
that do not exist yet. That is the same source the splash version row and
``lop --version`` already use. A second version channel (git tags,
``lop-update``, a pin file) would diverge from what the running process
reports.

WHY THE CACHE
-------------
The splash paints immediately and a background probe fills an optional ``!``
row. Hitting PyPI on every launch would stall a flaky network under the first
frame and turn a quiet check into a toast. Modelled on
``model/catalogue.py``: fresh cache skips the network, a stale copy is kept
when the fetch fails, and a total miss is ``None`` — never an error the user
has to dismiss. The probe is news, not a prerequisite, so it must not compete
with the credentials-fallback line.

``/update`` and ``lop update`` bypass the TTL (they need a live answer) but
still rewrite the cache so the next splash is free. Discovery preserves the
background cache fallback on outage; the explicit CLI rejects that fallback
before claiming freshness or entering an installer/service stage.
"""

from __future__ import annotations

import csv
import errno
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from dataclasses import field as dataclass_field
from dataclasses import replace
from enum import Enum
from functools import wraps
from importlib.metadata import (
    Distribution,
    PackageNotFoundError,
    PathDistribution,
    distribution,
    distributions,
    version,
)
from pathlib import Path
from typing import (
    Any,
    Callable,
    Iterable,
    Iterator,
    Literal,
    Mapping,
    ParamSpec,
    Sequence,
    TypeVar,
)
from urllib.parse import urlparse
from urllib.request import url2pathname

from local_operator import install_transaction, launchd, procstate
from local_operator.atomic_files import atomic_symlink, atomic_write_bytes, is_link
from local_operator.helpers import retention_label

# Re-exported, not defined here: the CLI parser needs this one int to render
# ``--keep``'s ``%(default)s`` on EVERY invocation, and reading it from this
# module dragged ``ssl``/``urllib.request``/``http.client`` onto every ``lop``
# start. The value's documented home is now ``local_operator.install_defaults``,
# a stdlib-only module; every existing consumer of the name here is unaffected.
# The ``as`` spelling is what marks this as a deliberate re-export rather than
# an unused import.
from local_operator.install_defaults import DEFAULT_AUTO_PRUNE_GENERATIONS
from local_operator.install_defaults import (
    DEFAULT_KEEP_GENERATIONS as DEFAULT_KEEP_GENERATIONS,
)
from local_operator.install_defaults import STABLE_ROOT_RELATIVE
from local_operator.interpreter import SAFE_PATH_FLAG
from local_operator.procstate import PLATFORM_LABEL

logger = logging.getLogger(__name__)

#: Same cache root the model catalogue uses, so there is one place to clear.
_CACHE_DIR = Path("~/.local-operator/cache")
_CACHE_NAME = "pypi-local-operator.json"

#: The distribution name this module installs and inspects. Named once because
#: the generation reader resolves it by NAME out of a foreign tree's
#: ``site-packages`` rather than by importing it.
DISTRIBUTION_NAME = "local-operator"

#: Six hours. Shorter re-fetches on every other launch for a number that
#: moves on the order of days; a day would hide a release the user just
#: saw announced. The splash worker runs once per process, so the TTL is
#: for the *next* launch, not for keystrokes.
TTL_S = 6 * 60 * 60

PYPI_JSON_URL = "https://pypi.org/pypi/local-operator/json"

#: The per-VERSION document: a different endpoint on the same API, and the
#: classifier that decides ``--from-snapshot``'s route asks this one rather
#: than the full index — it already knows the version it is asking about, and
#: the full document is ~1.3 MB and grows with every release.
PYPI_VERSION_JSON_URL = "https://pypi.org/pypi/local-operator/{version}/json"

#: The PEP 691 JSON simple index: the page uv itself resolves against, and a
#: DIFFERENT Fastly object from :data:`PYPI_JSON_URL`, so the two go stale
#: independently. :func:`_fetch_pypi_read` cross-checks the project document
#: against it because a client cannot bust PyPI's edge cache for the project
#: document (see the CDN-lag note there).
PYPI_SIMPLE_URL = "https://pypi.org/simple/local-operator/"
_SIMPLE_JSON_ACCEPT = "application/vnd.pypi.simple.v1+json"

#: Short enough that a hung PyPI cannot stall a splash worker across the
#: TUI suite; long enough for a slow but living mirror.
_FETCH_TIMEOUT_S = 5.0


class InstallKind(str, Enum):
    UV_TOOL = "uv-tool"
    PIPX = "pipx"
    PIP = "pip"
    EDITABLE = "editable"
    UNKNOWN = "unknown"


# One error identity lets primitive transaction refusals reach existing CLI/TUI
# handlers without circular imports or a traceback from an ordinary conflict.
UpdateError = install_transaction.InstallTransactionError


class PublicationError(UpdateError):
    """PyPI's live answer disagrees with the release this run set out to install.

    A CLASS because the update report says ``kind: publication`` for exactly
    this cause: the index knows the version but its project document (or the
    version it calls latest) has not caught up yet, which is a propagation
    window rather than a network fault. :func:`_fresh_publication` raises it
    after its bounded re-read; nothing else does.
    """


class PublicationFetchError(UpdateError):
    """PyPI could not be READ at the publication gate at all.

    The sibling of :class:`PublicationError`, and a different fact: ``None``
    from a fetch means "no answer" as well as "no version", and only the read
    object can tell them apart (:func:`_fetch_pypi_read`). A transport fault is
    ``kind: network`` and is refused immediately — waiting 10 s for a cached
    version that a dead route will never return is not a retry, it is a delay.
    """


class LayoutRefusal(UpdateError):
    """This platform/install cannot finish the generation layout; nothing ran.

    Structural for the same reason as the two above: the report's ``kind`` is
    ``refused`` (the updater declined), never ``network``/``unknown`` — and the
    gate is raised before any install step, so the step must say
    ``environment``.
    """


#: The stages the frozen failure report may name, in the order a healthy run
#: reaches them. ``lock`` is a stage only in the sense that no stage ran — a
#: writer held the root — and ``report`` covers a failure while assembling the
#: report itself. The vocabulary is FROZEN with the schema token above.
_UPDATE_STEPS = (
    "check",
    "publish",
    "download",
    "environment",
    "install",
    "promote",
    "services",
    "lock",
    "report",
)

#: The cause vocabulary. ``unknown`` is the honest fallback: a failure the
#: updater cannot attribute is still reported, with the step that was running.
_UPDATE_FAILURE_KINDS = (
    "network",
    "publication",
    "lock",
    "disk",
    "ownership",
    "serve",
    "refused",
    "unknown",
)

#: How many times the publish step re-reads PyPI's live version before it
#: refuses, and how long it waits between reads.
#:
#: THE MEASURED FAILURE (2026-10-24): 0.89.0's wheels landed on PyPI at
#: 20:38:40-20:38:45Z. A `lop update` at 20:42:08Z built the 0.89.0 candidate
#: correctly and then refused because the project-JSON endpoint (CDN-cached,
#: unlike the files) still named 0.88.4; a second attempt at 20:42:26Z refused
#: identically, and the attempt that worked ran at 20:43:22Z. So the stale
#: answer persisted for at least 74 s after the first refusal (and at most
#: ~4 m 42 s after upload).
#:
#: WHAT THIS BOUND DOES AND DOES NOT DO: three reads ~5 s apart cover 10 s of
#: that 74 s window, so they NARROW it — a press near the end recovers without
#: a second command — and do not close it. A healthy run pays nothing (the
#: first read agrees, no sleep happens), and an exhausted bound still refuses
#: in the same sentence.
_PUBLICATION_CONFIRM_ATTEMPTS = 3
_PUBLICATION_CONFIRM_DELAY_S = 5.0

#: Indirection so a test can replace the wait without patching the global
#: ``time.sleep`` (which any concurrent thread also calls).
_sleep = time.sleep


class _UpdateProgress:
    """The structural stage tracker for ONE update run in ONE thread.

    The failure report must say which stage failed without inferring it from
    the messages already printed (the 2026-10-24 modal proves that inference
    loses to unrelated chatter). Each stage boundary assigns :attr:`step`
    where the work actually starts, so the value at raise time is the last
    stage entered, not a guess made afterwards.

    THREAD-LOCAL because the TUI's update worker and a CLI run can share this
    module in one process, and a report must describe its own run.
    """

    __slots__ = ("step", "install_version", "target")

    def __init__(self) -> None:
        self.step = "check"
        self.install_version = ""
        self.target = ""


_PROGRESS = threading.local()


def _progress() -> _UpdateProgress:
    state = getattr(_PROGRESS, "state", None)
    if state is None:
        state = _PROGRESS.state = _UpdateProgress()
    return state


def _begin_update(*, install_version: str = "") -> _UpdateProgress:
    """Start a run's tracker at ``check``; every failing exit reads this one."""
    state = _UpdateProgress()
    state.install_version = install_version
    _PROGRESS.state = state
    return state


def _reach(step: str) -> None:
    """Record that the run has ENTERED ``step``. Not a claim it finished."""
    _progress().step = step


def _note_versions(*, install_version: str | None = None, target: str | None = None) -> None:
    state = _progress()
    if install_version is not None:
        state.install_version = install_version
    if target is not None:
        state.target = target


def _causes(exc: BaseException | None) -> list[BaseException]:
    """``exc`` and every explicit cause/context behind it, nearest first.

    Wrappers in this module re-raise with ``from exc`` precisely so the
    original failure stays reachable; the classifier walks that chain instead
    of asking every raise site to name its own kind.
    """
    found: list[BaseException] = []
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        found.append(exc)
        exc = exc.__cause__ or exc.__context__
    return found


def _classify_failure(step: str, exc: BaseException | None) -> str:
    """The frozen ``kind`` for a failure, from the exception source and stage.

    A small table, deliberately: the exception class is checked first (lock and
    publication have dedicated classes), then the errno family, then the stage
    as the last structural signal. ``unknown`` is returned rather than inventing
    a cause the updater cannot support.
    """
    chain = _causes(exc)
    for candidate in chain:
        if isinstance(
            candidate, (install_transaction.LockBusy, install_transaction.LockUnsupported)
        ):
            return "lock"
        if isinstance(candidate, PublicationError):
            return "publication"
        if isinstance(candidate, PublicationFetchError):
            return "network"
        if isinstance(candidate, LayoutRefusal):
            return "refused"
    for candidate in chain:
        if isinstance(candidate, PermissionError):
            return "ownership"
        if isinstance(candidate, OSError) and candidate.errno in (errno.ENOSPC, errno.EDQUOT):
            return "disk"
        if isinstance(candidate, OSError) and candidate.errno in (errno.EACCES, errno.EPERM):
            return "ownership"
    if step == "check":
        return "network"
    if step == "publish":
        return "publication"
    if step == "download":
        return "network"
    if step == "services":
        return "serve"
    return "unknown"


def _failure_code(exc: BaseException | None) -> str | None:
    """Keep persistent recovery pressure typed through installer wrappers.

    ``kind`` is frozen for old desktop readers. An optional code lets new ones
    distinguish a protected full recovery store from a retryable unknown cause,
    without parsing English error text or claiming the records are recoverable.
    """
    for candidate in _causes(exc):
        if isinstance(candidate, install_transaction.RecoveryCapacityError):
            return candidate.code
    return None


def _failure_step(step: str, kind: str) -> str:
    """A lock failure names ``lock``; every other stage keeps its own name."""
    return "lock" if kind == "lock" else step


def _installed_version_or_empty() -> str:
    """The version this install names right now, or ``""`` if it cannot say.

    A report is emitted on a failing path; a second failure while measuring it
    must not replace the first one with a traceback.
    """
    try:
        return installed_version()
    except Exception:  # noqa: BLE001 — a report must still be emitted
        return ""


def _failure_payload(
    *,
    step: str,
    kind: str,
    exit_code: int,
    error: str,
    detail: str = "",
    install_version: str | None = None,
    target: str | None = None,
    failure_code: str | None = None,
) -> dict[str, Any]:
    """The frozen ``update.report.v1`` failure shape, built in ONE place.

    ``install_version``/``target``/``serve``/``daemons`` are present even on a
    failure because the desktop parser validates them on every report; ``serve``
    and ``daemons`` are empty because no census was taken, not because none
    exists.
    """
    state = _progress()
    return {
        "update_report": {
            "schema": _UPDATE_REPORT_SCHEMA,
            "ok": False,
            "install_version": (
                install_version
                if install_version is not None
                else state.install_version or _installed_version_or_empty()
            ),
            "target": target if target is not None else state.target,
            "serve": [],
            "daemons": [],
            "failure": {
                **({"code": failure_code} if failure_code is not None else {}),
                "step": _failure_step(step, kind),
                "kind": kind,
                "exit_code": int(exit_code),
                "error": error,
                "detail": detail,
            },
        }
    }


def _emit_update_failure(
    *,
    step: str,
    kind: str,
    exit_code: int,
    error: str,
    detail: str = "",
    install_version: str | None = None,
    target: str | None = None,
    failure_code: str | None = None,
) -> None:
    """Emit the ONE machine-readable failure line, last on stdout.

    Mirrors :func:`_emit_update_report`: JSON, one line, ``flush=True``, so the
    desktop app's per-line ``json.loads`` consumer sees it after the human
    sentences and before the process exits.
    """
    payload = _failure_payload(
        step=step,
        kind=kind,
        exit_code=exit_code,
        error=error,
        detail=detail,
        install_version=install_version,
        target=target,
        failure_code=failure_code,
    )
    print(json.dumps(payload, separators=(",", ":")), flush=True)


def _fail(
    step: str,
    kind: str,
    sentence: str,
    *,
    detail: str = "",
    exit_code: int = 1,
    target: str | None = None,
    human: str | None = None,
    failure_code: str | None = None,
) -> int:
    """Print the human refusal, emit the frozen failure report, return ``code``.

    ONE call so a new failing exit cannot print a sentence and forget the
    machine-readable half, which is the defect this change exists to end.

    ``human`` carries the console text when it differs from the report's one
    sentence: ``error`` must be ONE sentence (it is what the modal shows), while
    the terminal keeps every line the pre-existing refusal printed — a remedy
    the reader was already being given is not dropped to fit the contract.
    """
    print(human if human is not None else sentence, file=sys.stderr)
    _emit_update_failure(
        step=step,
        kind=kind,
        exit_code=exit_code,
        error=sentence,
        detail=detail,
        target=target,
        failure_code=failure_code,
    )
    return exit_code


#: Bound the child so a hung ``launchctl kickstart`` cannot stall the
#: successful-upgrade path. The daemon itself is not waited on.
_MOBILE_RESTART_TIMEOUT_S = 60.0

#: Bound on the child that repairs the supervised daemons' plists. Larger than
#: a quick bounce because it is one child doing the other daemons' plists,
#: each with a bootout/bootstrap pair; still bounded so a hung ``launchctl``
#: cannot stall a successful upgrade.
_DAEMON_REFRESH_TIMEOUT_S = 60.0

#: The whole daemon-refresh stage's budget, when the services child and the
#: mobile unit run concurrently (:func:`refresh_daemons_after_upgrade`).
#:
#: ONE stage, ONE deadline — and it SHORTENS the per-child bounds rather than
#: replacing them. Each unit's own bound (60 s for the child that rewrites
#: plists, 60 s for the mobile half) stays the bound a standalone caller gets;
#: the stage only ever gives a unit what is left of the shared budget, so a
#: wedged child still lands on the SAME kill-and-report path its own bound
#: uses (:func:`_bound_fired_sentence`), just sooner.
#:
#: Raised from 30 s to 75 s so under heavy host load (100+) healthy refresh
#: workers rewriting launchd plists and bouncing daemons are not prematurely
#: SIGKILLed at 30 s before their hand-off/completion settles. A child slower
#: than its hand-off margin still hands its restart to a watched background
#: worker before this bound can kill it (see ``_hand_off_when_slow``); the real
#: hang protection is the per-unit background bound
#: (:data:`_SERVICES_BACKGROUND_BOUND_S`, :data:`_MOBILE_BACKGROUND_BOUND_S`).
_STAGE_DEADLINE_S = 75.0

#: The floor a stage-driven unit's subprocess bound may be shortened to. A
#: stage already past its deadline still gets one real second for its child's
#: kill and its sentence, rather than a zero timeout that can only be reported
#: as ``0s``.
_MIN_STAGE_BOUND_S = 1.0

# ---------------------------------------------------------------------------
# A SLOW RESTART IS HANDED OFF, NOT KILLED (2026-11-14, fix/update-daemon-refresh-budget)
#
# THE MEASURED FAILURE: on the operator's Mac `lop network restart` took 35 s and
# `lop mobile restart` 54 s, both succeeding. The stage above gives each refresh
# child at most :data:`_STAGE_DEADLINE_S` (30 s), and its parent's
# ``subprocess.run(timeout=...)`` SIGKILLs the child at that bound — so every
# update reported the service daemons and mobile "failed", and whatever the child
# had not yet reached (the relay's kickstart, the mobile bounce) never happened:
# the relay and mobile stayed on the OLD build until a hand restart.
#
# THE FIX LIVES IN THE CHILD, so it takes effect on the very update that installs
# it: the parent is the PRE-upgrade build, the child is the NEW wheel. The child
# (``update --refresh-daemons`` / ``--refresh-mobile``) no longer does the work in
# its own process. It starts a detached WATCHDOG (its own session, stdio on files,
# never on the parent's pipes), which runs the real work as a WORKER under a much
# larger per-unit bound. The child waits for the worker until the HAND-OFF time,
# which is safely inside the parent's bound:
#
# * the worker finished → its output and exit code are relayed byte-for-byte, so
#   a fast refresh reads exactly as it always did (and a real non-zero exit is
#   still "failed");
# * the worker is still going → the child reports every daemon it had not
#   finished as ``pending`` (``daemon_report:``), prints "still restarting —
#   finishing in the background", and exits 0. The parent never gets to kill it,
#   and the watchdog lets the worker finish and records the outcome;
# * the worker is WEDGED → the watchdog kills it at the unit's own background
#   bound and records ``failed`` (hang protection kept, just larger and per unit).
#
# ONE-RELEASE TRANSITION: the pre-upgrade parent that installs this release does
# not know ``pending``. A service daemon handed off is absent from its report (not
# ``failed``), but a handed-off MOBILE bounce exits 0, which that parent words
# "mobile daemon restarted" / ``refreshed`` while it is still running — no exit
# code can make it say otherwise. The child's own line says so on that update
# (see ``_hand_off_when_slow``); every later update reads ``pending``.
#
# The parent's own kill stays as the safety net for a child that cannot hand off
# (a downgrade to a wheel without this code, or a wedged launcher).
# ---------------------------------------------------------------------------

#: Env var marking the re-executed WORKER, so it runs the refresh body itself
#: instead of handing off again (a hand-off that recursed would never do work).
_REFRESH_ROLE_ENV = "LOCAL_OPERATOR_REFRESH_ROLE"

#: Env var carrying the wall-clock (``time.time()``) instant the child must hand
#: off by. Wall clock, not monotonic, because it crosses a process boundary and
#: ``time.monotonic``'s epoch is not promised to be shared between processes.
_REFRESH_HANDOFF_ENV = "LOCAL_OPERATOR_REFRESH_HANDOFF_AT"

#: When no hand-off time is passed — the PRE-upgrade parent that installs this
#: release knows nothing of it — the child hands off this long after
#: ``_run_refresh_child`` runs, i.e. AFTER its interpreter start and imports, which
#: have already come out of that parent's 30 s by then.
#: That parent kills its child at ``min(own bound, what is left of the 30 s
#: stage)``, measured from the stage start, before the child's interpreter
#: start and imports; 15 s leaves the other half of that budget for exactly those
#: (the whole stage used to take ~14 s on a healthy machine, see
#: :data:`_STAGE_DEADLINE_S`).
_REFRESH_HANDOFF_DEFAULT_S = 15.0

#: How far inside the parent's own kill bound the child is told to hand off.
#: Covers relaying the captured output and the interpreter's exit on a busy
#: machine; the hand-off itself is a file read and a few prints.
_REFRESH_HANDOFF_MARGIN_S = 5.0

#: The background (watchdog) bound on the SERVICES worker — the browser, tunnel,
#: wakes, relay and bridge repairs, which run concurrently inside it.
#: MEASURED: the slowest of them, a relay restart, took 35 s on the operator's
#: Mac (n=1, relayed by the lopdev manager 2026-11-14); a healthy stage was ~14 s.
#: 240 s is ~7x that observed worst, so the bound firing means wedged, not slow —
#: and it is still a bound, which is the hang protection a refresh must keep.
_SERVICES_BACKGROUND_BOUND_S = 240.0

#: The background bound on the MOBILE worker: its plist refresh, then the bounce
#: with ONE retry (:data:`_MOBILE_RETRY_DELAY_S`). MEASURED: one bounce took 54 s
#: on the operator's Mac (n=1, same source), so the honest worst is two bounces
#: plus the retry delay, ~110 s; 240 s is >2x that.
_MOBILE_BACKGROUND_BOUND_S = 240.0

#: How often the child looks for the watchdog's result while it waits. Short
#: enough that a fast refresh is not visibly delayed by the hand-off machinery.
_REFRESH_POLL_S = 0.1

#: How many finished background runs are kept per unit for ``lop services
#: status`` and post-mortems; older finished runs are pruned when a new one starts
#: so a machine that updates daily does not accrete log directories.
_REFRESH_RUNS_KEPT = 5

#: How long past its bound a run with no ``result.json`` may sit before it is
#: read as ABANDONED (its watchdog died: SIGKILL, logout, a full disk). After the
#: bound fires the watchdog only SIGKILLs and reaps the worker and writes one small
#: file — QA measured the record landing at the bound itself (PR #4004 QA R1, row
#: 4a: killed at 8.0 s on an 8 s bound) — so 60 s is far beyond any honest gap.
#: This is the BACKSTOP: a watchdog pid that is gone is read as abandoned at once;
#: the clock covers a pid the OS has since reused for something else.
_REFRESH_ABANDON_GRACE_S = 60.0

#: The watchdog, as a stdlib-only script run with ``python -I -c``. Stdlib-only
#: and inline ON PURPOSE: it must run whatever wheel is installed (an import of
#: this package could be a different build after a downgrade), and ``-I`` keeps a
#: stray ``json.py`` in the update's cwd from shadowing the stdlib. It owns the
#: worker's lifetime after the child has left: it waits up to the unit's bound,
#: SIGKILLs a wedged worker (the same kill ``subprocess.run`` gives a timed-out
#: child), and writes ``result.json`` atomically so a reader never sees half.
_REFRESH_WATCHDOG_SOURCE = r"""
import json, os, subprocess, sys, time
spec = json.loads(sys.argv[1])
run = spec["run_dir"]
record = {"unit": spec["unit"], "bound_s": spec["bound_s"], "started_at": time.time()}
try:
    env = dict(os.environ)
    env.update(spec["env"])
    out = open(os.path.join(run, "stdout.log"), "wb")
    err = open(os.path.join(run, "stderr.log"), "wb")
    worker = subprocess.Popen(
        spec["argv"], executable=spec["executable"], env=env,
        stdin=subprocess.DEVNULL, stdout=out, stderr=err,
    )
    record["worker_pid"] = worker.pid
    try:
        record["rc"] = worker.wait(spec["bound_s"])
        record["timed_out"] = False
    except subprocess.TimeoutExpired:
        worker.kill()
        worker.wait()
        record["rc"] = None
        record["timed_out"] = True
except Exception as exc:
    record["rc"] = None
    record["timed_out"] = False
    record["error"] = repr(exc)
record["finished_at"] = time.time()
tmp = os.path.join(run, "result.json.tmp")
with open(tmp, "w") as fh:
    json.dump(record, fh)
os.replace(tmp, os.path.join(run, "result.json"))
"""

#: One bounded retry for the mobile bounce, this long after the first attempt.
#:
#: THE MEASURED FAILURE THIS EXISTS FOR (2026-09-30): the bounce's ``launchctl
#: kickstart`` was refused once because a concurrent wave had the job
#: mid-bootout, and NOTHING retried it — the phone relay stayed on the old
#: build until a foreign repair wave happened to arrive ~4 minutes later. One
#: retry after a short pause rides out exactly that window; more retries would
#: only postpone the honest failure report.
_MOBILE_RETRY_DELAY_S = 1.0

#: The line prefix a refresh CHILD uses for its per-daemon machine-readable
#: outcome. It doubles as the completion marker of the announcement protocol:
#: the parent reads ``refreshing:`` lines (see :data:`_PROGRESS_PREFIX`) to
#: attribute a killed child, and a ``daemon_report:`` line for that daemon
#: proves its repair FINISHED. Dropped from human output like the
#: announcement lines are; parsed back out for the update report.
_DAEMON_REPORT_PREFIX = "daemon_report: "

#: The report line's schema token. FROZEN CONTRACT: the desktop app parses the
#: ``update_report`` line and keys its post-update verification off these
#: fields, so key names move only with a schema bump that names itself here.
_UPDATE_REPORT_SCHEMA = "update.report.v1"

#: The four machine-readable daemon states the report carries. Frozen like the
#: schema token: ``refreshed`` = this stage moved the daemon (or its LaunchAgent)
#: onto the new build; ``already`` = the stage left it alone and that is not a
#: failure (already current, absent, unaddressable from here, or deliberately
#: left stopped); ``failed`` = a repair was attempted and did not complete;
#: ``unsupervised`` = the mobile daemon runs with no LaunchAgent to bounce;
#: ``pending`` = the stage did not finish it — since 2026-11-14 also the word a
#: refresh child reports for a restart still running in the background (see
#: ``_hand_off_when_slow``). ``pending`` is never in the ``update_report``'s
#: daemon list (:func:`_emit_update_report` drops it), so the desktop app's
#: four-word contract is unchanged.
DaemonStatusKind = Literal["refreshed", "already", "failed", "unsupervised", "pending"]

#: The line the refresh CHILD prints before it repairs each daemon, and the prefix
#: the parent drops from a healthy run's output.
#:
#: WHY IT EXISTS. The bound above KILLS that child wherever it happens to be, and a
#: ``bootout`` the child had already issued is not undone by the kill: the daemon is
#: then STOPPED with a plist that already says it is current, which no later upgrade
#: repairs (the plist compares equal, so the repair is skipped). Measured 2026-09-20
#: against a real launchd job on macOS (``gui/501``, scratch label): the job left the
#: domain, the plist was rewritten to the new shape, and the upgrade's ONLY line was
#: *"warning: daemon refresh timed out"* — no daemon, no state, no recovery.
#:
#: The child is the only side that knows which daemon it had reached, so it says so
#: BEFORE each repair, on the stream the parent already captures (flushed, because a
#: killed child's pipe buffer is lost). The parent reads the LAST announcement out of
#: the killed child's output and names that daemon's state and that daemon's own
#: installer. It names no daemon of its own: a fifth supervised daemon must not go
#: unmentioned, and the parent cannot know where a killed child had got to.
_PROGRESS_PREFIX = "refreshing: "

#: Separates the daemon from its recovery command in an announcement.
_PROGRESS_SEPARATOR = " :: "

#: The supervised daemons a combined release must leave branded, as the plist
#: filenames that prove each one is installed. Labels are repeated here rather
#: than imported for the same reason ``_mobile_plist_path`` is: importing
#: ``mobile.install`` pulls Starlette into the updater, and this probe runs in
#: the CLI and in the TUI's update worker.
_DAEMON_PLIST_LABELS = (
    "com.local-operator.mobile",
    "com.local-operator.browser",
    "com.local-operator.tunnel",
    "com.local-operator.wakes",
    "com.local-operator.network",
    # The bridge connector (team bridge receiver) joined the supervised set when
    # it stopped being macOS-optional; it is listed here so the upgrade finds it
    # without importing an install module it may not have loaded.
    "com.local-operator.bridge-connector",
    # Opt-in VPN keep-alive supervisor; cheap not-installed no-op when disabled.
    "com.local-operator.vpn",
)

#: Whether this host's supervised daemons are launchd AGENTS, i.e. whether the
#: repair below can address them at all.
#:
#: The scan it guards reads ``~/Library/LaunchAgents``, a macOS layout: on Linux
#: the unit is a systemd ``--user`` unit and on Windows a scheduled task, and
#: neither lives there. Read ONCE into a named constant rather than inline in
#: the guard, so a test can flip the platform branch without patching
#: ``sys.platform`` process-wide (which is what an inline read would force, and
#: which leaks into any import that lands inside that window).
_DAEMONS_ARE_LAUNCHD_AGENTS = sys.platform == "darwin"

#: Whether this host can carry the operator-key key agent at all. Read ONCE for
#: the same reason as the constant above: the ``--from-snapshot`` route
#: classifier (:func:`classify_snapshot_install`) refuses the published wheel
#: off macOS, and its tests flip this constant rather than patching
#: ``sys.platform`` process-wide.
_HOST_IS_MACOS = sys.platform == "darwin"

#: Default loopback probe used only for the unsupervised warning. Must
#: match ``mobile.daemon.DEFAULT_PORT``; do not import that module here.
_MOBILE_HEALTHZ = "http://127.0.0.1:4098/healthz"

#: ``restarting``: the bounce was still running when the child handed it to its
#: background worker (``_hand_off_when_slow``) — slow, not failed.
MobileRefreshKind = Literal[
    "skipped", "restarted", "failed", "unsupervised", "already", "restarting"
]


@dataclass(frozen=True)
class MobileRefresh:
    """Outcome of the post-upgrade LaunchAgent bounce. Never an exception.

    ``lines`` carries any human sentence the CHILD produced that the summary
    should surface (today: the stale-LaunchAgent repair, which used to be
    printed by the plist child and now belongs to the mobile unit).
    """

    kind: MobileRefreshKind
    error: str = ""
    lines: tuple[str, ...] = ()


@dataclass(frozen=True)
class DaemonRefresh:
    """One daemon group's outcome, already rendered for the upgrade summary.

    Both callers (the CLI's ``lop update`` and the TUI's ``/update``) print the
    same sentences from this, so one outcome cannot be described two ways. The
    lines are rendered where the outcome is KNOWN — the mobile half from
    :class:`MobileRefresh`, the rest from the new wheel's own report — because
    only that side can tell a repaired plist from an untouched one.

    ``name`` is for the reader of a failure, not for printing: every sentence
    already names its daemon.
    """

    name: str
    lines: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    #: Machine-readable per-daemon outcomes, when the refresh that produced
    #: this entry knows them (the plist child's ``daemon_report`` lines, the
    #: mobile half's own kind). Feeds :func:`_emit_update_report`; empty is a
    #: valid value for callers that only render the human sentences.
    statuses: tuple[DaemonStatus, ...] = ()


@dataclass(frozen=True)
class DaemonStatus:
    """One supervised daemon's outcome, machine-readable.

    The vocabulary is :data:`DaemonStatusKind`'s and it is what the report's
    ``daemons[].status`` carries.

    ``reason`` (2026-11-17, update-parity fix A/B) is WHY a daemon is not
    ``refreshed``/``already`` — "its unit would stop the conversations it
    started", "move pending, retrying in the background". It used to be
    implicit, and the report's ``services[].reason`` was the literal ``""`` for
    every supervised row, so a node whose wakes supervisor sat two releases
    behind read ``central_services_complete: true`` with nothing to say why.
    Defaulted so every existing ``DaemonStatus(name, status)`` stays valid, and
    carried on the child's ``daemon_report:`` line as an EXTRA key a
    pre-upgrade parent's parser simply ignores.
    """

    name: str
    status: DaemonStatusKind
    reason: str = ""


@dataclass(frozen=True)
class ServeMove:
    """One live ``serve`` daemon's before/after, for the report line.

    ``instance`` is the serve RECORD's ``instance_id`` — the token minted once
    per daemon process (``server/app.py``) and republished under a new value
    only by a replacement of that process. It is the same token the reload
    machinery keys its own move-proof on (``services._await_relocations``),
    and it is read from the same record file the desktop app already reads for
    its boot-version check, so a before/after comparison of it proves a move
    on both sides of the contract. ``before`` is empty when the pid was not
    live when the stage started (a daemon that appeared mid-update), and
    ``moved`` is False then: there is no prior to compare against and the
    report must not claim a move it cannot see.
    """

    pid: int
    before: str
    after: str
    moved: bool
    instance: str


@dataclass(frozen=True)
class StageReport:
    """The structured half of one services-stage run, for the update report.

    Produced by :func:`_services_stage` and threaded to the process's single
    report emission; empty is the honest value for the paths that ran no
    stage (a refusal, ``--no-services``, or a caller that only wanted the
    human sentences).
    """

    serve: tuple[ServeMove, ...] = ()
    daemons: tuple[DaemonStatus, ...] = ()


@dataclass(frozen=True)
class DiscoveryView:
    """Bounded request observation: no arbitrary URLs, bodies or exceptions.

    Skipped views expose the existing early-return graph without adding probes.
    """

    view: Literal["project-json", "simple-json", "release-json"]
    outcome: Literal["ok", "http-error", "transport-error", "parse-error", "mismatch", "skipped"]
    status: int | None = None
    elapsed_ms: int = 0
    named_version: str | None = None


@dataclass(frozen=True)
class DiscoveryProvenance:
    """Observation only; background cache and installation policy stay intact."""

    route: Literal["pypi-discovery"] = "pypi-discovery"
    source: Literal["unknown", "live", "cache-ttl", "cache-fallback", "unavailable"] = "unknown"
    forced: bool = False
    live_attempted: bool = False
    cache_age_seconds: int | None = None
    selected_version: str | None = None
    selected_view: Literal["project-json", "project-releases", "release-json"] | None = None
    named_version: str | None = None
    wheel_policy: Literal["macos-universal2", "host-compatible"] | None = None
    readiness: Literal["unknown", "ready", "pending", "unavailable", "cached-ready"] = "unknown"
    wheel_filename: str | None = None
    fallback: Literal[
        "none", "project-unavailable", "simple-unavailable", "release-unavailable"
    ] = "none"
    views: tuple[DiscoveryView, ...] = ()


@dataclass(frozen=True)
class VersionCheck:
    installed: str
    latest: str | None
    behind: bool
    #: The version PyPI named whose files are not downloadable YET, when a
    #: live read proved exactly that. ``latest is None`` alone collapses two
    #: different facts — "PyPI could not be reached" and "PyPI answered, a
    #: release is still publishing" — and the front ends' sentences differ
    #: between them (UX round 1, M1), so the distinction travels here while
    #: the advertisement rule above keeps treating both as "do not offer".
    pending_version: str | None = None
    provenance: DiscoveryProvenance = DiscoveryProvenance()
    #: Live artifact evidence extracted from the same PyPI fetch that answered
    #: ``latest``, when available. Carried to :func:`perform_upgrade` /
    #: :func:`install_into_generation` so a single ``lop update`` reuses it
    #: within its ``fresh_until`` window instead of immediately re-fetching PyPI.
    publication_evidence: PublicationEvidence | None = dataclass_field(
        default=None, repr=False, compare=False
    )


@dataclass(frozen=True)
class BuildStamp:
    """One comparable build token: distribution version plus the git ref of
    the install, when ``lop-update`` recorded one.

    Two long-lived populations coexist on a developer host — viewer TUIs and
    the runtime processes they spawn — while ``lop-update`` replaces the
    on-disk install under them, often several times a day. Comparing what a
    process LOADED with what is on disk now is how that skew becomes visible
    instead of silent.

    The ref is the primary key and the version the fallback, because this
    host's common drift is a same-version rebuild: ``lop-update`` builds from
    ``main`` while ``pyproject.toml`` still names the last released version,
    so two genuinely different builds share one version string and only the
    recorded commit tells them apart. Installs with no ``.lop-source`` (PyPI
    wheels, pipx, editable checkouts) carry ``""`` and compare on version
    alone — dev-tree skew is out of scope by design.

    Frozen so a snapshot taken at process start cannot be mutated by the code
    that later compares against it.
    """

    version: str
    source_ref: str = ""

    def label(self) -> str:
        """How this build is named in a user-facing notice.

        ``0.49.0`` when there is no ref to disambiguate, ``0.49.0@4d3ce1d``
        when there is — short-form because a notice line is read, not copied,
        and seven characters is the length git itself abbreviates to.
        """
        base = self.version or "unknown"
        if not self.source_ref:
            return base
        return f"{base}@{self.source_ref[:7]}"


def installed_version() -> str:
    """Distribution version, or ``""`` when this interpreter has no install.

    Empty is the source-checkout case: there is nothing to compare to PyPI
    and :func:`install_kind` will refuse rather than guess.

    Install metadata is written ONCE and never refreshed when the version in
    ``pyproject.toml`` moves, so a checkout at 0.49.0 kept reporting the
    0.46.23 it had been installed at -- and the app showed that stale number to
    users in Settings > Updates (QA Q3 / UX U13).

    PRECEDENCE: the checkout's ``pyproject.toml`` when that checkout IS this
    install (an editable install, verified through ``direct_url.json`` by
    :func:`_editable_source_version`), otherwise the install metadata.

    Not a maximum. This used to take the HIGHER of the two, on the argument that
    both are stale in opposite directions -- metadata never moves with the tree,
    while a stray ``pyproject.toml`` declaring an older version produced a
    spurious "update available" (review round 2, MINOR-2) -- and that a maximum
    therefore failed in the SAFE direction.

    That argument only covers a stray NEWER file. A stray OLDER one drags the
    number DOWN, and there is no direction of ``max`` that protects against
    both, because the real defect was never the comparison: it was trusting a
    file whose relationship to the running code had not been established. On a
    real install a spawned child read a 0.51.0 checkout while running 0.51.5,
    and the maximum could not help -- the wrong input simply won or lost on
    magnitude.

    Once the source side is required to prove identity, the two are no longer
    rival guesses about one unknown: a matched checkout is the live version of
    the code that is executing and its metadata is a snapshot of an earlier
    state, so the checkout is authoritative outright and the ordering is
    irrelevant. When nothing proves identity there is only one input left.

    A packaged (non-editable) install has no editable ``direct_url.json``, so it
    reports its metadata exactly as before -- including when a checkout of this
    project is sitting in the working directory, which is the case that broke.
    """
    source = _editable_source_version()
    try:
        metadata = version("local-operator")
    except PackageNotFoundError:
        metadata = ""
    # ``source`` is non-empty only when the imported tree was proven to be this
    # install's editable source, so it describes the running code and wins
    # outright. No comparison: an older matched checkout is a real downgrade of
    # the code in memory, not a stale reading to be corrected upward.
    return source or metadata


def _editable_install_root() -> Path | None:
    """The source tree an EDITABLE install of this project points at, if any.

    PEP 610 records the origin of an editable install in ``direct_url.json`` as
    a ``file://`` URL with ``dir_info.editable`` true. That URL is the one piece
    of evidence that says which checkout the installed distribution actually
    resolves to, as opposed to which checkout merely happens to be lying around.

    ``None`` whenever this is not an editable install, the marker is missing, or
    the URL is not a readable local path — every one of which means "no checkout
    is authoritative here", which is the safe answer for the only caller.
    """
    data = _direct_url_payload()
    if data is None:
        return None
    dir_info = data.get("dir_info")
    editable = data.get("editable") is True or (
        isinstance(dir_info, dict) and dir_info.get("editable") is True
    )
    if not editable:
        return None
    url = data.get("url")
    if not isinstance(url, str) or not url.startswith("file:"):
        return None
    try:
        return Path(url2pathname(urlparse(url).path)).resolve()
    except (OSError, ValueError):
        return None


def _editable_source_version() -> str:
    """The checkout's ``pyproject.toml`` version — only when it IS the install.

    An editable install's ``dist-info`` is written once and never moves with the
    tree, so a checkout at 0.49.0 reported the 0.46.23 it was installed at and
    the app showed that stale number in Settings > Updates (QA Q3 / UX U13).
    Reading the adjacent ``pyproject.toml`` fixes that — but only if the file
    describes the code that is actually running.

    IDENTITY, NOT ADJACENCY. This previously trusted any ``pyproject.toml``
    sitting beside the imported package, on the reasoning that a released build
    has no adjacent project file and so could never read a stray one. That
    reasoning was false, and the failure was measured on a real install: a
    spawned child whose working directory was a checkout of this project
    imported THAT checkout (``-m`` puts the cwd on ``sys.path`` ahead of
    site-packages — the defect :mod:`local_operator.interpreter` now prevents),
    so ``Path(__file__)`` pointed into a tree the install had nothing to do
    with. A 0.51.5 install reported 0.51.0, and its stale ``*.egg-info``
    shadowed the real dist-info down to 0.49.3 as well.

    So the checkout wins only when ``direct_url.json`` names it as the editable
    source of the installed distribution. A stray tree — a scratch clone, a
    worktree that merely happens to be the cwd, a fixture — is now ignored, and
    the caller falls back to metadata that at least describes a real install.

    Still cheap and total: any doubt (no editable install, a mismatched root, an
    unreadable or unexpected file) returns ``""``, and nothing here may raise.
    """
    try:
        import tomllib

        # local_operator/update.py -> local_operator/ -> the checkout root.
        root = Path(__file__).resolve().parent.parent
        # The imported tree must BE the tree this install was made editable
        # from; adjacency alone proves nothing about which code is running.
        if root != _editable_install_root():
            return ""
        pyproject = root / "pyproject.toml"
        if not pyproject.is_file():
            return ""
        with pyproject.open("rb") as handle:
            project = tomllib.load(handle)["project"]
        if project.get("name") != "local-operator":
            return ""
        return str(project["version"])
    except Exception:  # noqa: BLE001 — a version readout must never raise
        return ""


def parse_version(value: str) -> tuple[int, int, int] | None:
    """``X.Y.Z`` or ``None``. No ``packaging`` — this project ships that shape.

    An unparseable side (a local ``0.28.0rc1``, a yanked extra) is treated as
    "not behind" by the caller: a banner we cannot defend is worse than none.
    """
    parts = value.strip().split(".")
    if len(parts) != 3:
        return None
    try:
        return int(parts[0]), int(parts[1]), int(parts[2])
    except ValueError:
        return None


def is_behind(installed: str, latest: str | None) -> bool:
    """True only when both sides parse and installed is strictly older."""
    if not installed or not latest:
        return False
    left = parse_version(installed)
    right = parse_version(latest)
    if left is None or right is None:
        return False
    return left < right


def default_cache_dir() -> Path:
    return _CACHE_DIR.expanduser()


def _cache_path(cache_dir: Path | None) -> Path:
    return (cache_dir or default_cache_dir()) / _CACHE_NAME


def _read_cache(path: Path) -> tuple[dict[str, Any] | None, float]:
    """Return ``(payload, age_seconds)``; ``(None, inf)`` when unusable.

    Corrupt and future-dated documents are missing, not raised: this is an
    optimisation store. A future timestamp treated as age-zero would pin the
    document forever after a clock skew (same rule as ``model/catalogue.py``).
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        payload = raw["payload"]
        fetched_at = float(raw["fetched_at"])
    except (OSError, ValueError, KeyError, TypeError):
        return None, float("inf")
    if not isinstance(payload, dict):
        return None, float("inf")
    age = time.time() - fetched_at
    if not (age >= 0):
        return payload, float("inf")
    return payload, age


def _umask() -> int:
    current = os.umask(0o022)
    os.umask(current)
    return current


def _write_cache(path: Path, payload: dict[str, Any]) -> None:
    """Atomic temp+rename, best-effort. A failed write must not fail the check."""
    fd: int | None = None
    tmp: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(dir=str(path.parent), prefix=f"{path.name}.", suffix=".tmp")
        fd, tmp = handle, Path(name)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            fd = None
            json.dump({"fetched_at": time.time(), "payload": payload}, stream)
        os.chmod(tmp, 0o644 & ~_umask())
        tmp.replace(path)
        tmp = None
    except OSError:
        pass
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


def _installer_wheel(entry: Any, version: str) -> bool:
    """True when one PyPI file entry is a wheel THIS host's installer takes.

    The acceptance rule is the installer's own, not a paraphrase of it:
    :func:`_fresh_publication` — the evidence ``lop update``'s generation
    install pins its download to — accepts on macOS only the universal2
    wheel (the one the signed key agent rides in, :func:`_is_macos_universal2_wheel`)
    and off macOS only a wheel whose parsed tags intersect ``sys_tags()``,
    in both cases non-yanked, served over https from files.pythonhosted.org
    with a SHA256 digest to pin. Round 1's any-wheel gate advertised in the
    inter-wheel window too (pure wheel landed, macOS wheel still uploading:
    offered on a Mac, refused by the installer). Reusing the same filename
    predicate on macOS and the same tag test off it is what makes "ready"
    here mean "the pinned install below would accept this release".
    """
    if not isinstance(entry, dict) or entry.get("packagetype") != "bdist_wheel":
        return False
    if entry.get("yanked"):
        return False
    url = entry.get("url")
    if (
        not isinstance(url, str)
        or urlparse(url).scheme != "https"
        or urlparse(url).hostname != "files.pythonhosted.org"
    ):
        return False
    digests = entry.get("digests")
    digest = digests.get("sha256", "") if isinstance(digests, dict) else ""
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        return False
    if _HOST_IS_MACOS:
        return _is_macos_universal2_wheel(entry, version)
    filename = entry.get("filename")
    if not isinstance(filename, str):
        return False
    from packaging.tags import sys_tags
    from packaging.utils import InvalidWheelFilename, parse_wheel_filename

    try:
        name, wheel_version, _, tags = parse_wheel_filename(filename)
    except InvalidWheelFilename:
        return False
    return (
        str(name).replace("-", "_") == DISTRIBUTION_NAME.replace("-", "_")
        and str(wheel_version) == version
        and bool(set(sys_tags()).intersection(tags))
    )


def _downloadable_wheel(files: Any, version: str) -> bool:
    """True when a PyPI file list carries the wheel this host can install.

    WHY THIS IS THE READINESS GATE: PyPI flips ``info.version`` when a
    release is created, before its files finish uploading (the publish
    workflow uploads the pure wheel and the macOS wheel in one sequential
    pass; the sdist is attached to the GitHub Release instead). A checker
    that reads only the version string therefore advertises a release the
    installer cannot yet download — the operator's 2026-10-12 report, where
    the update offer appeared and ``lop update`` exited 1 for 0.70.13
    minutes after publication. The file list in the SAME JSON document is
    the earliest signal that can agree with the installer — provided it
    asks for the wheel the installer would take (:func:`_installer_wheel`),
    not just any wheel. An sdist alone does not count: this project always
    publishes wheels, so an sdist-only moment is a release still mid-upload.
    """
    if not isinstance(files, list):
        return False
    return any(_installer_wheel(entry, version) for entry in files)


def _ready_pypi_version(payload: Any) -> str | None:
    """The payload's version, but only when that release is downloadable.

    ``urls`` is PyPI's file list for the latest release; ``releases`` is the
    fallback for payloads that omit it. A version with no downloadable wheel
    yet returns ``None``: "not ready" and "unknown" both mean do not
    advertise, and the next check re-reads rather than caching a premature
    verdict. The two stay distinguishable one level down
    (:func:`_fetch_pypi_read`), where the cache fallback and the front
    ends' sentences depend on telling them apart.
    """
    if not isinstance(payload, dict):
        return None
    info = payload.get("info")
    if not isinstance(info, dict):
        return None
    version_s = info.get("version")
    if not isinstance(version_s, str) or not version_s.strip():
        return None
    version_s = version_s.strip()
    if not _downloadable_wheel(payload.get("urls"), version_s):
        releases = payload.get("releases")
        files = releases.get(version_s) if isinstance(releases, dict) else None
        if not _downloadable_wheel(files, version_s):
            return None
    return version_s


def _named_pypi_version(payload: Any) -> str | None:
    """The version a PyPI document NAMES, ready or not. See VersionCheck."""
    if not isinstance(payload, dict):
        return None
    info = payload.get("info")
    if not isinstance(info, dict):
        return None
    version_s = info.get("version")
    if not isinstance(version_s, str) or not version_s.strip():
        return None
    return version_s.strip()


@dataclass(frozen=True)
class _PypiRead:
    """One live PyPI read, with "answered but not ready" kept distinct.

    ``answered`` is the B3 distinction: a document was read and the gate
    refused it (files still uploading, or since yanked), which is an
    authoritative "not this version" — not a transport failure, and it
    must not fall back to a stale ready cache the way an outage does.
    """

    version: str | None
    answered: bool = False
    named_version: str | None = None
    provenance: DiscoveryProvenance = DiscoveryProvenance()
    #: Live PyPI JSON payload that backed ``version``, kept so callers
    #: (:func:`check_latest`, :func:`_fresh_publication`) can extract verified
    #: artifact URL/SHA256 evidence without issuing a redundant release-JSON GET.
    document: dict[str, Any] | None = dataclass_field(default=None, repr=False, compare=False)


def _final_release(value: Any) -> Any | None:
    """``packaging`` Version for a final (non-pre, non-dev) release string, else None."""
    from packaging.version import InvalidVersion, Version

    if not isinstance(value, str):
        return None
    try:
        parsed = Version(value.strip())
    except InvalidVersion:
        return None
    if parsed.is_prerelease or parsed.is_devrelease:
        return None
    return parsed


def _newest_listed_release(payload: dict[str, Any]) -> str | None:
    """Newest final ``releases`` key with at least one non-yanked file.

    An empty file list is skipped on purpose: that is a release still being
    created, and it stays the readiness gate's ("still publishing") call via
    ``info.version``, not a version this picks over a ready one.
    """
    releases = payload.get("releases")
    if not isinstance(releases, dict):
        return None
    best: tuple[Any, str] | None = None
    for key, files in releases.items():
        parsed = _final_release(key)
        if parsed is None or not isinstance(files, list):
            continue
        if not any(isinstance(f, dict) and not f.get("yanked") for f in files):
            continue
        if best is None or parsed > best[0]:
            best = (parsed, str(key).strip())
    return best[1] if best else None


def _newest_simple_release(payload: Any) -> str | None:
    """Newest final version with a non-yanked file on a PEP 691 simple page.

    Versions come from the FILENAMES, not the PEP 700 ``versions`` list,
    because yanking is per file: a version whose files are all yanked is not
    offered, exactly as uv treats it.
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("files"), list):
        return None
    from packaging.utils import (
        InvalidSdistFilename,
        InvalidWheelFilename,
        parse_sdist_filename,
        parse_wheel_filename,
    )

    best: Any | None = None
    for entry in payload["files"]:
        if not isinstance(entry, dict) or entry.get("yanked"):
            continue
        name = entry.get("filename")
        if not isinstance(name, str):
            continue
        try:
            if name.endswith(".whl"):
                version = parse_wheel_filename(name)[1]
            else:
                version = parse_sdist_filename(name)[1]
        except (InvalidWheelFilename, InvalidSdistFilename):
            continue
        parsed = _final_release(str(version))
        if parsed is not None and (best is None or parsed > best):
            best = parsed
    return str(best) if best is not None else None


def _get_json(url: str, client: Any | None, headers: dict[str, str] | None = None) -> Any:
    """One bounded GET returning parsed JSON; raises on any failure."""
    import httpx

    getter = httpx.get if client is None else client.get
    if headers:
        response = getter(url, timeout=_FETCH_TIMEOUT_S, headers=headers)
    else:
        response = getter(url, timeout=_FETCH_TIMEOUT_S)
    response.raise_for_status()
    return response.json()


def _receipt_version(value: str | None) -> str | None:
    """Untrusted metadata may select a release, but must never inject diagnostics."""
    if value is None or not re.fullmatch(r"[0-9A-Za-z.!+_-]{1,80}", value):
        return None
    from packaging.version import InvalidVersion, Version

    try:
        Version(value)
    except InvalidVersion:
        return None
    return value


class _DiscoveryResponse:
    """Observe existing JSON parsing without copying any response content."""

    def __init__(self, response: Any, views: list[DiscoveryView]) -> None:
        self.response = response
        self.views = views

    @property
    def status_code(self) -> int:
        return self.response.status_code

    def raise_for_status(self) -> Any:
        return self.response.raise_for_status()

    def json(self) -> Any:
        try:
            payload = self.response.json()
        except Exception:
            self.views[-1] = replace(self.views[-1], outcome="parse-error")
            raise
        self.views[-1] = replace(
            self.views[-1], named_version=_receipt_version(_named_pypi_version(payload))
        )
        return payload


class _DiscoveryClient:
    """A scoped observer, not another transport/retry layer.

    Both existing JSON readers use this adapter for this one discovery call.
    No raw URL, exception, header or response body enters its receipts.
    """

    def __init__(self, client: Any | None) -> None:
        self.client = client
        self.views: list[DiscoveryView] = []

    def get(self, url: str, **kwargs: Any) -> _DiscoveryResponse:
        import httpx

        view: Literal["project-json", "simple-json", "release-json"] = (
            "project-json"
            if url == PYPI_JSON_URL
            else "simple-json" if url == PYPI_SIMPLE_URL else "release-json"
        )
        start = time.monotonic()
        try:
            response = (httpx.get if self.client is None else self.client.get)(url, **kwargs)
        except Exception:
            self.views.append(
                DiscoveryView(
                    view, "transport-error", elapsed_ms=int((time.monotonic() - start) * 1000)
                )
            )
            raise
        status = response.status_code
        self.views.append(
            DiscoveryView(
                view,
                "ok" if 200 <= status < 300 else "http-error",
                status,
                int((time.monotonic() - start) * 1000),
            )
        )
        return _DiscoveryResponse(response, self.views)


def _discovery_provenance(
    observer: _DiscoveryClient,
    *,
    payload: Any = None,
    ready: str | None = None,
    named: str | None = None,
    answered: bool = False,
    fallback: Literal[
        "none", "project-unavailable", "simple-unavailable", "release-unavailable"
    ] = "none",
) -> DiscoveryProvenance:
    views = list(observer.views)
    for view in ("project-json", "simple-json", "release-json"):
        if not any(item.view == view for item in views):
            views.append(DiscoveryView(view, "skipped"))
    filename = None
    if ready is not None and isinstance(payload, dict):
        files = payload.get("urls")
        releases = payload.get("releases")
        if not _downloadable_wheel(files, ready) and isinstance(releases, dict):
            files = releases.get(ready)
        if isinstance(files, list):
            for entry in files:
                if _installer_wheel(entry, ready):
                    candidate = entry.get("filename")
                    # The Mac acceptance predicate intentionally predates strict
                    # filename parsing. Diagnostics must still exclude controls
                    # and cap untrusted display bytes without changing that gate.
                    if isinstance(candidate, str) and re.fullmatch(
                        r"[A-Za-z0-9_.+-]{1,255}", candidate
                    ):
                        from packaging.utils import (
                            InvalidWheelFilename,
                            parse_wheel_filename,
                        )

                        try:
                            name, wheel_version, _, _ = parse_wheel_filename(candidate)
                        except InvalidWheelFilename:
                            continue
                        if str(name) == "local-operator" and str(wheel_version) == ready:
                            filename = candidate
                            break
    return DiscoveryProvenance(
        source="live" if answered else "unavailable",
        live_attempted=True,
        selected_view=(
            (
                "release-json"
                if views[-1].view == "release-json" and views[-1].outcome == "ok"
                else (
                    "project-releases"
                    if isinstance(payload, dict) and named != _named_pypi_version(payload)
                    else "project-json"
                )
            )
            if answered
            else None
        ),
        selected_version=_receipt_version(ready),
        named_version=_receipt_version(named),
        wheel_policy="macos-universal2" if _HOST_IS_MACOS else "host-compatible",
        readiness="ready" if ready is not None else "pending" if answered else "unavailable",
        wheel_filename=filename,
        fallback=fallback,
        views=tuple(views),
    )


def _fetch_pypi_read(*, client: Any | None = None) -> _PypiRead:
    """One live read: ready version, or an answered-but-not-ready refusal.

    Preserve the existing request graph and source priority: the project
    document's ``info.version`` can be raised to a newer final, non-yanked
    ``releases`` key. The JSON simple index then contributes a newer candidate
    only after its exact-version document confirms it. A failed project read
    still returns before probing simple; receipts explicitly show that skip.

    Different views can disagree around publication. The observations below
    identify those views and their outcomes; they do not prove global freshness,
    a particular CDN/cache cause, or what an earlier installed build observed.

    The simple-index probe is best effort: unreachable, malformed, or naming a
    version whose own document is not served (or names something else) leaves
    the project document's answer exactly as before. The readiness gate is
    unchanged: a newer version with no installer wheel yet is the same
    "still publishing" refusal (``answered`` with ``named_version``).
    """
    observer = _DiscoveryClient(client)
    try:
        payload = _get_json(PYPI_JSON_URL, observer)
    except Exception:
        return _PypiRead(
            version=None, provenance=_discovery_provenance(observer, fallback="project-unavailable")
        )
    named = _named_pypi_version(payload)
    if named is None:
        observer.views[-1] = replace(observer.views[-1], outcome="parse-error")
        return _PypiRead(
            version=None, provenance=_discovery_provenance(observer, fallback="project-unavailable")
        )
    ready = _ready_pypi_version(payload)
    listed = _newest_listed_release(payload)
    named_final = _final_release(named)
    if listed is not None and (named_final is None or _final_release(listed) > named_final):
        releases = payload.get("releases")
        files = releases.get(listed) if isinstance(releases, dict) else None
        if _downloadable_wheel(files, listed):
            named, ready = listed, listed

    fallback: Literal[
        "none", "project-unavailable", "simple-unavailable", "release-unavailable"
    ] = "none"
    try:
        simple_payload = _get_json(
            PYPI_SIMPLE_URL, observer, headers={"Accept": _SIMPLE_JSON_ACCEPT}
        )
        simple = _newest_simple_release(simple_payload)
        observer.views[-1] = replace(observer.views[-1], named_version=_receipt_version(simple))
        if not isinstance(simple_payload, dict) or not isinstance(
            simple_payload.get("files"), list
        ):
            observer.views[-1] = replace(observer.views[-1], outcome="parse-error")
            fallback = "simple-unavailable"
    except Exception:
        simple = None
        fallback = "simple-unavailable"
    baseline = _final_release(named)
    if simple is not None and (baseline is None or _final_release(simple) > baseline):
        document, _why = _pypi_release_document(simple, client=observer)
        if document is not None:
            selected = _ready_pypi_version(document)
            return _PypiRead(
                version=selected,
                answered=True,
                named_version=simple,
                provenance=_discovery_provenance(
                    observer, payload=document, ready=selected, named=simple, answered=True
                ),
                document=document if selected is not None else None,
            )
        fallback = "release-unavailable"
        if observer.views[-1].outcome == "ok":
            observer.views[-1] = replace(observer.views[-1], outcome="mismatch")
    return _PypiRead(
        version=ready,
        answered=True,
        named_version=named,
        provenance=_discovery_provenance(
            observer, payload=payload, ready=ready, named=named, answered=True, fallback=fallback
        ),
        document=payload if ready is not None and isinstance(payload, dict) else None,
    )


def _fetch_pypi_version(*, client: Any | None = None) -> str | None:
    """Live ready ``info.version``, or ``None`` when not ready/unreadable.

    httpx is imported here so ``import local_operator.cli`` (and the splash
    module) never pay for it. The splash worker already swallows ``None``.
    "Readiness" is :func:`_ready_pypi_version`: the version alone is not
    enough, because PyPI publishes it before the release's files land.
    Callers that must tell "not ready" from "unreachable" (the cache
    fallback, the front ends' sentences) use :func:`_fetch_pypi_read`.
    """
    return _fetch_pypi_read(client=client).version


def check_latest(
    *,
    force: bool = False,
    cache_dir: Path | None = None,
    client: Any | None = None,
) -> VersionCheck:
    """Installed vs PyPI. ``force`` bypasses the TTL but still rewrites the cache.

    Failure mode is silent: ``latest is None`` and ``behind is False``. The
    splash must not grow a toast or steal ``info.notice`` for a probe.
    """
    installed = installed_version()
    path = _cache_path(cache_dir)
    payload, age = _read_cache(path)
    # Only a cache entry written by a readiness-checked fetch may advertise.
    # A bare ``version`` (written before the gate existed) proves the string
    # was seen, not that its files were downloadable, so it must not skip
    # the network or stand in for a failed fetch — otherwise the race this
    # gate closes would survive for a whole TTL on upgraded installs.
    cached: str | None = None
    if payload is not None and payload.get("ready") is True:
        raw = payload.get("version")
        if isinstance(raw, str) and raw.strip():
            cached = raw.strip()

    latest: str | None
    pending: str | None = None
    publication_evidence: PublicationEvidence | None = None
    # Cache age is context, never a freshness guarantee. Infinite ages include
    # missing/corrupt/future-dated stores and are represented as unknown.
    import math

    provenance = DiscoveryProvenance(
        forced=force,
        cache_age_seconds=int(age) if math.isfinite(age) else None,
        source="cache-ttl",
        selected_version=_receipt_version(cached),
        readiness="cached-ready",
    )
    if cached is not None and age < TTL_S and not force:
        latest = cached
    else:
        read = _fetch_pypi_read(client=client)
        provenance = replace(
            read.provenance, forced=force, cache_age_seconds=provenance.cache_age_seconds
        )
        if read.version is not None:
            latest = read.version
            _write_cache(path, {"version": read.version, "ready": True})
            if read.document is not None:
                publication_evidence = _publication_evidence_from_document(
                    read.version, "latest", read.document
                )
        elif read.answered:
            # Authoritative refusal (B3): PyPI was read and this release is
            # not downloadable — still uploading, or yanked since it was
            # cached. The stale ready entry must not resurrect it, and the
            # cache is dropped so a later TTL read cannot either; the
            # stale-on-OUTAGE fallback below is only for reads that never
            # got an answer, where the cached copy is all anyone knows.
            latest = None
            pending = read.named_version
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        else:
            latest = cached
            provenance = replace(
                provenance,
                source="cache-fallback" if cached is not None else "unavailable",
                selected_version=_receipt_version(cached),
                readiness="cached-ready" if cached is not None else "unavailable",
            )

    return VersionCheck(
        installed=installed,
        latest=latest,
        behind=is_behind(installed, latest),
        pending_version=pending,
        provenance=provenance,
        publication_evidence=publication_evidence,
    )


def cached_latest(cache_dir: Path | None = None) -> tuple[str | None, float | None]:
    """The last PyPI answer we already have, and how old it is. NEVER fetches.

    :func:`check_latest` is the *upgrade* path and is not a cached read despite
    looking like one: only its ``cached is not None and age < TTL_S and not
    force`` branch is served from disk, and every other path — cold cache,
    corrupt document, an age past :data:`TTL_S` — falls through to
    :func:`_fetch_pypi_version`, a live HTTP call bounded at
    :data:`_FETCH_TIMEOUT_S`, and then *writes* the cache.

    ``/info`` is the *diagnostic* path. It is opened precisely when something is
    already broken, and frequently because the network is the thing that is
    broken, so a 5 s stall on a captive portal or a DNS blackhole is the worst
    available behaviour for the one screen that exists to explain a failure.
    Measured on this host with an injected client that raises immediately:
    ``check_latest()`` on a cold cache cost **156.86 ms** (all of it DNS/connect
    setup before the raise) against **0.0002 ms** for the read below. A
    diagnostic must also not MUTATE state, and ``check_latest`` rewrites the
    cache on success.

    Returns ``(None, None)`` when there is nothing usable cached. The caller
    must render that as "unknown (never checked)" and never as "up to date":
    those are different facts, and collapsing them tells a user on a broken
    network that they are on the newest release.
    """
    payload, age = _read_cache(_cache_path(cache_dir))
    if payload is None:
        return None, None
    raw = payload.get("version")
    if not isinstance(raw, str) or not raw.strip():
        return None, None
    # ``_read_cache`` returns ``inf`` for a future-dated document (a clock
    # skew), which is not an age any caller can render. The version is still
    # good, so the value survives and only its staleness is unknown.
    return raw.strip(), (age if age != float("inf") else None)


def cached_ready_version(cache_dir: Path | None = None) -> str | None:
    """The cached version ONLY when a readiness-checked fetch proved it.

    The split from :func:`cached_latest` is deliberate (QA round 3, Q3-1):
    that reader is a diagnostic — "the last PyPI answer this machine has"
    — and its contract (legacy entries included) is pinned by
    ``tests/unit/info/test_collect.py``. A *behind* claim is not a
    diagnostic, it is the advertisement race's own sentence, so it must
    derive only from an entry stamped ``ready`` by the gated fetch: a bare
    pre-gate entry names a version whose wheels may never have existed.
    Never fetches, never writes, like its sibling.
    """
    payload, _age = _read_cache(_cache_path(cache_dir))
    if payload is None or payload.get("ready") is not True:
        return None
    raw = payload.get("version")
    if not isinstance(raw, str) or not raw.strip():
        return None
    return raw.strip()


def _direct_url_payload() -> dict[str, Any] | None:
    """PEP 610 ``direct_url.json`` from the distribution that actually has one.

    NOT ``distribution("local-operator")``. That returns the FIRST name match in
    ``sys.path`` order, and a leftover ``local_operator.egg-info/`` in a checkout
    -- a gitignored build artifact any ``pip install -e``/``setup.py`` run leaves
    behind, present in real checkouts -- sits earlier than site-packages whenever
    the cwd is on the path. Egg-info metadata predates PEP 610 and carries no
    ``direct_url.json``, so the shadow made a genuine editable install look like
    no install at all: ``_editable_install_root()`` returned ``None``, the
    identity check in :func:`_editable_source_version` failed against its own
    tree, and ``installed_version()`` fell through to the stale ``PKG-INFO``
    number the egg-info advertised. Measured on a real ``uv pip install -e`` with
    ``pyproject.toml`` at 0.51.7 and a leftover ``PKG-INFO`` at 0.46.23, that
    reported 0.46.23 -- the very Settings > Updates staleness (QA Q3 / UX U13)
    this module exists to prevent, reintroduced by the shadow rather than by any
    version comparison.

    So scan every installed distribution of this name and take the first that
    publishes the marker. The marker is the evidence; a distribution without one
    cannot answer the question and must not be allowed to answer it negatively.

    Deliberately NOT "accept an egg-info found inside the candidate root": that
    reasoning is adjacency again -- a STRAY checkout's egg-info also lives inside
    that stray checkout, so it would vouch for exactly the unrelated tree this
    function's caller was rewritten to reject.
    """
    for dist in distributions(name="local-operator"):
        text = dist.read_text("direct_url.json")
        if not text:
            continue
        try:
            data = json.loads(text)
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    return None


def _is_editable_direct_url() -> bool:
    """PEP 610 / 660: ``dir_info.editable`` is what pip and uv write for ``-e``."""
    data = _direct_url_payload()
    if data is None:
        return False
    if data.get("editable") is True:
        return True
    dir_info = data.get("dir_info")
    return isinstance(dir_info, dict) and dir_info.get("editable") is True


def _installer_metadata() -> str:
    """Lower-cased dist-info ``INSTALLER``, or ``""`` when there is none.

    pip, uv and pipx each write the file, so it states outright which tool
    owns the install rather than inferring it from a path. Absent is no
    evidence at all (a vendored tree, a distro package), never a negative.
    """
    try:
        dist = distribution("local-operator")
    except PackageNotFoundError:
        return ""
    text = dist.read_text("INSTALLER")
    if not text:
        return ""
    return text.strip().lower()


def _is_uv_tool(prefix: Path) -> bool:
    """uv tool is the documented end-user path (README + the ``lop`` launcher).

    Two probes because the layout has drifted across uv versions: older
    installs put ``uv-receipt.toml`` next to ``sys.prefix``; every current
    one still nests the env under ``…/uv/tools/local-operator``. Either
    signal is enough — requiring both would miss a valid install.
    """
    if (prefix / "uv-receipt.toml").is_file():
        return True
    if (prefix.parent / "uv-receipt.toml").is_file():
        return True
    parts = prefix.parts
    try:
        uv_at = parts.index("uv")
    except ValueError:
        return False
    rest = parts[uv_at + 1 :]
    return len(rest) >= 2 and rest[0] == "tools" and "local-operator" in rest


def _is_pipx(prefix: Path) -> bool:
    """pipx is the other installer the README already tells people to use.

    ``PIPX_HOME`` first so a relocated pipx (the documented escape hatch on
    Linux PEP-668 hosts) still matches; the default ``~/.local/pipx`` is
    what an unconfigured install actually writes.
    """
    pipx_home = Path(os.environ.get("PIPX_HOME", Path.home() / ".local" / "pipx"))
    expected = (pipx_home / "venvs" / "local-operator").resolve()
    try:
        resolved = prefix.resolve()
    except OSError:
        resolved = prefix
    if resolved == expected or expected in resolved.parents:
        return True
    parts = prefix.parts
    return "pipx" in parts and "venvs" in parts and "local-operator" in parts


def _is_ordinary_pip(prefix: Path) -> bool:
    """A venv prefix, or a dist-info that names pip: the README ``pip install`` path.

    The two layout probes both miss a *base* interpreter (#396). A ``mise``,
    ``pyenv`` or ``asdf`` toolchain reports ``sys.prefix == sys.base_prefix``
    and writes no ``pyvenv.cfg``, so an ordinary ``pip install
    local-operator`` there fell through to ``UNKNOWN`` and ``/update``
    refused an upgrade that ``pip install -U`` performs fine — a reporter on
    0.42.13 could not reach 0.42.19 at all.

    ``INSTALLER`` is consulted last and only for the exact value ``pip``.
    ``uv`` and ``pipx`` reach this line only once their own probes above have
    declined, and answering "pip" for them would be the guess this module
    exists to refuse: ``uv`` is also what ``uv pip install --system`` writes
    into a base prefix, where ``uv tool upgrade`` is the wrong command.
    """
    if (prefix / "pyvenv.cfg").is_file():
        return True
    if sys.prefix != getattr(sys, "base_prefix", sys.prefix):
        return True
    return _installer_metadata() == "pip"


def install_kind(
    *,
    prefix: str | Path | None = None,
    executable: str | Path | None = None,
) -> InstallKind:
    """How this interpreter was installed. Refuse-don't-guess for the rest.

    ``prefix`` / ``executable`` are test seams so a tmp tree can stand in
    for ``sys.prefix`` without mutating the running process.
    """
    del executable  # reserved: unknown-layout messages print the real one
    root = Path(prefix) if prefix is not None else Path(sys.prefix)

    # No distribution, or an editable checkout: this is the repo ``.venv``.
    # ``pip install -U`` into it would either no-op or smash the editable
    # link. Developers update the *global* runtime with ``lop-update``.
    try:
        distribution("local-operator")
        has_dist = True
    except PackageNotFoundError:
        has_dist = False
    if not has_dist or _is_editable_direct_url():
        return InstallKind.EDITABLE

    if _is_uv_tool(root):
        return InstallKind.UV_TOOL
    # A TREE UNDER ``generations_dir()`` IS A uv-tool INSTALL, whatever it was
    # cloned from. ``clone_into_generation`` copies a pipx or pip venv verbatim —
    # no ``uv-receipt.toml``, a ``pyvenv.cfg``, no pip — so the probes below
    # would call that copy ``pip``: ``_repair_refusal`` would then refuse the
    # supervised-daemon refresh, and the next ``lop update`` would run
    # ``python -m pip`` in a venv that has none. Every later build of the layout
    # is made by uv, so the layout, not the receipt, is what names the installer.
    if _is_generation_install(root):
        return InstallKind.UV_TOOL
    if _is_pipx(root):
        return InstallKind.PIPX
    if _is_ordinary_pip(root):
        return InstallKind.PIP
    return InstallKind.UNKNOWN


#: First token written into ``.lop-source`` for an install that came from a
#: PyPI wheel rather than from a git snapshot. A sentinel rather than a fake
#: commit: a PyPI upgrade genuinely HAS no git ref, and copying the previous
#: install's sha forward is exactly the lie this module exists to stop.
#:
#: Expect one cosmetic artefact in the upgrade window that introduces this
#: token: a runtime still on PRE-SENTINEL code reads the whole first token as
#: a ref and renders ``/info`` as ``source git snapshot @ pypi``. It is
#: self-clearing rather than sticky — the marker's mtime still CHANGES, so
#: those runtimes see a new build and retire on their own (measured at ~1.5 s,
#: QA round 1, Q2) — and it is unavoidable for a format change that must keep
#: the marker a single file shared with ``lop-update``.
PYPI_SOURCE_TOKEN = "pypi"

#: The first token for an install built from a local DIRECTORY whose commit
#: could not be read (``lop update --from-snapshot <dir>``). Not hex, per
#: :func:`_looks_like_git_sha`'s constraint on new sentinels, and not
#: :data:`PYPI_SOURCE_TOKEN` either: a local build is not a wheel from the
#: index, and the marker is the one place that says where a build came from.
SNAPSHOT_SOURCE_TOKEN = "snapshot"


def _looks_like_git_sha(token: str) -> bool:
    """Is this ``.lop-source`` token a commit, as opposed to a sentinel?

    The marker's first token is either an abbreviated-or-full git sha (what
    ``lop-update`` writes) or :data:`PYPI_SOURCE_TOKEN`. Discriminating on
    SHAPE rather than on an allow-list keeps the two writers — this module and
    the out-of-tree ``lop-update`` shell script — from having to agree on
    anything but the format, and means an unrecognised future sentinel degrades
    to "no ref" instead of being rendered as a bogus commit.

    A PyPI version can never collide: it carries dots, which are not hex.

    The shape test is deliberately loose: it admits any 7-40 hex token, so a
    hex-looking BRANCH name (``deadbeef``) in the second writer's ref position
    would read as a commit. It cannot fire today — ``lop-update`` only ever
    writes ``git rev-parse --verify`` output into the first token — but it is
    the constraint on anyone adding a sentinel later: A FUTURE SENTINEL MUST
    NOT BE HEX, or it will render as a bogus commit instead of degrading to
    "no ref" (review round 1, R1-3).
    """
    if not (7 <= len(token) <= 40):
        return False
    return all(char in "0123456789abcdefABCDEF" for char in token)


def is_git_snapshot(prefix: str | Path | None = None) -> bool:
    """Was this install built from a git ref, as opposed to a PyPI wheel?

    Presence of ``.lop-source`` used to be the whole test, which was true only
    while ``lop-update`` was the sole writer. It is not any more: a PyPI
    ``/update`` now records ``pypi <version>`` at the same path (see
    :func:`write_source_marker`), so the marker survives the transition from a
    git snapshot to a wheel and the FIRST TOKEN — not the file's existence —
    is what says which one is installed.

    Reading existence alone here is what made ``lop update`` keep printing
    "this runtime was built from git" on a host whose git snapshot had already
    been replaced by a wheel, and made ``/info`` label that wheel a snapshot.

    Default is still PyPI: the caller prints one line and upgrades. We do not
    invoke ``lop-update`` — developers who want git ``main`` keep using that
    script.
    """
    return bool(source_ref(prefix))


def source_ref(prefix: str | Path | None = None) -> str:
    """The git commit this install was built from, or ``""``.

    ``.lop-source`` holds two whitespace-separated tokens at the root
    :func:`is_git_snapshot` probes, in one of two shapes:

    * ``<git-sha> <ref>`` — a ``lop-update`` snapshot. The sha is the commit;
      the ref half is a label that repeats across rebuilds of one release and
      therefore cannot distinguish two builds, which is the whole job here.
    * ``pypi <version>`` — a PyPI wheel installed by :func:`perform_upgrade`.
      There is no commit, so this returns ``""`` and the caller falls back to
      the distribution version alone.

    Absent (never upgraded through either writer, an editable checkout) is
    ``""`` too, for the same reason.
    """
    root = Path(prefix) if prefix is not None else Path(sys.prefix)
    try:
        raw = (root / ".lop-source").read_text(encoding="utf-8")
    except (OSError, ValueError):
        # Missing, unreadable, a directory (OSError) — or not valid UTF-8,
        # which raises UnicodeDecodeError, a ValueError rather than an
        # OSError. Both are caught because this must never raise into an
        # adopt or a bind: ``RuntimeServer.__init__`` stamps the record from
        # here, so an unhandled decode error on a corrupt marker would stop
        # every runtime on the host from being constructed at all — total
        # blast radius for a token that is only ever decoration on a
        # diagnostic path (review round 1, R1-2).
        return ""
    parts = raw.split()
    if not parts:
        return ""
    return parts[0] if _looks_like_git_sha(parts[0]) else ""


def write_source_marker(
    root: str | Path,
    *,
    version: str,
    commit: str = "",
    ref: str = "",
    origin: str = PYPI_SOURCE_TOKEN,
    note: str = "",
) -> bool:
    """Record what is installed at ``root`` in ``.lop-source``. Never raises.

    WHY THIS EXISTS
    ---------------
    ``perform_upgrade`` replaced the payload under ``root`` and nothing wrote
    the marker back, so the file kept describing the build it had DISPLACED.
    On the reporting host that left ``.lop-source`` naming the 0.51.7 bump
    commit while site-packages carried 0.51.9 — every ``version@ref`` label,
    every :class:`BuildStamp` comparison and the settle clock below all read
    from a file about a build that was no longer there.

    THE FORMAT IS A CONTRACT WITH A SECOND WRITER
    ---------------------------------------------
    ``~/.local/bin/lop-update`` (a shell script, out of this tree) writes
    ``printf '%s %s\\n' "$COMMIT" "$REF"``. That shape is preserved exactly, so
    the two writers stay interchangeable and neither has to know about the
    other; :func:`source_ref` discriminates on token shape, not on which writer
    produced the line. A PyPI upgrade has no commit, so it writes
    ``pypi <version>`` — honest about having no ref rather than carrying the
    previous install's sha forward.

    ``origin`` is the first token for an install that is NOT a PyPI wheel and
    has no commit to name (a locally built directory passed to ``lop update
    --from-snapshot``). It must not be hex or it would read as a commit — see
    :func:`_looks_like_git_sha`, which anticipates exactly this — and any
    reader that does not recognise it degrades to "no ref", which for such an
    install is the truth.

    ``note`` is the marker's one ANNOTATION slot: a trailing rationale appended
    as a THIRD token (one token for every existing caller, so the two-token
    shape shared with the out-of-tree writer above stays byte-identical for
    them) and only when set. The ``--from-snapshot`` route classifier records
    the fallback reason there (:func:`classify_snapshot_install`), so a
    generation that asked for a release but is a source build can say WHY
    without anyone having kept the day's terminal output; the deliberate-
    downgrade override (:func:`classify_snapshot_downgrade`) appends
    ``downgrade-allowed`` after it, so a rollback an operator asked for is
    distinguishable from the silent one the gate refuses. Readers take the
    first token's shape and ignore the rest, so a note can never render as a
    commit.

    ORDERING IS LOAD-BEARING
    ------------------------
    Callers must write this only AFTER the installer has exited successfully.
    :func:`build_marker_age_s` uses this file's mtime as the moment the install
    became whole, and a runtime that acted on a marker written mid-install
    could spawn a successor that imports a torn tree.

    ATOMIC, AND BEST-EFFORT
    -----------------------
    Temp-and-rename within the destination directory, mirroring
    :func:`_write_cache`: a torn or interrupted write cannot leave a partial
    marker behind, which matters because ``RuntimeServer.__init__`` reads this
    file and a corrupt one would otherwise reach every runtime on the host
    (review round 1, R1-2). A failure to write returns ``False`` rather than
    raising — a missing marker degrades to "compare on version alone", while a
    failed upgrade report would be a worse outcome than an unrecorded one.
    """
    first = commit if commit else origin
    second = ref if commit else version
    # A bare sentinel when there is nothing to say about the second token: the
    # shape stays ``<token> [<label>]``, and no reader has to cope with a
    # trailing space that means "the label was empty". ``note``, when set, is
    # the third token; joining drops empty fields rather than leaving a gap.
    line = " ".join(token for token in (first, second, note) if token) + "\n"

    path = Path(root) / ".lop-source"
    fd: int | None = None
    tmp: Path | None = None
    try:
        handle, name = tempfile.mkstemp(dir=str(path.parent), prefix=f"{path.name}.", suffix=".tmp")
        fd, tmp = handle, Path(name)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            fd = None
            stream.write(line)
            # fsync before the rename: the marker's whole value is that it is
            # true about the tree beside it, and an unflushed write that
            # survives as an empty file after a crash reads as "no ref".
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(tmp, 0o644 & ~_umask())
        tmp.replace(path)
        tmp = None
        return True
    except OSError:
        return False
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


def installed_build(prefix: str | Path | None = None) -> BuildStamp:
    """This interpreter's comparable build token, read fresh from disk.

    Called at the seams that spawn or bind a runtime (adopt, engage, bind) —
    a handful of times per process, never on a hot path — because that is
    exactly where a stale in-memory build meets a newer on-disk one. Both
    reads are deliberately live: ``importlib.metadata.version`` re-reads the
    dist-info directory (verified on this project's 3.12 and on 3.14.3: the
    directory NAME carries the version, so even a path-keyed cache misses),
    and ``.lop-source`` is one small file read.
    """
    return BuildStamp(version=installed_version(), source_ref=source_ref(prefix))


def classify_import_failure(
    exc: BaseException,
    module: str,
    *,
    boot: BuildStamp | None,
    recorded_boot: BuildStamp | None = None,
) -> str | None:
    """Name a mid-install import as ``install-mid-update``, or ``None``.

    THE LEGACY SHAPE, KEPT AS A SAFETY NET. It was written for a layout that
    replaced the installed tree IN PLACE — ``lop-update`` and
    :func:`perform_upgrade` writing 929 files over the tree a long-lived process
    was importing from — so a process that loaded the old build could hit a lazy
    ``from local_operator… import x`` the new tree no longer satisfied. The
    observed shape was precise: the module still resolved, the NAME did not
    (``ImportError: cannot import name '_journal_injection_ids' from
    'local_operator.session.runtime.transcript'``, 605 times on one machine's log).

    In-place replacement is no longer how the uv-tool install works: each build
    lands in its OWN generation and a running process's tree is never rewritten
    (see ``local_operator.update``'s layout section). So for such a process this
    classifier now answers ``None`` by construction, and correctly: its own tree
    did not move, so an ImportError IS ours and must stay an ordinary
    traceback. It is kept because three populations still have the old shape and
    a half-replaced tree is exactly what they would see — a pip/pipx install
    (neither has a layout this product can make atomic), a process launched
    before this machine migrated, and a ``lop`` started out of the old fixed
    uv-tool tree.

    What separates that from a genuine packaging bug is the STAMP MOVING UNDER
    THE PROCESS. If the install on disk still matches the build this process
    booted from, the miss is ours and must stay an ordinary traceback — so
    ``None``. ``installed_build`` is the right question here rather than
    ``disk_build``: it asks whether THIS process's tree moved, and a pointer
    that moved onto another generation is not that (the files this process
    imports were never touched). A ``boot`` we could not read (``None``) also
    answers ``None``: without a baseline there is nothing to compare, and
    guessing here would relabel a real packaging error as an install race.

    ``module`` is what the CALLER was importing, used when the exception itself
    names nothing (some wrappers drop ``name``).

    ``recorded_boot`` IS THE DURABLE SECOND OPINION, consulted ONLY when the
    live stamp is unavailable. ``session/runtime/journal.py`` publishes a boot
    record per runtime (``run/host/<pid>.json``) holding the build that process
    was born on, and which survives precisely the case this function exists to
    name: an install torn badly enough that ``installed_build()`` — which reads
    the dist-info directory and ``.lop-source`` off the very tree being
    replaced — cannot answer. Before this, that case fell to ``boot is None``
    and the tear was reported as a genuine packaging bug.

    The live stamp still WINS whenever it is readable, and not as a matter of
    taste: it is the same process's own reading at the same instant, while the
    recorded one is a snapshot from boot time. Consulting the record first would
    make a process that has legitimately been re-pointed at a new install
    compare against a stale baseline. When neither is readable the answer stays
    ``None``, which is the legacy path unchanged.
    """
    if not isinstance(exc, ImportError):
        return None
    named = str(getattr(exc, "name", "") or "")
    text = str(exc) or ""
    if not (
        named.startswith("local_operator")
        or module.startswith("local_operator")
        or "local_operator" in text
    ):
        return None
    if boot is None:
        boot = recorded_boot
    if boot is None:
        return None
    try:
        current = installed_build()
    except Exception:  # noqa: BLE001 — an unreadable stamp is not evidence
        return None
    if current == boot:
        return None
    from local_operator.incidents import render_cut_off_reason

    detail = "" if current.label() == boot.label() else f" ({boot.label()} → {current.label()})"
    return render_cut_off_reason("install-mid-update", detail=detail)


def build_marker_age_s(prefix: str | Path | None = None) -> float | None:
    """Seconds since the install on disk was last written, or ``None``.

    The settle input for a runtime's self-refresh (``process._build_changed``):
    an installer rewrites site-packages over several seconds, and a runtime
    that acted inside that window could spawn a successor importing a torn
    tree. Two files record when the install was last touched: ``.lop-source``,
    written last by both writers (``lop-update`` and
    :func:`write_source_marker`) precisely so it marks the moment the install
    became whole, and the ``dist-info`` directory, written last by the
    installer itself.

    WHY THE NEWEST OF THE TWO, NOT THE MARKER FIRST
    -----------------------------------------------
    Reading the marker first and the dist-info only as a fallback assumed the
    marker is rewritten whenever the payload is — which was not true before
    :func:`write_source_marker` existed, and still is not for an install
    upgraded by some path that writes neither (a hand-run ``uv tool install
    --force``). A marker older than the payload then reported a minutes-old
    install as hours old: on the reporting host, ~19000 s for a tree written
    minutes earlier, which is the settle guard reading the wrong clock and
    disarming itself exactly when it was needed.

    Taking the MOST RECENT of the two mtimes cannot have that failure: any
    write to either file only makes the reported age smaller, and a smaller
    age means the guard waits longer. Erring toward "not settled yet" is the
    safe direction — the cost is one more refresh check, against the cost of
    spawning from a half-written tree.

    ``None`` when neither can be read — an editable checkout has no dist-info
    of its own and no marker, and the caller treats "unknown" as "not
    settled", which is the same safe side.

    THE TWO TERMS ARE NOT SCOPED THE SAME WAY, ON PURPOSE
    -----------------------------------------------------
    The marker is read from ``prefix``; the dist-info is always the RUNNING
    INTERPRETER's, because :func:`distribution` resolves through ``sys.path``
    and takes no prefix. In the PRE-generation layout the two were the same
    tree — a runtime's ``prefix`` WAS its own install — so the distinction was
    invisible. It is visible in exactly two shapes now, and both are safe:
    the ``LOP_BUILD_PREFIX`` test seam, where a caller passing a foreign prefix
    gets an age mixing that prefix's marker with this interpreter's dist-info
    (review round 1, R1-2); and the generation layout's disk read, where the
    marker comes from the generation the POINTER names and the dist-info from
    this process's own — an OLDER mtime, so the max is still the fresh marker
    and the settle asks exactly the question it is meant to ("has the install
    the pointer just moved to stopped being written?").

    That is deliberate rather than merely tolerated. Scoping the dist-info to
    ``prefix`` means globbing ``<prefix>/lib/*/site-packages/*.dist-info``,
    and a layout that glob does not match degrades this back to reading the
    MARKER ALONE — which is precisely the stale-marker failure the max-of-two
    was introduced to fix, reintroduced on the production path to sharpen a
    seam only the e2e stage uses. The mixed answer is also safe in the one
    direction that matters: an extra mtime can only make the age SMALLER, so
    the settle guard waits longer, never less.
    """
    root = Path(prefix) if prefix is not None else Path(sys.prefix)
    mtimes: list[float] = []

    try:
        mtimes.append((root / ".lop-source").stat().st_mtime)
    except OSError:
        pass

    try:
        dist = distribution("local-operator")
        located = getattr(dist, "_path", None)
        if located is not None:
            mtimes.append(Path(located).stat().st_mtime)
    except (PackageNotFoundError, OSError):
        pass

    if not mtimes:
        return None
    return max(0.0, time.time() - max(mtimes))


# ---------------------------------------------------------------------------
# The generation layout
# ---------------------------------------------------------------------------
#
# WHY (2026-09-15, measured on the reporting host)
# -----------------------------------------------
# ``uv tool install --force`` RECREATES ``~/.local/share/uv/tools/local-operator``
# in place. Every process importing from that tree was reading files that were
# being deleted and rewritten underneath it: 36 sessions died with no exit
# record ("the runtime disappeared without exiting cleanly while this turn was
# running"), and 113 crash reports in ~/Library/Logs/DiagnosticReports named the
# planted libpython dylib, clustered inside the install window — a process
# LAUNCHED during the rewrite dies at load. The runtime's own self-refresh is
# idle-gated BY DESIGN (a busy one never checks), so a runtime with work in
# flight had no defence at all.
#
# There is no fix available inside that shape: the installer owns the tree, and
# a tree that is rewritten in place cannot be handed over from. So each build
# gets its OWN generation root and the stable path becomes a POINTER resolved
# once per process, at exec:
#
#     ~/.local/bin/lop -\
#     ~/.local/bin/local-operator --+--> ~/.local/share/lop/current
#                                             |
#                                             v
#                       ~/.local/share/lop/generations/<id>/
#                           bin/lop          -> tools/local-operator/bin/lop
#                           tools/local-operator/         (the venv, sys.prefix)
#                           tools/local-operator/.lop-source
#
# Nothing a running process holds is ever rewritten: its ``sys.path`` names the
# generation it was launched from, and superseding it is a temp symlink plus
# ``os.rename`` — atomic, with no instant at which ``current`` is absent or
# unresolved. A ``lop`` exec that races the flip therefore resolves either the
# old generation or the new one, never nothing.
#
# RESOLUTION IS DONE BY THE KERNEL, NOT BY ``pwd``. ``~/.local/bin/lop`` is a
# symlink chain and a uv console script's shebang names its OWN generation's
# interpreter ABSOLUTELY, so the child's ``sys.prefix`` comes out concrete
# (verified: launching ``<gen>/tools/local-operator/bin/python3`` through
# ``current`` reports the pointer path, because CPython detects a venv from the
# invoked path's parent directory — which is why the spawn sites resolve the
# pointer themselves rather than handing ``current`` to a child; see
# :func:`current_interpreter`).
#
# WHAT THIS MAKES OF THE OLD DEFENCES. The build watch, the settle window and
# the files-gone probe all still exist and still work; after this they are a
# CONVERGENCE path rather than a safety path. A mixed-generation fleet is an
# accepted steady state: a runtime older than ``current`` keeps serving until it
# goes idle, and the next engage constructs on the current build.

#: The stable root. Deliberately NOT under ``~/.local/share/uv/tools``: uv owns
#: that tree and rewrites it, which is the whole incident. Read through
#: ``Path(_STABLE_ROOT).expanduser()`` at every use so a redirected ``HOME``
#: (an isolated test, a sandbox) moves it — an absolute path captured at import
#: time would write into the operator's real home from inside a sandbox.
#:
#: Bound from :mod:`local_operator.install_defaults` rather than spelled here,
#: because :mod:`local_operator.procname` resolves the same directory against
#: the PASSWD home (SDK children get ``HOME`` rewritten) and the two spellings
#: must not be able to drift. The ``~`` is added here because THIS module keeps
#: the redirect-friendly reading; ``procname`` deliberately does not follow it.
_STABLE_ROOT = "~/" + STABLE_ROOT_RELATIVE

#: Where the console scripts uv would normally write land, so the stable
#: launchers can be recognised and refreshed without a second constant.
_LOCAL_BIN = "~/.local/bin"

#: How many UNREFERENCED generations survive a prune. "Unreferenced" means no
#: live or persisted session record names it and it is not the pointer's
#: target, so this is the whole margin for a session that has a generation in
#: flight but no record yet (an engage's first ~1.2 s) and for a terminal whose
#: record has aged out. Two rather than one because the previous generation is
#: exactly the one a just-flipped fleet is still reading from.
#:
#: Bound at the top of this module from :mod:`local_operator.install_defaults`,
#: which is where the value and this rationale now live — the constant is here
#: for the readers who expect it beside the other install-layout constants, and
#: the cheap module exists so the CLI can have the int without this module's
#: ``ssl``/``urllib.request`` stack.

#: Age at which a generation with no ``.lop-source`` marker is crash debris
#: rather than an install in flight. Nothing else can leave one: every failure
#: path removes its own tree, and a finished generation always carries a marker
#: (written before its first flip) — so "no marker yet" means "uv is still
#: working in there", and only a ``kill -9`` stretches that past an hour.
_PARTIAL_TTL_S = 3600.0


def stable_root() -> Path:
    """The one directory whose path never changes for the life of the machine."""
    return Path(_STABLE_ROOT).expanduser()


def generations_dir() -> Path:
    """Where the generation roots live, one per build."""
    return stable_root() / "generations"


def pointer_path() -> Path:
    """The ``current`` symlink: the single mutable artefact of the layout.

    Everything else in a generation is written once and never touched, so this
    is the only file a flip has to be atomic about.
    """
    return stable_root() / "current"


def daemon_image_path() -> Path:
    """The stable interpreter path a supervised unit (launchd, systemd) names.

    A SHIM rather than a symlink to the current generation's interpreter, and
    the difference is measured rather than stylistic: CPython decides "am I in a
    venv" from the parent directory of the path it was EXECUTED through, so a
    symlink at this path loses the venv entirely (verified: ``sys.prefix`` came
    out as the uv-managed base interpreter, with no ``site-packages``), while a
    script that resolves the pointer itself and execs the concrete path keeps it.
    It is also the only shape that survives a prune: the unit names THIS path,
    so a restart after a flip or a prune cannot hit the deleted libpython
    dylib pin that killed 113 processes on 2026-09-15.

    Nothing writes it where no supervisor exists: the file is a POSIX shell
    script and is gated off Windows in :func:`_may_name_the_shim`, so the path is
    named here but never planted there.
    """
    return stable_root() / "bin" / "python3"


#: The shim above, written verbatim by :func:`ensure_daemon_image`. Kept as one
#: constant so the file on disk is comparable byte-for-byte — a rewrite only
#: happens when it genuinely changed.
_DAEMON_SHIM = """#!/bin/sh
# lop's supervised daemons (launchd LaunchAgents, systemd user units) name THIS
# path. It resolves the install pointer ONCE, here, and execs that generation's
# interpreter by an absolute path, so the child's sys.path names its own
# generation rather than the mutable `current` symlink -- and a restart after a
# flip or a prune can never hit the libpython dylib pin of a tree that is gone.
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
gen=$(CDPATH= cd -- "$here/../current" 2>/dev/null && pwd -P) || gen=""
if [ -z "$gen" ]; then
    echo "lop: no current install generation ($here/../current is unreadable)" >&2
    exit 78
fi
# Prefer the branded image when it can actually START. It is normally a symlink
# to the stable runtime clone, and through it the image path -- the identity
# macOS's privacy prompts key on -- is ONE path for every generation, instead of
# one new client per update. A symlink whose target's stdlib does not resolve
# dies with "No module named 'encodings'" before any of our code runs, so ask
# that question before naming it; the interpreter below always starts.
branded="$gen/tools/local-operator/bin/Local Operator"
use_branded=""
# What an intact image's size must be: the interpreter's for the legacy clone,
# the size recorded in the build key's "image" sidecar for a bundle image
# (signing rewrites the bytes, so the interpreter is no longer the oracle).
expected=$(wc -c < "$gen/tools/local-operator/bin/python3" 2>/dev/null | tr -d ' ')
if [ -x "$branded" ]; then
    use_branded=1
    if [ -L "$branded" ]; then
        target=$(readlink "$branded") || target=""
        case $target in
            /*) ;;
            *) target="$(dirname -- "$branded")/$target" ;;
        esac
        found=""
        # The probe is the build key's directory, not the link's: the plant
        # publishes ``<key>/lib`` beside ``<key>/bin/...`` (legacy, two levels
        # up) or beside ``<key>/Local Operator.lopruntime/Contents/MacOS/...``
        # (bundle, four levels up -- the macOS privacy identity, keyed by
        # bundle id). Probing one dirname short never matched, so every
        # supervised unit silently took the fallback interpreter and stayed a
        # separate macOS privacy client.
        imgdir=$(dirname -- "$target")
        case $imgdir in
            */Contents/MacOS)
                home=$(dirname -- "$(dirname -- "$(dirname -- "$imgdir")")")
                expected=$(cut -d ' ' -f 1 < "$home/image" 2>/dev/null) || expected=""
                ;;
            *) home=$(dirname -- "$imgdir") ;;
        esac
        for enc in "$home"/lib/python3*/encodings/__init__.py; do
            if [ -f "$enc" ]; then found=1; break; fi
        done
        if [ -z "$found" ]; then use_branded=""; fi
    fi
fi
# A truncated or replaced image passes both checks above and then dies with
# "Exec format error", so a size other than the expected one means it is not
# the image we published.
if [ -n "$use_branded" ]; then
    actual=$(wc -c < "$branded" 2>/dev/null | tr -d ' ')
    if [ -z "$expected" ] || [ "$actual" != "$expected" ]; then
        use_branded=""
    fi
fi
if [ -n "$use_branded" ]; then
    exec "$branded" "$@"
fi
exec "$gen/tools/local-operator/bin/python3" "$@"
"""


def _venv_interpreter(root: Path) -> Path:
    """The interpreter inside the venv ``root``, spelled as its platform does."""
    if os.name == "nt":  # pragma: no cover — the layout below is POSIX-shaped
        return root / "Scripts" / "python.exe"
    return root / "bin" / "python3"


def _generation_install_root(generation: Path) -> Path:
    """The venv (``sys.prefix``) of one generation root.

    Spelled once because three readers depend on agreeing: the installer aims uv
    at it, ``.lop-source`` is written into it, and pruning matches a record's
    ``install_root`` against it.
    """
    return generation / "tools" / DISTRIBUTION_NAME


def current_generation() -> Path | None:
    """The generation root ``current`` resolves to, or ``None``.

    WHAT THIS GUARANTEES, stated narrowly because the narrow version is the one
    the callers can rely on: a DANGLE is impossible — the pointer is replaced by
    ``os.rename``, so it always names a generation that exists, and a pointer to
    a tree that is gone (or to nothing at all) answers ``None``. A READ CAN
    STILL FAIL, transiently, on the platform this ships on: macOS raises
    ``OSError: [Errno 22] Invalid argument`` from both ``os.readlink`` and
    ``Path.resolve`` while a symlink is being renamed underneath the reader
    (reproduced by a tight rename loop; the numbers are in
    ``docs/design-install-generations.md`` §3.2). Every caller has a documented
    fallback for that answer — a spawn falls back to this process's interpreter,
    the build watch sees no move, and :func:`prune_generations` REFUSES TO
    DELETE ANYTHING, because "I could not read which tree is live" must never
    be answered by deleting trees.

    ``os.readlink`` rather than ``Path.resolve`` on top of that, because it also
    answers the right QUESTION: readlink returns what the link NAMES (one check,
    no chasing), which is what the caller wants to pass on; ``resolve`` walks the
    chain and can be caught between steps, returning a path the link had already
    stopped naming.
    """
    try:
        target = os.readlink(pointer_path())
    except OSError:
        return None
    generation = Path(target)
    return generation if generation.is_dir() else None


#: How long one ``ps`` argv read may take, in seconds.
#:
#: BOUNDED because the refresh child that consults it is itself bounded at
#: ``_DAEMON_REFRESH_TIMEOUT_S``, and a wedged ``ps`` must not spend that whole
#: budget on one daemon: this probe's contract is "an answer or ``None``", never
#: "a hang". Five seconds is ~1000x the measured cost of the call on this machine
#: (``ps -o args=`` answers in single-digit milliseconds); the bound exists so a
#: pathological host still finishes.
_PS_PROBE_TIMEOUT_S = 5.0


def _process_argv(pid: int) -> str | None:
    """``ps -o args= -p <pid>``, or ``None`` when it cannot be read.

    THE ONLY PROCESS PROBE THIS MODULE MAKES, and ``ps`` rather than a heavier
    reader for a measured reason: ``lsof`` walks every file descriptor the process
    holds (tens of milliseconds, and it needs the fd table) to answer what ``ps``
    already has, and ``proc_pidinfo`` is a ctypes shim over the same kernel data.
    ``psutil`` is deliberately not a dependency of this project (see
    ``tools/group_reaper.py`` for the same choice, and ``cli.py``'s ``etime``
    probe for the same sentence).

    ``text=True`` with ``errors="replace"``: argv is arbitrary bytes a process
    chose, and a decode error here must not become an exception out of a repair
    that is only decorating an upgrade which already succeeded. ``LC_ALL=C`` is
    deliberately NOT set — the precedent that sets it
    (``group_reaper._owner_start_token``) does so to pin a locale-FORMATTED date,
    and there is no format to pin in a process's own bytes.

    ``-ww`` IS NOT DECORATION, and a CI failure is what made it a required
    argument rather than a style choice (measured 2026-09-24: this PR's own
    end-to-end test read ``None`` on a Linux runner while passing here, and the
    same trap had already cost a 3.12 shard in
    ``tests/unit/secrets/test_broker_sweep.py`` — "Linux ``ps`` falls back to an
    80-column screen width and CUTS the row" whenever stdout is not a tty, which
    is every time this module calls it). The generation component lands past the
    cut — the image path alone is ~150 columns — so the row arrives with the
    generation id severed, no ancestor can match it, and this module reads that as
    "no move": silently, and exactly the case this repair exists for.
    :mod:`local_operator.procname` states the rule this now follows ("a reader that
    needs the whole line uses ``ps -ww`` or ``/proc/<pid>/cmdline``"), as does the
    environment reader in ``session/runtime/reclaim``.

    Measured in a Linux container against a live 145-column argv, to pin which
    spellings are and are not safe:

    ====================  ========================================
    ``COLUMNS``           ``ps -o args= -p <pid>`` (145-char argv)
    ====================  ========================================
    unset                 full line
    ``132``                 132 columns, generation id CUT
    ``80``                  80 columns, generation id CUT
    ``1000``              full line
    ====================  ========================================

    Add ``-ww`` ("unlimited width") and the line is complete at every one of those
    widths. macOS/BSD ``ps`` truncates only when it is writing to a TERMINAL
    (measured: identical output with and without ``COLUMNS=80`` through a pipe), so
    this repair was never wrong on the platform it runs on — but the flag is what
    makes the answer independent of the host, and the end-to-end test now pins a
    narrow ``COLUMNS`` so the hazard cannot come back.

    ``MemoryError`` is caught with the rest (review round 1, Q4, which measured one
    escaping): a host under memory pressure can fail the FORK itself, and the only
    caller that matters here is a repair inside an upgrade that has already
    succeeded — so every way of not getting an answer collapses to ``None`` rather
    than to a traceback. The blast radius without it was a spurious
    ``kind="failed"`` warning (the installer's own guard catches it), never a write
    or a reload.

    The ``subprocess`` import is function-local for this module's usual reason
    (see ``_refresh_steps``): ``update`` is imported by the TUI, and this runs once
    per supervised daemon on an upgrade.
    """
    import subprocess

    try:
        completed = subprocess.run(
            ["ps", "-ww", "-o", "args=", "-p", str(pid)],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
            timeout=_PS_PROBE_TIMEOUT_S,
        )
    except (OSError, ValueError, MemoryError, subprocess.SubprocessError) as exc:
        # No `ps` at all (a non-POSIX host), a pid `ps` refuses as an argument, a
        # fork the kernel would not give us, or a call that did not answer inside
        # the bound. All four are "unreadable".
        logger.debug("could not read the argv of pid %s: %s", pid, exc)
        return None
    if completed.returncode != 0:
        # Non-zero is "no such process" in every case that matters here: the pid is
        # gone (the daemon exited between launchd's answer and this probe).
        return None
    text = completed.stdout.strip()
    return text or None


def generation_in_argv(argv: str) -> Path | None:
    """The generation root a process's ``argv`` names, or ``None``.

    PURE: no filesystem, no pointer, no ``ps`` — the string question on its own, so
    it can be pinned against the literal argv strings a real machine shows and so
    that an unreadable input has one obvious answer.

    A PREFIX read rather than a search of the whole line, which is the measured
    shape and not a guess: the generation's own image is executed as ``argv[0]``,
    so ``ps -o args=`` prints the generation path FIRST and the command line after
    it. Measured on the operator's machine 2026-09-24 on every supervised daemon
    (``ps -o pid=,args=``; the home below is elided to ``~`` — ``ps`` prints it
    absolute — and the module argv is elided for width):

    .. code-block:: text

        59435     1 ~/.local/share/lop/generations/20260924T103058Z-509c7450dbf6/…

    …whose first field is that generation's own
    ``tools/local-operator/bin/Local Operator``, followed by the module and its
    arguments (the shim prefers that branded image and falls back to the same
    directory's ``python3``).

    THE PATH HAS A SPACE IN IT (``…/tools/local-operator/bin/Local Operator``),
    which is why this walks the path's ANCESTORS instead of splitting the line into
    fields: ``ps`` joins argv with single spaces and quotes nothing, so the image
    path is not separable from the argument list by parsing — and it does not have to
    be, because the generation is an ancestor of the image path, i.e. of everything
    before the first space.

    LEXICAL THE FILE, RESOLVED THE ANCESTORS, and both halves are load-bearing.
    The file itself is never resolved: the fallback interpreter in a generation's
    ``bin`` is a SYMLINK out to the uv-managed Python (``python3 -> python ->
    ~/.local/share/uv/python/…/python3.14``), so resolving it would jump OUT of the
    generation for exactly the shape in which no branded image could be planted.
    The ANCESTORS are resolved on both sides because the shim runs ``pwd -P``: on a
    machine whose home is reached through a symlink, argv carries the PHYSICAL path
    while ``generations_dir()`` is spelled from ``~``, and a lexical comparison
    would answer ``None`` for the very daemon this exists to move. Nothing is
    invented by the resolve — a PRUNED generation is absent from disk, and
    ``resolve()`` leaves those components as the path it was given.

    ``None`` for an empty or whitespace-only input, for a field that is not under
    ``generations_dir()`` at all (a pip venv, a launcher, a relative path), and for
    ``generations_dir()`` itself.
    """
    fields = argv.split(None, 1)
    if not fields:
        return None
    return generation_containing(Path(fields[0]))


def generation_containing(path: Path) -> Path | None:
    """The generation root ``path`` lies under, spelled as an ANCESTOR of ``path``.

    The path-level half of :func:`generation_in_argv`, with the same lexical-file /
    resolved-ancestors rule (see there for why both halves are load-bearing). The
    answer is one of ``path``'s own (unresolved) ancestors, so a caller can
    ``path.relative_to(answer)`` to re-anchor the same file under
    :func:`pointer_path` — which is what the bash tool's ``lop`` shim does so its
    link follows ``lop update`` instead of pinning the generation it was made in.

    ``None`` for a path not under ``generations_dir()`` and for that directory itself.
    """
    generations = generations_dir().resolve()
    for parent in path.parents:
        if parent.parent.resolve() == generations:
            return parent
    return None


def generation_of_process(pid: int) -> Path | None:
    """The generation the LIVE process ``pid`` was started from, or ``None``.

    THE OBSERVATION, deliberately not an inference: this reads the running
    process's OWN argv, so what it answers is the build that process actually
    loaded, which is the only claim the daemon repair is entitled to act on.

    ``None`` for every way this can fail to be established — a pid that is gone or
    was never there, no ``ps``, a timeout, a non-POSIX host, an argv that names no
    generation (see :func:`generation_in_argv`). EVERY CALLER MUST READ ``None`` AS
    "NO MOVE": the direction is chosen, not accidental. A missed reload leaves a
    daemon on the build it is already serving, while a reload reasoned from a
    failed probe would interrupt a working one for nothing — and for the tunnel
    connector that interruption is remote access.
    """
    if pid <= 0:
        return None
    argv = _process_argv(pid)
    if argv is None:
        return None
    return generation_in_argv(argv)


#: How many whitespace-delimited fragments of a ``ps`` argv line may belong to
#: the image path before the probe gives up. ``ps`` joins argv with single
#: spaces, so an image under a directory that contains one — the shape this
#: codebase's systemd quoting exists for — is only recoverable as a PREFIX of
#: the line (``/home/a b/…/python3 -m …``); the image is never more than a
#: handful of fragments, and the probe stops at the first option-looking
#: fragment or the first tree that answers, so this bound is only a backstop.
_IMAGE_ARGV_FRAGMENTS = 8


def version_of_process(pid: int) -> str:
    """The version inside the tree a live process's own image sits in, or ``""``.

    THE OFF-GENERATION HALF of the running-build question (drill 2026-10-04, F10):
    :func:`generation_of_process` answers for a process exec'd from a generation
    and answers ``None`` for every other tree a supervised daemon legitimately
    runs from — a ``uv tool`` install, a pip venv, a launcher — because none of
    their argv names a generation. The process still names its own IMAGE, and the
    distribution beside that image records the build the tree carries, so the same
    observation answers both questions: the generation when there is one, this
    version when there is not. (A flow-installed node's reading said nothing about
    its build while its "installed" side read a pointer the install never moved —
    the defect this exists to close.)

    THE IMAGE IS PROBED AS ASCENDING PREFIXES, LONGEST FIRST (review round 1,
    R1-1): splitting at the first space truncates any image under a spaced
    directory into a path whose ancestors carry no distribution, so a reading
    that existed came back as silence. ``ps`` cannot re-escape those spaces for
    us, so the prefixes that could BE the image are walked longest-first — the
    nearest distribution wins exactly as it does for a single path — and a space
    in the image's own final component keeps resolving through the ancestor walk
    of :func:`version_of_image`.

    ``""`` for every way the answer can fail to exist: a pid that is gone or was
    never there, no ``ps``, a timeout, an argv that names no readable tree (see
    :func:`version_of_image`). Callers render the empty answer as "not reported" —
    never as a version, and never as health.
    """
    if pid <= 0:
        return ""
    argv = _process_argv(pid)
    if argv is None:
        return ""
    fragments = argv.split()
    if not fragments:
        return ""
    # The image ends before the first option-looking fragment — everything past
    # it describes the run, not the tree the image sits in.
    last = len(fragments)
    for end in range(2, len(fragments) + 1):
        if fragments[end - 1].startswith("-"):
            last = end - 1
            break
    for end in range(min(last, _IMAGE_ARGV_FRAGMENTS), 0, -1):
        found = version_of_image(Path(" ".join(fragments[:end])))
        if found:
            return found
    return ""


def stale_generation_of_process(pid: int) -> Path | None:
    """The generation ``pid`` runs, when that is provably NOT ``current``.

    THE SECOND STALENESS QUESTION a supervised daemon's repair has to ask. The
    first — "does the plist on disk say what this build would render?" — is
    ``launchd.rewrite_if_stale``'s, and under the generation layout it is answered
    "current" for a daemon that is generations behind, because the unit names the
    STABLE SHIM (``~/.local/share/lop/bin/python3``) and a shim does not change when
    the pointer moves. Measured live on the operator's machine 2026-09-24: four
    byte-identical plists, two daemons on the current generation and two
    two-and-three generations behind. Comparing what the RUNNING PROCESS reports is
    therefore the only question that can see the difference.

    A NONE HERE MEANS TWO DIFFERENT THINGS, and both mean "do not touch it": the
    process is running the current build, or the comparison could not be made (no
    generation in its argv, no readable pointer, a pointer that is dangling or
    being renamed as we read it). Neither is evidence of a move, so neither may
    produce one.

    NAMES ARE COMPARED RATHER THAN PATHS, because the two sides are spelled
    differently BY CONSTRUCTION: the shim's ``pwd -P`` puts the PHYSICAL path in the
    process's argv while ``current`` names whatever ``flip_pointer`` wrote, and the
    names are what a generation is. ``current`` is RESOLVED first (:func:`current_generation`
    answers with what the link NAMES, one hop), because a CHAINED pointer —
    ``current`` -> some link -> ``generations/<id>``, which no writer here produces
    but a hand-made or wrapped one can — would otherwise compare the LINK's name
    against a daemon's generation and make every daemon read as stale, four spurious
    reloads per upgrade (QA round 1, Q3). Resolving it is idempotent for the shipped
    one-hop shape.

    WHAT THIS ANSWER MEANS, stated narrowly, because the obvious reading is wrong
    (review round 1, R2): "not the generation ``current`` names" is NOT "the code
    changed". Two generations can carry the identical build — measured on this
    machine on 2026-09-24, ``generations/20260923T033831Z-71e3e49a315a`` and
    ``generations/20260924T102951Z-71e3e49a315a`` both record ``.lop-source``
    ``71e3e49a315a…`` with ``local_operator-0.62.8`` — so re-installing the same
    commit into a new generation answers "STALE" for every daemon. That is the
    repair's deliberate contract and the rejected alternative is recorded where it is
    acted on (:func:`local_operator.launchd.restart_if_build_moved`): a build-stamp
    comparison cannot answer at all for a generation that carries no source ref, and
    that machine would keep the original defect.

    THE SURFACE'S SIBLING is :func:`generation_staleness_of_process`: the same
    comparison returned as a tri-state, because a surface must not render an
    unanswered question as ``false`` (F10). The two ride one shared read
    (:func:`_generation_comparison`), so the repair and every rendered row cannot
    drift about what "older" means.
    """
    running, stale = _generation_comparison(pid)
    if running is None or not stale:
        return None
    return running


def generation_staleness_of_process(pid: int) -> bool | None:
    """Is the live process provably on a generation other than ``current``?

    THE SURFACE'S HALF of the comparison :func:`stale_generation_of_process` feeds
    the repair (drill 2026-10-04, F10). TRI-STATE, because a surface must not print
    a verdict it did not earn: ``True`` only when the process's own generation was
    read AND differs from a readable ``current``; ``False`` only when both sides
    were read and match; ``None`` when the comparison could not be made at all — no
    generation in the process's argv, no readable pointer, a pointer mid-rename.
    ``False`` used to cover the last three as well, which made
    ``relay_generation_stale: false`` beside two unreadable fields the only thing
    an unreadable probe could say.

    The repair's direction rule is untouched: it keeps consuming
    :func:`stale_generation_of_process`, whose ``None`` still means "no move" for
    both proven-current and unproven.
    """
    return _generation_comparison(pid)[1]


def generation_code_digest(generation: Path | None) -> str:
    """A digest of the PACKAGE'S OWN FILES in one generation, or ``""``.

    The build identity a generation name cannot give: two generations installed
    from one wheel have different names and byte-identical ``local_operator/``
    trees. Computed from the hashes the installer recorded in the dist-info
    ``RECORD`` (so nothing is re-read or imported), restricted to the package's
    own paths so the dist-info's install-specific files (``direct_url.json``,
    ``INSTALLER``) and the scripts cannot make one build look like two. ``""``
    when the tree is gone or records no hashes (an editable install), which every
    caller reads as "identity unproven".
    """
    if generation is None:
        return ""
    found = _distribution_at(_generation_install_root(generation))
    if found is None:
        return ""
    try:
        # The RECORD text itself, not ``Distribution.files``: on 3.12+ that view
        # drops rows whose file is missing on disk, which would make the identity
        # depend on what a prune or a stray delete left behind.
        rows = csv.reader((found.read_text("RECORD") or "").splitlines())
        entries = sorted(
            f"{row[0]}={row[1]}"
            for row in rows
            if len(row) >= 2 and row[1] and row[0].startswith("local_operator/")
        )
    except Exception:  # noqa: BLE001 — an unreadable RECORD is "no identity"
        logger.debug("RECORD unreadable under %s", generation, exc_info=True)
        return ""
    if not entries:
        return ""
    return hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest()


def process_build_matches_current(pid: int) -> bool:
    """True only when ``pid`` provably runs the SAME CODE as ``current``.

    For a surface deciding whether "restart the relay" is worth saying: a
    process on an older generation NAME whose package files hash identically to
    the pointer's is not behind anything. False whenever either side's identity
    cannot be read, so an unproven match never silences a real staleness.
    """
    running = generation_of_process(pid)
    if running is None:
        return False
    mine = generation_code_digest(running)
    return bool(mine) and mine == generation_code_digest(current_generation())


def _generation_comparison(pid: int) -> tuple[Path | None, bool | None]:
    """The shared read: ``(the generation in its argv, its staleness vs current)``.

    ONE comparison, two publics: the repair's two-state ``Path | None`` and the
    surface's tri-state ``bool | None`` both come from here, so they cannot drift
    about what "older" means — the QA round-1 Q3 lesson (a chained pointer must be
    resolved before its name is compared) lives here once now.
    """
    running = generation_of_process(pid)
    if running is None:
        return None, None
    current = current_generation()
    if current is None:
        return running, None
    try:
        current_name = current.resolve().name
    except OSError:
        # ``resolve`` can raise ``EINVAL`` on this platform while the link is being
        # replaced underneath the reader — the same hazard ``current_generation``
        # documents for its own ``readlink``. Measured at 0 failures in 400k reads
        # against a tight symlink+rename loop (review round 2, NIT-5), so this is
        # hardening rather than a fix; it is here because the module's rule is that
        # an unreadable answer means NO MOVE, and a raise here would instead escape
        # as a warning from the installer's guard.
        return running, None
    return running, running.name != current_name


def current_install_root() -> Path | None:
    """The install root the POINTER resolves to, or ``None``.

    This is "what a fresh ``lop`` would load", which is NOT necessarily what
    this process loaded — the two differ for the whole mixed-generation window
    and comparing them is the point (see :func:`disk_build` and
    ``buildwatch.build_changed``).

    ``LOP_INSTALL_ROOT`` overrides it, test-only, exactly as
    ``LOP_BUILD_PREFIX`` does for the boot sample: the e2e stage has to be able
    to point a real process at a generation without owning the host's pointer.
    """
    override = os.environ.get("LOP_INSTALL_ROOT", "")
    if override:
        return Path(override)
    generation = current_generation()
    if generation is None:
        return None
    return _generation_install_root(generation)


def current_interpreter() -> Path | None:
    """The interpreter of the CURRENT generation, or ``None`` if unreadable.

    CONCRETE, never through ``current``: the pointer is resolved here, once, so
    the child's ``sys.prefix`` and ``sys.path`` name a generation that no later
    flip can redirect. Handing ``<pointer>/bin/python3`` to a child instead
    would leave it importing through the mutable symlink — the failure this
    whole layout exists to remove.
    """
    root = current_install_root()
    if root is None:
        return None
    candidate = _venv_interpreter(root)
    if not os.access(candidate, os.X_OK):
        return None
    return candidate


def process_install_root() -> str:
    """The install root THIS process imports from, as a path string.

    Its own generation, not the pointer's: that is what a session record has to
    name so pruning can never delete a tree a live session is still reading
    from. Resolved, because a process launched through the pointer would
    otherwise name the mutable path and the record would follow a later flip.
    """
    try:
        return str(Path(sys.prefix).resolve())
    except OSError:  # pragma: no cover — an unresolvable prefix is not fatal
        return str(sys.prefix)


def _site_packages(root: Path) -> Path | None:
    """The ``site-packages`` directory inside the venv ``root``, or ``None``."""
    candidates = [root / "Lib" / "site-packages"]
    candidates.extend(sorted((root / "lib").glob("python*/site-packages")))
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


_DEFAULT_DISTRIBUTIONS = distributions


def _distribution_at(root: Path) -> Distribution | None:
    """The ``local-operator`` distribution installed under ``root``, or ``None``.

    SCOPED ON PURPOSE. ``importlib.metadata`` resolves through ``sys.path``
    unless it is handed a path, and a generation is by construction NOT on this
    process's path — that is the whole layout — so a bare ``distribution()``
    would answer about the running build no matter which root was asked about.
    Fast-paths direct ``local_operator-*.dist-info`` / ``local-operator-*.dist-info``
    lookup via :class:`PathDistribution` (1 METADATA read instead of opening
    every package in ``site-packages``), falling back to ``distributions(path=...)``
    for ``.egg-info``, non-standard layouts, or patched ``distributions``.
    """
    site = _site_packages(root)
    if site is None:
        return None
    try:
        if distributions is _DEFAULT_DISTRIBUTIONS:
            for pattern in ("local_operator-*.dist-info", "local-operator-*.dist-info"):
                for dist_dir in sorted(site.glob(pattern)):
                    if not dist_dir.is_dir():
                        continue
                    candidate = PathDistribution(dist_dir)
                    name = str(candidate.metadata["Name"] or "").lower().replace("_", "-")
                    if name == DISTRIBUTION_NAME:
                        return candidate
        for found in distributions(path=[str(site)]):
            name = str(found.metadata["Name"] or "").lower().replace("_", "-")
            if name == DISTRIBUTION_NAME:
                return found
    except Exception:  # noqa: BLE001 — an unreadable tree is "no answer here"
        logger.debug("distribution lookup failed under %s", root, exc_info=True)
    return None


def _stamp_at(root: Path) -> BuildStamp | None:
    """The stamp of the install sitting at ``root``, or ``None``.

    Both halves come from that tree: the version out of its own ``dist-info``
    (via :func:`_distribution_at`, which scopes the lookup to that tree's
    ``site-packages``) and the ref out of its own ``.lop-source``.
    """
    found = _distribution_at(root)
    if found is None:
        return None
    return BuildStamp(version=found.version, source_ref=source_ref(root))


def generation_version(generation: Path | None) -> str:
    """The distribution version INSIDE one generation tree, or ``""``.

    THE VERSION HALF OF "which build is this" (design review round 1, D3/D4):
    the human surfaces name a build the way a person reads one — the version,
    the same string ``lop --version`` prints — while the generation NAME stays
    in ``--json`` as provenance. Read by name out of the tree's own
    ``site-packages`` (:func:`_distribution_at`), never by importing, so it
    answers for the generation the POINTER names and for the one a running
    process was exec'd from alike, and ``""`` is the honest answer for a tree
    that was pruned or never carried a distribution — callers then fall back
    to the generation name, which is still true provenance.
    """
    if generation is None:
        return ""
    found = _distribution_at(_generation_install_root(generation))
    return found.version if found is not None else ""


#: How many ancestor levels above a process image may still be its install tree.
#: Two cover every shipped shape (``<root>/bin/<image>``); the bound leaves room
#: for a nested layout without letting the walk wander into an operator's home
#: directory, where an unrelated checkout would be a plausible wrong answer
#: rather than no answer.
_IMAGE_TREE_DEPTH = 4


def version_of_image(image: Path) -> str:
    """The version inside the tree a process image path belongs to, or ``""``.

    WHO ASKS THIS (drill 2026-10-04, F10). Both a supervised unit and a running
    process name an IMAGE — ``…/bin/python3``, ``…/bin/Local Operator``, a
    generation's ``tools/local-operator/bin/…`` — and the tree holding that image
    carries its own distribution in its own ``site-packages``. Reading it answers
    "which build is on disk in the tree this image names" for a plain ``uv tool``
    install, a pip venv and a generation alike, which is the half the generation
    pointer never sees: a flow-installed node's ``installed`` side read the
    pointer and reported ``0.67.2`` beside a 0.67.8 CLI.

    NEAREST-FIRST AND BOUNDED: at most :data:`_IMAGE_TREE_DEPTH` ancestors are
    asked, and only through :func:`_distribution_at`, which reads that tree's OWN
    ``site-packages`` — never ``sys.path``, never an import — so the answer is
    the first ancestor that really carries this distribution. A relative path is
    refused outright: its ancestors are the working directory's, and the answer
    would be about wherever the reader happens to stand. ``""`` covers every miss
    — an interpreter with no install of ours, a pruned tree — and callers render
    it as "not reported" rather than guessing.
    """
    if not image.is_absolute():
        return ""
    for root in image.parents[:_IMAGE_TREE_DEPTH]:
        found = _distribution_at(root)
        if found is not None:
            return found.version
    return ""


def disk_build(root: str | Path | None = None) -> BuildStamp | None:
    """The build a FRESH ``lop`` would load, or ``None`` when there is none.

    The counterpart of :func:`installed_build`, which keeps "THIS process"
    semantics: ``lop --version`` and a runtime's boot sample must describe the
    code in memory, while the build watch, the TUI's skew notice and ``lop
    refresh`` all have to describe the POINTER. Comparing the two is the only
    way "the install moved under me" survives a layout where the running tree is
    never rewritten.

    ``None`` covers three shapes, all of them "no install to fall behind":

    * **this process is not an install at all** — an editable checkout's install
      on disk is its own working tree. Left unguarded, a developer's runtime
      would read the global pointer, retire on a flip and be respawned onto the
      installed ``lop``: a worktree session silently converted into a global
      one, which is the failure ``design-build-skew`` §6.5 rules out;
    * **the pointer is unreadable** — a pruned target, an interrupted flip.
      Every caller treats it as "no evidence of a move", which is the safe
      direction FOR A GENERATION, because a generation's own tree is never
      rewritten. (An install with NO pointer at all is the next section's case,
      not this one.);
    * **the generation carries no distribution** — then the version half cannot
      be answered honestly, and a version-only stamp would be read as a move by
      whoever compares labels (see ``buildwatch.proves_a_move``).

    **NO POINTER AT ALL** (pipx, pip, and a uv tool that was never migrated)
    means the install upgrades IN PLACE: the tree this process imports from is
    the tree a fresh ``lop`` would load, and it is rewritten under a running
    runtime. Answering ``None`` there — what this function did until now — is not
    the safe direction, it is the stranded one: ``buildwatch.build_changed`` never
    sees the rewrite, so an idle runtime on the old build never retires and goes
    on lazy-importing files from the new one (the GuardConsentRefused turns of a
    pipx machine upgraded under six runtimes). So the stamp is read FRESH from
    ``sys.prefix``'s own ``dist-info`` (:func:`_stamp_at` scopes the lookup to
    that tree, never to the running interpreter's cached metadata). A dist-info
    that is missing or mid-rewrite is still ``None``, and the build watch's
    settle window (``buildwatch.BUILD_SETTLE_S``) is what keeps a half-written
    tree from being read as a move. A pointer that EXISTS but does not resolve
    stays ``None``: that is a generation layout, and the rule above applies.

    ``root`` overrides where the stamp is read from, and it is the e2e seam
    (``LOP_BUILD_PREFIX``): a temp directory carrying a fake ``.lop-source`` and
    no distribution of its own, so — exactly as before this layout — the VERSION
    half comes from this interpreter and only the ref is read there.
    """
    if root is not None:
        target = Path(root)
        found = _distribution_at(target)
        if found is not None:
            # A tree that carries its own metadata answers wholesale, which is
            # what makes this usable for any root and not just the seam.
            return BuildStamp(version=found.version, source_ref=source_ref(target))
        return BuildStamp(version=installed_version(), source_ref=source_ref(target))
    try:
        kind = install_kind()
    except Exception:  # noqa: BLE001 — an unreadable kind is "no install"
        return None
    if kind in (InstallKind.EDITABLE, InstallKind.UNKNOWN):
        return None
    target = current_install_root()
    if target is None:
        if is_link(pointer_path()):
            return None
        try:
            target = Path(sys.prefix).resolve()
        except OSError:  # an unresolvable prefix is "no install to read"
            return None
    return _stamp_at(target)


def _new_generation_id(token: str, attempt: int = 1) -> str:
    """A sortable, collision-free directory name for one generation.

    Timestamp first so ``ls`` reads chronologically and a prune can use name
    order and mtime interchangeably; the build token (short commit, or the
    version, or ``pypi``) rides along so a human can tell two generations apart
    without opening them. ``attempt`` is what makes two installs starting in the
    same second land in two directories instead of one.
    """
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    safe = re.sub(r"[^0-9A-Za-z.+-]", "-", token).strip("-") or "build"
    base = f"{stamp}-{safe[:24]}"
    return base if attempt <= 1 else f"{base}-{attempt}"


_P = ParamSpec("_P")
_R = TypeVar("_R")


def _install_mutation(function: Callable[_P, _R]) -> Callable[_P, _R]:
    """Primitive callers cannot accidentally bypass the shared root boundary."""

    @wraps(function)
    def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        with install_transaction.transaction(stable_root(), operation=function.__name__):
            return function(*args, **kwargs)

    return wrapped


def _admit_install() -> None:
    """A census is admission evidence, NOT exclusion of future busy transitions.

    Mutable/in-place installers alone use this admission under the root
    transaction BEFORE their first write. No force escape hatch: an unreadable
    namespace refuses just like a busy one. Immutable preparation/promotion owns
    another tree and retains old roots; it must not call this whole-fleet gate.
    """
    from local_operator.session.runtime import registry
    from local_operator.session.runtime.types import RUN_DIRNAME, SessionRecord

    for root in _config_roots():
        unreachable = _unreachable_namespace(root, RUN_DIRNAME)
        if unreachable is not None:
            if unreachable.unreadable:
                raise UpdateError(
                    f"cannot prove fleet idle at {root}; retry after the namespace is readable"
                )
            continue
        try:
            before = _entry_names(root, RUN_DIRNAME)
            rows = registry.scan(
                root, parse=SessionRecord.from_json, reap=False, check_zombie=False
            )
            after = _entry_names(root, RUN_DIRNAME)
            unreadable, _note = _verdict_from_listing(root / RUN_DIRNAME, before, after, len(rows))
            if unreadable:
                raise UpdateError("the session census was incomplete")
        except Exception as exc:  # noqa: BLE001 — inability to prove idle refuses
            raise UpdateError(
                f"cannot prove fleet idle at {root}: {exc}; retry after it settles"
            ) from exc
        if any(state != "stale" and bool(record.busy) for record, state in rows):
            raise UpdateError(
                f"sessions are busy at {root}; wait until idle and retry (no force install)"
            )


@dataclass(frozen=True)
class PublicationEvidence:
    target: str
    mode: str
    artifact: str
    url: str
    digest: str
    fresh_until: float


_PUBLICATION_FRESH_S = 15.0


def _valid_publication_evidence(evidence: PublicationEvidence) -> bool:
    """Fail-closed validation for caller-supplied :class:`PublicationEvidence`."""
    if not evidence.artifact or Path(evidence.artifact).name != evidence.artifact:
        return False
    parsed = urlparse(evidence.url)
    if parsed.scheme != "https" or parsed.hostname != "files.pythonhosted.org":
        return False
    return bool(re.fullmatch(r"[0-9a-f]{64}", evidence.digest))


def _publication_evidence_from_document(
    target: str, mode: str, document: dict[str, Any]
) -> PublicationEvidence | None:
    """Extract verified, host-compatible :class:`PublicationEvidence` from a live PyPI JSON dict.

    Supports both per-version release documents (``info.version == target``,
    files in ``urls``) and project documents (``urls`` or ``releases[target]``).
    Enforces every fail-closed check: non-yanked, HTTPS ``files.pythonhosted.org``,
    64-hex SHA256 digest, and platform-tag / macOS universal2 match.
    """
    raw_info = document.get("info")
    info: dict[str, Any] | None = raw_info if isinstance(raw_info, dict) else None
    info_matches = info is not None and info.get("version") == target
    if info is not None and info_matches and info.get("yanked"):
        return None
    files: Any = document.get("urls") if info_matches else None
    if not isinstance(files, list) or not files:
        releases = document.get("releases")
        if isinstance(releases, dict):
            files = releases.get(target)
    if not isinstance(files, list):
        return None
    from packaging.tags import sys_tags
    from packaging.utils import InvalidWheelFilename, parse_wheel_filename

    compatible = set(sys_tags())
    normalized_doc = {"info": info if info_matches else {}, "urls": files}
    artifact = _macos_universal2_wheel(normalized_doc, target) if _HOST_IS_MACOS else ""
    for item in files:
        if not isinstance(item, dict) or item.get("yanked"):
            continue
        filename = item.get("filename", "")
        if not isinstance(filename, str) or Path(filename).name != filename:
            continue
        if _HOST_IS_MACOS:
            if filename != artifact:
                continue
        else:
            try:
                name, wheel_version, _, tags = parse_wheel_filename(filename)
            except InvalidWheelFilename:
                continue
            if (
                str(name) != DISTRIBUTION_NAME
                or str(wheel_version) != target
                or not compatible.intersection(tags)
            ):
                continue
        url = item.get("url", "")
        digest = (
            item.get("digests", {}).get("sha256", "")
            if isinstance(item.get("digests"), dict)
            else ""
        )
        if (
            not isinstance(url, str)
            or urlparse(url).scheme != "https"
            or urlparse(url).hostname != "files.pythonhosted.org"
        ):
            continue
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            continue
        return PublicationEvidence(
            target, mode, filename, url, digest, time.monotonic() + _PUBLICATION_FRESH_S
        )
    return None


def _fresh_publication(target: str, mode: str) -> PublicationEvidence | None:
    """Positive bounded evidence, obtained outside the mutation transaction.

    The installer is pinned to the returned artifact URL AND SHA256, not just a
    version/name. Refreshing before promotion must still describe those bytes.
    Background cache fallback intentionally remains unchanged and is not proof.

    A ``latest`` disagreement is re-read before it is refused. PyPI's
    project-JSON endpoint is CDN-cached while the release FILES are not, so a
    run pressed inside the propagation window sees a stale ``info.version``
    for a release it has already downloaded and built — measured 2026-10-24:
    the 0.89.0 wheels were on the index at 20:38:40-45Z, a correct 0.89.0 build
    was refused at 20:42:08Z and again at 20:42:26Z, and a manual retry at
    20:43:22Z succeeded. Three reads ~5 s apart ride that window out; a
    healthy run pays nothing (the first read agrees and never sleeps), and an
    exhausted bound still refuses in the same sentence, so the guard's
    semantics do not move.
    """
    _reach("publish")
    if mode == "source":
        return None
    if not target:
        raise UpdateError("cannot promote an unversioned PyPI candidate; retry lop update")
    confirmed_doc: dict[str, Any] | None = None
    if mode == "latest":
        latest: str | None = None
        for attempt in range(1, _PUBLICATION_CONFIRM_ATTEMPTS + 1):
            # READ, not ``_fetch_pypi_version``: the read object separates "the
            # index did not answer" (a network fault, refuse now) from "the
            # index answered with another version" (the cache window, retry).
            # Collapsing both to ``None`` is what made a dead route look like a
            # publication race in the first report.
            read = _fetch_pypi_read()
            if read.version is None and not read.answered:
                raise PublicationFetchError(
                    f"could not reach PyPI to confirm {target} is published; retry lop update"
                )
            latest = read.version
            if latest == target:
                confirmed_doc = read.document
                break
            if attempt < _PUBLICATION_CONFIRM_ATTEMPTS:
                # INFO, not WARNING: this is a wait, not a failure, and the
                # observed version is the one fact the next occurrence needs.
                logger.info(
                    "PyPI still reports %s as latest, not %s; re-reading in %.0fs "
                    "(attempt %d/%d)",
                    latest or "unconfirmed",
                    target,
                    _PUBLICATION_CONFIRM_DELAY_S,
                    attempt,
                    _PUBLICATION_CONFIRM_ATTEMPTS,
                )
                _sleep(_PUBLICATION_CONFIRM_DELAY_S)
        if latest != target:
            raise PublicationError(
                f"fresh PyPI latest is {latest or 'unconfirmed'}, not {target}; retry lop update"
            )
        if confirmed_doc is not None:
            from_read = _publication_evidence_from_document(target, mode, confirmed_doc)
            if from_read is not None:
                return from_read
    document, complaint = _pypi_release_document(target)
    if (
        document is None
        or not isinstance(document.get("info"), dict)
        or document["info"].get("version") != target
    ):
        raise UpdateError(
            f"cannot freshly confirm published {target}: {complaint or 'version disagrees'}; "
            "retry lop update"
        )
    files = document.get("urls")
    if not isinstance(files, list):
        raise UpdateError(f"PyPI serves no artifacts for {target}; nothing was promoted")
    evidence = _publication_evidence_from_document(target, mode, document)
    if evidence is not None:
        return evidence
    raise UpdateError(
        f"PyPI serves no compatible non-yanked, hash-identified wheel for {target}; "
        "nothing was promoted"
    )


_ARTIFACT_MAX_BYTES = 128 * 1024 * 1024
# A 19.2 MiB macOS wheel took ~65s from PyPI on the affected connection.
# Leave room for slow, progressing transfers within the desktop's 15-minute
# install budget; the separate 5s read timeout still cuts off stalled reads.
_ARTIFACT_DOWNLOAD_S = 240.0


def _candidate_artifact(generation: Path, built: PublicationEvidence) -> Path:
    return generation / "artifact" / built.artifact


def _download_candidate_artifact(generation: Path, built: PublicationEvidence) -> Path:
    """Stage verified bytes before uv, which does NOT enforce URL hash fragments.

    An actual uv tool probe accepted an all-zero #sha256 and wrote empty
    archive_info; neither the fragment nor PEP 610 can attest content integrity.
    Own the download instead: bounded time/size, no redirect, and SHA256 before
    a local wheel is offered to uv. This runs outside the root transaction.
    """
    import httpx

    _reach("download")
    destination = _candidate_artifact(generation, built)
    destination.parent.mkdir()
    staging = destination.with_name(destination.name + ".tmp")
    deadline = time.monotonic() + _ARTIFACT_DOWNLOAD_S
    digest = hashlib.sha256()
    total = 0
    try:
        with httpx.stream(
            "GET", built.url, timeout=_FETCH_TIMEOUT_S, follow_redirects=False
        ) as response:
            response.raise_for_status()
            with staging.open("xb") as output:
                for chunk in response.iter_bytes():
                    total += len(chunk)
                    if time.monotonic() > deadline or total > _ARTIFACT_MAX_BYTES:
                        raise UpdateError(
                            "artifact download exceeded its time/size bound; nothing was installed"
                        )
                    output.write(chunk)
                    digest.update(chunk)
        if digest.hexdigest() != built.digest:
            raise UpdateError(
                "downloaded artifact SHA256 disagrees with publication; nothing was installed"
            )
        staging.rename(destination)
        return destination
    except (OSError, httpx.HTTPError) as exc:
        raise UpdateError(f"candidate artifact download failed: {exc}; retry lop update") from exc
    finally:
        staging.unlink(missing_ok=True)


def _verify_candidate_origin(generation: Path, built: PublicationEvidence) -> None:
    """Rehash owned artifact and require uv's origin to name that exact file."""
    artifact = _candidate_artifact(generation, built)
    try:
        digest = hashlib.sha256()
        with artifact.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        candidate = _distribution_at(_generation_install_root(generation))
        origin = json.loads(candidate.read_text("direct_url.json") or "{}") if candidate else {}
    except (ValueError, OSError) as exc:
        raise UpdateError("candidate artifact origin is unreadable; nothing was promoted") from exc
    if (
        not isinstance(origin, dict)
        or origin.get("url") != artifact.resolve().as_uri()
        or digest.hexdigest() != built.digest
    ):
        raise UpdateError(
            "candidate artifact origin/digest disagrees with publication proof; "
            "nothing was promoted"
        )


def _reuse_exact_current(built: PublicationEvidence | None) -> Path | None:
    """An identical exact artifact can return current without another build.

    Version alone is insufficient (same-version source snapshots differ). Reuse
    only a finished owned generation whose retained wheel/origin and applicable
    signature positively match fresh target evidence, then fence fresh current.
    Failed identity proof means build normally, never a speculative no-op.
    """
    if built is None or built.mode != "exact":
        return None
    current = current_generation()
    if current is None or generation_version(current) != built.target:
        return None
    if (current / install_transaction.ATTEMPT_NAME).exists() or not (
        _generation_install_root(current) / ".lop-source"
    ).is_file():
        return None
    try:
        _verify_candidate_origin(current, built)
        _verify_signed_candidate(current, built.mode)
    except UpdateError:
        return None
    with install_transaction.transaction(stable_root(), operation="reuse exact artifact"):
        # Reuse changes no imported tree: busy runtimes keep their own immutable
        # roots. Fresh artifact/current fencing, not fleet idleness, admits this.
        if (
            current_generation() == current
            and generation_version(current) == built.target
            and time.monotonic() < built.fresh_until
            and not (current / install_transaction.ATTEMPT_NAME).exists()
        ):
            return current
    return None


#: Bounds on the source-generation carry-over search: ``current`` first, then
#: newest-first local generations, never an unbounded scan of install history.
_KEYAGENT_CARRYOVER_MAX_DIRS = 64
_KEYAGENT_CARRYOVER_MAX_SOURCES = 16


def _source_keyagent_bundle(generation: Path) -> Path | None:
    site = _site_packages(_generation_install_root(generation))
    if site is None:
        return None
    return site / "local_operator" / "operator" / "macos" / "lop-keyagent.app"


def _keyagent_bundle_verifies(app: Path | None) -> bool:
    """Whether ``app`` is a real bundle directory passing ``verify_bundle``.

    Never executes the helper: ``verify_bundle`` runs only ``codesign`` and
    ``security cms`` pre-flights. Missing directories return False without
    spawning a subprocess at all.
    """
    if app is None or is_link(app) or not app.is_dir():
        return False
    import subprocess

    from local_operator.operator.macos.keyagent import KeyagentError, verify_bundle

    try:
        verify_bundle(app)
    except (KeyagentError, OSError, subprocess.TimeoutExpired):
        return False
    return True


def _secure_enclave_anchor_usable() -> bool:
    """Whether this host has an installed, root-owned ``secure-enclave`` anchor.

    ``load_anchor`` never raises and never follows a symlink. Read at call time
    (not import time) so tests can monkeypatch ``trust.load_anchor`` and never
    consult the machine's real ``/Library`` anchor.
    """
    from local_operator.operator.trust import load_anchor

    loaded = load_anchor()
    return bool(
        loaded.usable and loaded.anchor is not None and loaded.anchor.backend == "secure-enclave"
    )


def _keyagent_carryover_sources(generation: Path) -> list[Path]:
    """Donor generations for a key-agent carry-over, in priority order.

    ``current`` comes first (the install whose Touch ID signing we must preserve),
    then other generations newest-first by mtime. Symlinks, non-directories,
    ``.partial``/``.attempt`` names, in-flight trees holding an attempt record,
    and the candidate itself are all excluded.
    """
    gen_resolved = generation.resolve()
    current = current_generation()

    def _mtime(path: Path) -> float:
        try:
            return path.lstat().st_mtime
        except OSError:
            return 0.0

    gdir = generations_dir()
    try:
        raw = list(gdir.iterdir()) if gdir.is_dir() else []
    except OSError:
        raw = []
    ordered = sorted(raw, key=lambda p: (_mtime(p), p.name), reverse=True)

    out: list[Path] = []
    seen: set[Path] = set()
    for path in ([current] if current is not None else []) + ordered:
        try:
            resolved = path.resolve()
        except (OSError, RuntimeError):
            continue
        if resolved == gen_resolved or resolved in seen:
            continue
        seen.add(resolved)
        if is_link(path) or not path.is_dir():
            continue
        if path.name.endswith(".attempt") or ".partial" in path.name:
            continue
        if (path / install_transaction.ATTEMPT_NAME).exists():
            continue
        out.append(path)
        if len(out) >= _KEYAGENT_CARRYOVER_MAX_DIRS:
            break
    return out


def _ensure_source_keyagent(generation: Path) -> None:
    """Carry a verified signed ``lop-keyagent.app`` into a macOS source candidate.

    WHY: source builds omit ``lop-keyagent.app`` because only CI's signed build
    injects it into the PyPI macOS universal2 wheel. ``lop-update`` run right after
    a release merges (or on an unreleased ref) falls back to a source build; before
    this carry-over it promoted a generation with no helper and broke Secure Enclave
    Touch ID signing host-wide while the root-owned anchor still said
    ``secure-enclave``.

    READ-ONLY SOURCE, BYTE-PRESERVING COPY. Donor generations are never modified;
    ``shutil.copytree(..., symlinks=True)`` copies bytes, modes and internal bundle
    symlinks into THIS un-promoted candidate, the exec bit on
    ``Contents/MacOS/lop-keyagent`` is ensured, and ``verify_bundle`` runs on the
    DESTINATION path (so a broken copy or stale signature never passes on the
    donor's say-so). Any partial copy from a failing donor is removed and the next
    donor tried.

    PROTOCOL SAFETY. ``KeyagentClient`` checks ``PROTOCOL`` on every reply and
    raises ``KeyagentError("protocol", ...)`` when the carried helper's protocol
    differs from this runtime's, so a helper carried from another build can never
    silently sign the wrong bytes — it fails closed before signing.
    """
    if not _HOST_IS_MACOS:
        return
    import subprocess

    from local_operator.operator.macos.keyagent import KeyagentError, verify_bundle

    dest = _source_keyagent_bundle(generation)
    if dest is None:
        raise UpdateError("candidate has no site-packages; nothing was promoted")
    if _keyagent_bundle_verifies(dest):
        return

    tried = 0
    for source in _keyagent_carryover_sources(generation):
        if tried >= _KEYAGENT_CARRYOVER_MAX_SOURCES:
            break
        src = _source_keyagent_bundle(source)
        if src is None or is_link(src) or not src.is_dir():
            continue
        if not _keyagent_bundle_verifies(src):
            continue
        tried += 1
        # Clear any unverified bundle already in the candidate so copytree never
        # merges into a stale tree. ``dest`` lives inside our own candidate.
        if dest.exists() or is_link(dest):
            _remove_tree(dest)
        try:
            shutil.copytree(src, dest, symlinks=True)
            exe = dest / "Contents" / "MacOS" / "lop-keyagent"
            if exe.exists() and not os.access(exe, os.X_OK):
                os.chmod(exe, exe.stat().st_mode | 0o111)
            verify_bundle(dest)
        except (KeyagentError, OSError, shutil.Error, subprocess.TimeoutExpired) as exc:
            logger.info(
                "key agent carry-over from %s did not verify on destination (%s); "
                "trying the next source generation",
                source.name,
                exc,
            )
            _remove_tree(dest)
            continue
        logger.info(
            "carried verified lop-keyagent.app into %s from %s",
            generation.name,
            source.name,
        )
        return


def _verify_signed_candidate(generation: Path, mode: str) -> None:
    if not _HOST_IS_MACOS:
        return
    import subprocess

    from local_operator.operator.macos.keyagent import KeyagentError, verify_bundle

    site = _site_packages(_generation_install_root(generation))
    if mode == "source":
        dest = _source_keyagent_bundle(generation)
        if dest is None:
            raise UpdateError("candidate has no site-packages; nothing was promoted")
        if dest.exists() or is_link(dest):
            # A carried/existing bundle is verified on the candidate path itself;
            # a partial or corrupt copy is never promoted even off SE hosts.
            try:
                verify_bundle(dest)
            except (KeyagentError, OSError, subprocess.TimeoutExpired) as exc:
                raise UpdateError(
                    f"candidate signed key agent verification failed: {exc}; nothing was promoted"
                ) from exc
            return
        if _secure_enclave_anchor_usable():
            raise UpdateError(
                "snapshot source build has no lop-keyagent.app and none could be carried "
                "from an existing generation; promoting it would break Secure Enclave "
                "Touch ID signing on this host. Run `lop update` for the published PyPI "
                "macOS wheel instead, or run `lop operator init --backend file-only` only "
                "if you deliberately want a file-only key. Nothing was promoted"
            )
        return
    if site is None:
        raise UpdateError("candidate has no site-packages; nothing was promoted")
    try:
        verify_bundle(site / "local_operator" / "operator" / "macos" / "lop-keyagent.app")
    except (KeyagentError, OSError, subprocess.TimeoutExpired) as exc:
        raise UpdateError(
            f"candidate signed key agent verification failed: {exc}; nothing was promoted"
        ) from exc


@contextmanager
def _promotion_transaction(
    generation: Path, target: str, mode: str, built: PublicationEvidence | None
) -> Iterator[None]:
    """Refresh outside lock; an expired wait releases before fetching again.

    Three bounded attempts prevent a permanently contended root from turning a
    freshness requirement into an unbounded loop. Signature verification uses
    the existing bounded verifier and never executes the candidate helper.
    """
    if mode == "source" and _HOST_IS_MACOS:
        # Carry-over BEFORE verification and before the pointer-flip transaction,
        # so every promotion path through here preserves Secure Enclave signing.
        _ensure_source_keyagent(generation)
    # Also enforces the secure-enclave-anchor requirement on source candidates,
    # as belt-and-braces for every caller of _promotion_transaction.
    _verify_signed_candidate(generation, mode)
    if built is not None:
        _verify_candidate_origin(generation, built)
    for _attempt in range(3):
        evidence = _fresh_publication(target, mode)
        if built is not None and (
            evidence is None
            or (evidence.artifact, evidence.url, evidence.digest)
            != (built.artifact, built.url, built.digest)
        ):
            raise UpdateError(
                "published candidate artifact changed while building; retry lop update"
            )
        # The gate above re-read the index, which marks ``publish``; from here
        # the run is promoting (the pointer flip and marker writes happen inside
        # the yield), so a failure there must not be reported as a stale index.
        _reach("promote")
        with install_transaction.transaction(stable_root(), operation="promote candidate") as held:
            if evidence is not None and time.monotonic() >= evidence.fresh_until:
                continue
            held.validate(stable_root())
            yield
            return
    raise UpdateError(
        "publication evidence expired waiting for install root; retry when it settles"
    )


def generation_version_from_root(root: Path) -> str:
    found = _distribution_at(root)
    return found.version if found is not None else ""


def _register_candidate(
    token: str, target: str, mode: str, source_identity: str = ""
) -> tuple[Path, str, str]:
    with install_transaction.transaction(stable_root(), operation="register candidate"):
        # Preparation owns a distinct generation and cannot rewrite a runtime's
        # imports. An unreadable/busy fleet therefore does not block registration;
        # duplicate-attempt and current-root identity checks remain authoritative.
        baseline = str(current_generation() or "")
        for candidate in generations_dir().iterdir() if generations_dir().is_dir() else ():
            record = install_transaction.read_record(candidate / install_transaction.ATTEMPT_NAME)
            if (
                record
                and record.get("target") == target
                and (
                    (
                        mode == "source"
                        and record.get("mode") == "source"
                        and record.get("source_identity") in (None, source_identity)
                    )
                    or (mode != "source" and record.get("mode") != "source")
                )
                and install_transaction.attempt_alive(record) is not False
            ):
                raise UpdateError(
                    f"another candidate for {target or token} is building; retry when it settles"
                )
        generation = _reserve_generation(token)
        nonce = install_transaction.register_attempt(
            generation, target=target, mode=mode, baseline=baseline, source_identity=source_identity
        )
        return generation, nonce, baseline


def _check_promotion(
    generation: Path, nonce: str, baseline: str, target: str, mode: str, note: str
) -> None:
    # A pointer commit affects future starts, never the immutable trees held by
    # existing runtimes. Keep all ownership/fresh-current/stale-candidate fences
    # below; the mutable installer alone needs the whole-fleet idle admission.
    if generation.parent.resolve() != generations_dir().resolve() or is_link(generation):
        raise UpdateError("candidate does not belong to this install root; nothing was promoted")
    candidate_version = generation_version(generation)
    if target and candidate_version != target:
        raise UpdateError(
            f"candidate version is {candidate_version or 'unknown'}, not {target}; "
            "nothing was promoted"
        )
    current = current_generation()
    fresh_version = generation_version(current)
    current_version = parse_version(fresh_version)
    target_version = parse_version(target)
    changed = str(current or "") != baseline
    if changed and (
        current_version is None or target_version is None or current_version == target_version
    ):
        raise UpdateError(
            "current changed to an equal-version or unorderable build; "
            "retry against the fresh install"
        )
    if current_version and target_version and current_version > target_version:
        if DOWNGRADE_NOTE not in note or str(current or "") != baseline:
            raise UpdateError(
                f"current is already {fresh_version}; refusing stale candidate {target}; "
                "retry lop update"
            )
    if mode == "source" and str(current or "") != baseline:
        raise UpdateError(
            "current changed while the snapshot built; retry against the fresh install"
        )
    # Check ownership without retiring it yet: a refused flip must still know
    # which candidate its cleanup owns. Retirement follows the successful swap.
    record = install_transaction.read_record(generation / install_transaction.ATTEMPT_NAME)
    if (
        record is None
        or record.get("nonce") != nonce
        or record.get("pid") != os.getpid()
        or record.get("candidate") != str(generation.resolve())
        or record.get("root") != str(install_transaction.canonical_root(stable_root()))
    ):
        raise UpdateError("candidate ownership changed; nothing was promoted")


@_install_mutation
def _reserve_generation(token: str) -> Path:
    """Create this generation's directory exclusively, and return it.

    ``os.mkdir`` WITHOUT ``exist_ok`` is the whole point: two installs starting
    in the same second must not both aim uv at one path, because uv would then
    upgrade the tree the other one is still writing instead of building beside
    it. The loser takes the next name.
    """
    try:
        generations_dir().mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise UpdateError(f"could not create {generations_dir()}: {exc}") from exc
    for attempt in range(1, 100):
        candidate = generations_dir() / _new_generation_id(token, attempt)
        try:
            os.mkdir(candidate)
        except FileExistsError:
            continue
        except OSError as exc:
            raise UpdateError(f"could not create {candidate}: {exc}") from exc
        return candidate
    raise UpdateError("too many generations share one timestamp")


def _discard_candidate(generation: Path, nonce: str) -> None:
    """Failure/cancellation may remove only this attempt, never fresh current."""
    try:
        with install_transaction.transaction(stable_root(), operation="discard candidate"):
            if current_generation() == generation.resolve():
                return
            record = install_transaction.read_record(generation / install_transaction.ATTEMPT_NAME)
            if record and record.get("ever_exposed"):
                # Current/rollback absence cannot prove a runtime never saw B.
                return
            if record and record.get("nonce") == nonce and record.get("pid") == os.getpid():
                install_transaction.finish_attempt(generation, nonce)
                _remove_tree(generation)
    except (OSError, UpdateError):
        # A failed cleanup retains an owned record for crash-safe later prune,
        # and must not replace the refusal/cancellation that reached this path.
        logger.debug("candidate cleanup could not finish", exc_info=True)


def _discard_prepared_candidate(
    operation: install_transaction.UpdateOperation,
    generation: Path,
    nonce: str,
    exc: BaseException,
) -> None:
    """Finalize a failed pre-promotion operation and discard its candidate.

    WHY ADVANCE ``failed`` EXPLICITLY: ``_discard_candidate`` removes the attempt
    record and tree, but the durable operation record lives under the stable
    root's ``.update-operations/`` and outlives the tree. ``recovery_manifest``
    treats ``phase in {"queued", "preparing", "prepared"}`` as a live ref
    (``prepared_ref``) forever — a refused source install that only discarded its
    tree leaked a protected active operation slot toward the admission cap.
    Only mark ``failed`` while the pointer does not name this candidate (never
    overwrite ``promoted`` after an exposed flip).
    """
    try:
        exposed = current_generation() == generation.resolve()
    except OSError:
        exposed = False
    if not exposed:
        try:
            operation.advance("failed", failure=type(exc).__name__)
        except install_transaction.InstallTransactionError:
            logger.debug("could not mark update operation failed", exc_info=True)
    _discard_candidate(generation, nonce)


def _generation_env(generation: Path) -> dict[str, str]:
    """The environment that aims uv at ONE generation root.

    ``UV_TOOL_DIR``/``UV_TOOL_BIN_DIR`` are the whole mechanism — uv honours both
    (verified on uv 0.9.x: ``<gen>/tools/local-operator`` becomes the venv and the
    console scripts land in ``<gen>/bin``). The bin directory exists only to keep
    uv away from the REAL ``~/.local/bin``, whose entries are this layout's
    stable launchers and must not be rewritten by an installer.

    THE BIN DIRECTORY IS SPELLED BY :func:`_interpreter_dir`, and the hardcoded
    ``"bin"`` this replaces was the only spelling in the module that disagreed
    with the three helpers beside it (:func:`_venv_interpreter`,
    ``_link_generation_bin``, :func:`write_stable_launchers`). On Windows uv
    writes its launchers as ``<name>.exe`` into ``Scripts``, so a generation
    built with ``bin`` would have been one whose scripts every reader looked for
    in ``Scripts`` and found nothing — the silent half-layout this module's own
    ``_console_script_names`` comment calls the failure nobody reproduces.

    ``UV_COMPILE_BYTECODE`` MAKES A GENERATION SHIP ITS BYTECODE. uv leaves it
    out by default, so the first sessions on every new build each compiled the
    whole import graph themselves, all at once, because a release is exactly
    when the fleet restarts. Measured on a loaded host (n=3 each, medians): a
    runtime that compiled its own imports took 20.9 s to bind and published at
    315 MB, against 8.5 s and 258 MB for one that read a ``.pyc``. An explicit
    value in the environment still wins. It costs about 130 MB of disk per build.

    ``PYTHONPYCACHEPREFIX`` IS DROPPED, because uv's compiler honours it. The
    desktop app sets it for everything it starts, so an update begun there would
    write every ``.pyc`` into the app's shared cache and none into the build: no
    gain for the build, and files that pruning the build never reclaims. A
    runtime that itself runs under the prefix still reads that cache instead of
    these files, and keeps the warm-up in :mod:`local_operator.bytecode`.
    """
    inherited = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPYCACHEPREFIX", "PYTHONDONTWRITEBYTECODE")
    }
    return {
        "UV_COMPILE_BYTECODE": "1",
        **inherited,
        "UV_TOOL_DIR": str(generation / "tools"),
        "UV_TOOL_BIN_DIR": str(generation / _interpreter_dir()),
    }


def _remove_tree(path: Path) -> bool:
    """Best-effort removal of a tree this module owns; ``True`` when it is gone.

    Never raises: it runs on the failure paths of an install, where the error the
    caller is about to report is the one worth keeping.

    IT RESTORES WRITE BITS AND RETRIES, because the trees this is called on can be
    read-only. The shape is not hypothetical: a migration from a ``bin/`` without
    write permission fails the rebinding step (that is the shape the refusal is
    for), and ``shutil.rmtree`` needs write permission on every directory it
    empties — so the refusal promising "the copy is removed" left the ~136 MB copy
    behind, and ``lop install prune``, which removes through this same helper,
    reported such a generation as removed while it stayed on disk (review round 3,
    R3-2). The retry only ever ADDS write permission, and only to paths that are
    really INSIDE the tree it was asked to delete — see ``_inside``, because the
    obvious version of that scoping was wrong (review round 4, R4-1). That
    combination is what makes it safe in a function that must not raise.

    The return value exists for the same reason: a caller that PRINTS a removal
    has to know whether one happened.
    """
    if path.parent.resolve() == generations_dir().resolve():
        try:
            with install_transaction.transaction(stable_root(), operation="remove generation"):
                if path.resolve() == current_generation() or install_transaction.attempt_protected(
                    path
                ):
                    return False
                return _remove_tree_unlocked(path)
        except UpdateError:
            return False
    return _remove_tree_unlocked(path)


def _remove_tree_unlocked(path: Path) -> bool:
    """The existing removal mechanics; install-owned callers are fenced above."""
    try:
        present = path.exists() or is_link(path)
    except (OSError, RuntimeError):
        # ``Path.exists`` reaches ELOOP through ``stat()``, and pathlib raises
        # that as a RuntimeError rather than answering False (measured on 3.12:
        # a self-referential link). Something is there under a name this process
        # cannot resolve, and "there" is the answer this guard needs.
        present = True
    if not present:
        return True

    try:
        root = path.resolve()
    except (OSError, RuntimeError):
        # A dangling path, or a symlink LOOP — which is the input rmtree is
        # about to refuse, and the reason ``resolve()`` cannot be left unguarded
        # in a function documented never to raise (review round 5, R5-2: the
        # loop escaped as a RuntimeError where the previous head returned
        # False). Falling back to the spelling we were given keeps the
        # containment test below meaningful.
        root = path

    def _inside(candidate: Path) -> bool:
        """Is ``candidate`` a REAL path inside the tree being deleted?

        BOTH HALVES ARE LOAD-BEARING. ``shutil.rmtree`` reports a top-level
        SYMLINK by handing the callback ``os.path.islink`` and the link itself,
        and the unlink of a symlink entry does the same with the entry — while
        ``stat`` and ``chmod`` FOLLOW links. Restoring owner bits through one
        would reach the link's target, a directory this call was never asked to
        touch (review round 4, R4-1, measured: the retry chmod'ed the target of a
        link handed to ``rmtree``). ``resolve()`` alone is not enough either: it
        would resolve the link INTO ``root`` and answer "inside" for a path that
        is not the tree.
        """
        try:
            if is_link(candidate):
                return False
            return candidate.resolve().is_relative_to(root)
        except (OSError, RuntimeError):  # pragma: no cover — gone, or a loop
            return False

    def _with_write_bits(
        function: Callable[[str], object], target: str, error: BaseException
    ) -> None:
        # ``rmtree`` hands us the call that failed. For an unlink inside a
        # directory that is not writable, the missing bit is the PARENT's, so both
        # it and the target get their owner bits back before the one retry.
        for candidate in {Path(target).parent, Path(target)}:
            if not _inside(candidate):
                continue
            try:
                os.chmod(candidate, os.stat(candidate).st_mode | 0o700)
            except OSError:  # pragma: no cover — gone, or not ours to chmod
                # ``exc_info=True``, not the exception that triggered the handler:
                # that traceback is about a different call (review round 4, R4-2).
                logger.debug("could not make %s writable", candidate, exc_info=True)
        if function not in (os.unlink, os.rmdir):
            # ONLY THE TWO ONE-PATH REMOVALS ARE RETRIED, which is a different
            # test from the one this had. ``rmtree`` reports two other shapes:
            #
            # * ``os.path.islink`` — the TOP-LEVEL notification, where the path it
            #   was handed is a symlink and it refused to touch it;
            # * ``os.open`` — its own ``ELOOP`` from the fd walk, which re-issued
            #   with a single path is a ``TypeError``, not a retry (measured:
            #   ``open() missing required argument 'flags'``; QA round 3, Q3 — the
            #   function's "never raises" contract was still broken on a loop).
            #
            # The INNER form — unlinking a symlink ENTRY inside the tree — arrives
            # as ``os.unlink`` with a target that is also a symlink, and that retry
            # is both needed and safe: ``unlink`` removes the link itself, never its
            # target. Gating on ``Path(target).is_symlink()`` instead made a
            # read-only ``bin/`` holding a venv's symlinks unremovable — the R3-2
            # shape, reintroduced by its own fix (review round 5, R5-1).
            return
        try:
            function(target)
        except (OSError, TypeError):
            # TypeError for the same reason: a callable this code cannot re-issue
            # with a path must not take the caller down with it.
            logger.debug("could not remove %s", target, exc_info=True)

    try:
        shutil.rmtree(path, onexc=_with_write_bits)
    except OSError:
        logger.debug("could not remove %s", path, exc_info=True)
    if path.exists() or is_link(path):
        # Announced rather than swallowed: every caller's message about this tree
        # (a refusal, a ``removed:`` line) claims it is gone.
        logger.warning("could not remove %s; it is still on disk", path)
        return False
    return True


#: Operator-facing phrasing for :func:`procname.publish_team_runtime_result`
#: reason codes in the ``lop update`` warning (log text, not catalogue copy).
_TEAM_SKIP_REASONS = {
    "needs-always-allow": '"Always Allow" was not confirmed in `lop permissions setup`',
    "no-terminal": "no terminal to answer a keychain prompt",
    "unsupported-interpreter": "this Python build cannot be bundled",
    "app-missing": "the desktop app is not installed",
    "team-mismatch": "the desktop app's team differs from the recorded signing team",
    "no-requirement": "the desktop app's designated requirement is unreadable",
    "signing-failed": "codesign failed",
    "error": "unexpected error",
}


def _publish_team_runtime(generation: Path, *, allow_prompt: bool = False) -> None:
    """Publish the TEAM-signed runtime bundle for ``generation``'s Python, if opted in.

    WHY HERE, BEFORE THE FLIP: the team image (``com.local-operator``, the
    desktop app's own privacy row) is the one thing on the session path that
    may NOT be built at spawn time — signing with a Developer ID can raise the
    keychain dialog, and a session start must never put a dialog on screen.
    ``lop update`` is the moment the operator asked for a new build, so it is
    where a new Python build gets its team image; every runtime started from
    the new generation then selects it over the ad-hoc flavor.

    Guarded and no-raise in :func:`procname.publish_team_runtime` (darwin,
    passwd HOME, no root/config override, a recorded opt-in from
    ``lop permissions setup``, an installed app of the same team). A failure
    only means runtimes keep the ad-hoc "Local Operator Runtime" row; the
    update itself is never refused for it.

    ``allow_prompt`` is True only from the ``lop update`` CLI entry: there the
    operator is at a terminal they started the update from, so a keychain
    dialog is theirs to answer. Every other caller (the TUI's ``/update``, mesh
    updates, the bootstrap) leaves it False and signs only after a recorded
    "Always Allow" (review round 1, R2).

    An opted-in host whose team image did NOT come back is told so at warning
    level with the reason, because the next Python build's runtimes then land
    on the "Local Operator Runtime" row, which may never have been granted —
    a silent debug line left Screen Recording failing with no explanation
    (UX round 1, U5). Hosts that never opted in (and isolated rigs, which are
    refused before the opt-in is even read) stay at debug.
    """
    try:
        from local_operator import procname

        result = procname.publish_team_runtime_result(
            _venv_interpreter(_generation_install_root(generation)), allow_prompt=allow_prompt
        )
        if result.image is not None:
            logger.info("team-signed runtime image ready: %s", result.image)
        elif result.reason == "not-opted-in" or str(result.reason).startswith("refused:"):
            logger.debug("team runtime image not published: %s", result.reason)
        else:
            logger.warning(
                "team signing skipped (%s%s): runtimes of this Python build use the "
                '"Local Operator Runtime" privacy row; run `lop permissions setup` '
                "from a terminal to sign it",
                _TEAM_SKIP_REASONS.get(str(result.reason), str(result.reason)),
                f": {result.detail}" if result.detail else "",
            )
    except Exception:  # noqa: BLE001 — an identity is never a reason to fail an update
        logger.debug("team runtime image not published", exc_info=True)


@_install_mutation
def flip_pointer(generation: Path) -> None:
    """Point ``current`` at ``generation``, atomically.

    A staged symlink plus ``os.rename``, and the staging name is a SIBLING of the
    pointer so the rename cannot cross a filesystem. ``os.rename`` over an
    existing symlink is the atomic step: there is no instant at which
    ``current`` is missing or dangling, so a process that execs ``lop`` while a
    flip is in flight resolves one generation or the other. The generation is
    checked to exist first — a pointer to a directory that is not there is the
    one state every reader of this layout gets to avoid by construction.
    """
    if not generation.is_dir():
        raise UpdateError(f"refusing to point current at a missing generation: {generation}")
    pointer = pointer_path()
    pointer.parent.mkdir(parents=True, exist_ok=True)
    # ``target_is_directory=True`` is a NO-OP on POSIX (the parameter is
    # accepted and ignored there) and decides the link's TYPE on Windows,
    # where a symlink is created as a file link by default and a file link
    # to a directory is not a directory: every read through it fails. The
    # target is a generation root, so the flag is not optional there. It
    # does not make the call privilege-free — see
    # :func:`generation_layout_supported` — which is why the flip below is
    # only reached on a platform where the link can be made at all.
    #
    # The staging link is ``current.tmp-<pid>.<thread>.<hex>``: per write, so two
    # threads flipping at once never share it, and still the ``current.tmp-*``
    # shape :func:`_sweep_staging_links` reclaims after a kill -9. The writer
    # removes it itself on any failure.
    atomic_symlink(pointer, generation, target_is_directory=True, marker="tmp")


def _write_executable(path: Path, text: str) -> bool:
    """Write ``text`` at ``path`` mode 0755, atomically, if it differs.

    The comparison is what keeps the common path free of writes: a daemon
    installer runs on every ``lop update``, and rewriting a shim that is already
    byte-identical would churn the file's mtime for nothing. The write itself is
    a temp file plus ``os.rename`` in the same directory, so no reader can
    observe a half-written shim (a launchd restart landing mid-write would
    otherwise execute whatever prefix had reached the disk).
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file() and path.read_text(encoding="utf-8") == text:
            return True
        handle, name = tempfile.mkstemp(dir=str(path.parent), prefix=f"{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                stream.write(text)
                stream.flush()
                os.fsync(stream.fileno())
            os.chmod(name, 0o755)
            os.rename(name, path)
        except BaseException:
            Path(name).unlink(missing_ok=True)
            raise
        return True
    except OSError:
        logger.debug("could not write %s", path, exc_info=True)
        return False


def _may_name_the_shim() -> bool:
    """May THIS process render a plist / systemd unit against the stable shim?

    TWO SHAPES QUALIFY, and the second is the one review round 1 (R-2) found
    missing: a process that already runs out of a generation (the ordinary case),
    and an INSTALLED distribution that is not one yet — ``uv tool``, pipx or pip
    (every kind except ``editable``/``unknown``) on a machine whose pointer has
    already moved to a generation, which is exactly the post-migration state. In
    that state the shim exists and names the current build, so a unit rendered
    against it runs the machine's install; keeping the
    legacy venv in the plist instead would name the tree that is no longer
    current.

    A SOURCE CHECKOUT never qualifies, and that is the guard this predicate
    inherits from ``_repair_refusal``: a dev tree must not repoint the operator's
    daemons at itself, and rendering a unit that runs the machine's install from
    a worktree would be the same surprise in the other direction.
    """
    if not generation_layout_supported():
        # NO SUPERVISED UNIT EXISTS OFF POSIX for the shim to serve, and the shim
        # is a `/bin/sh` script besides: `CreateProcess` has no shebang handling,
        # so on Windows the file would be written and be UNEXECUTABLE by anything
        # that named it. A unit rendered against it would name a program that can
        # only fail, which is the shape `ensure_daemon_image` already refuses for
        # a missing pointer ("a shim that can only exit 78 is worse than no
        # shim"). Saying `None` here keeps every installer on its pre-generation
        # shape — a real interpreter path — instead.
        return False
    if _is_generation_install():
        return True
    return install_kind() in (InstallKind.UV_TOOL, InstallKind.PIPX, InstallKind.PIP)


def daemon_image() -> Path | None:
    """The stable interpreter path a supervised unit should name, or ``None``.

    THE READ HALF of :func:`ensure_daemon_image`, and separate from it because
    rendering a plist is not allowed to write: ``lop mobile status`` and every
    test of ``render_plist`` go through here, and a status command that plants a
    file is a surprise with no upside.

    ``None`` unless this process may name a machine-level artefact
    (:func:`_may_name_the_shim`) AND the machine has a pointer AND the shim is
    already there. All three matter: a source checkout has no business naming the
    operator's install, a machine with no layout has nothing to point at, and a
    shim that does not exist is a unit that cannot start. With ``None`` every
    caller keeps its pre-generation shape, which still works.
    """
    if not _may_name_the_shim():
        return None
    if not is_link(pointer_path()):
        return None
    path = daemon_image_path()
    return path if path.is_file() else None


@_install_mutation
def ensure_daemon_image(generation: Path | None = None) -> Path | None:
    """Write the stable interpreter shim supervised units name, or ``None``.

    Called from the install paths (a new generation, and the migration), so the
    file a plist names exists before any plist is rendered against it.

    ``generation`` is how a caller that is NOT itself a generation install asks
    for the shim anyway, and the migration is exactly that caller: it runs from
    the legacy tree while creating a generation, so a gate on "is THIS process a
    generation install" answered ``None`` there and left the shim unwritten.
    Measured after a real ``lop install migrate`` (QA round 1, Q3: ``<stable>/bin/
    python3`` did not exist) and named by review round 1 (R-2): the four
    installers then kept rendering plists that name a path inside the legacy
    venv — the shape this shim exists to remove. The shim is a MACHINE-level
    artefact (it resolves ``current`` for whatever generation is current), so a
    caller that has just created a generation may offer it.

    An explicitly passed path must still BE one of our generations. This is the
    one writer of a file the operator's daemons will execute, and "a caller said
    so" is not a licence to plant it anywhere.
    """
    if not generation_layout_supported():
        # Asked FIRST, because the ``generation`` branch below is an explicit
        # override of :func:`_may_name_the_shim` and would otherwise write the
        # unexecutable POSIX shim on a platform with no daemon supervisor.
        return None
    if generation is not None:
        if not _is_generation_install(generation):
            return None
    elif not _may_name_the_shim():
        return None
    if not is_link(pointer_path()):
        # The shim execs ``current``. With no pointer there is nothing for it to
        # name, and a shim that can only exit 78 is worse than no shim: the
        # installers would render a plist naming a program that is guaranteed to
        # fail. Asked of the LINK rather than of ``current_generation()`` so a
        # transient read failure cannot silently skip the write.
        return None
    path = daemon_image_path()
    if not _write_executable(path, _DAEMON_SHIM):
        return None
    if _HOST_IS_MACOS:
        # After the shim, never before: the launcher execs the shim, so a launcher
        # planted beside a missing shim would be a Program guaranteed to exit 78.
        ensure_daemon_launcher(generation)
    return path


# ---------------------------------------------------------------------------
# The CI-signed launcher: the `Program` of every LaunchAgent on a macOS wheel.
#
# WHY. Background Task Management (System Settings > Login Items and the
# "… can run in the background" banner) names a legacy LaunchAgent after the code
# at its plist's `Program`. Measured on macOS 27.2, 2026-11-14 (AGENTS.md, "BTM
# attribution"): an unsigned Program is named after its FILE NAME — the shim above
# made six items read "python3", each notifying separately — while a Program signed
# with a Developer ID is named after its bundle and grouped under the certificate's
# developer, and once that developer group has been notified, more items from it
# register silently. So the launcher (packaging/macos/lop-launcher/launcher.c) is
# signed in CI with the Radient Inc. organization identity and every plist names
# it: one "Radient Inc." notification per Mac, ever, and "Local Operator" rows.
#
# THE SHIM STAYS THE RESOLVER. The launcher only execs `/bin/sh <bin>/python3`
# with argv passed through, so generation resolution, the branded-image choice and
# prune survival all remain in `_DAEMON_SHIM`, unchanged and tested.
#
# FALLBACK IS THE OLD SHAPE, EXACTLY. pip/pipx/source installs and the pure wheel
# carry no launcher; a launcher that fails verification (ad-hoc, another team, the
# retired individual certificate, a tampered file) is never named either. In both
# cases `daemon_program()` answers the shim and every plist is what it was before.
# Linux (systemd units) has no BTM and always gets the shim. Windows would need an
# Authenticode-signed launcher .exe — deferred; nothing notifies there today.
# ---------------------------------------------------------------------------

#: The bundle's directory name, beside the shim in ``<stable>/bin``. The
#: ``.lopruntime`` extension keeps LaunchServices from registering it (see
#: ``procname.RUNTIME_BUNDLE_DIRNAME``); the display name BTM shows comes from the
#: bundle's own Info.plist.
LAUNCHER_BUNDLE_DIRNAME = "Local Operator.lopruntime"

#: The launcher's code identifier, pinned at signing (assemble_launcher_bundle.sh)
#: and verified here. A child of the desktop app's ``com.local-operator`` and never
#: that id itself, which the app owns.
LAUNCHER_BUNDLE_ID = "com.local-operator.launcher"

#: The executable inside the bundle — the path a plist's ``Program`` names.
LAUNCHER_EXECUTABLE = "Local Operator"

#: Plist EnvironmentVariables key that switches the launcher into "exec THIS
#: absolute path with my argv" mode. Used only by ``owned_process`` for episode
#: jobs, whose argv[0] is a specific venv interpreter the shim must not replace.
LAUNCHER_TARGET_ENV = "LOP_LAUNCHER_TARGET"

#: Where the macOS wheel carries the bundle, relative to ``site-packages``
#: (packaging/macos/make_macos_wheel.py ``LAUNCHER_DEST`` must agree).
LAUNCHER_PACKAGE_PATH = Path("local_operator") / "operator" / "macos" / LAUNCHER_BUNDLE_DIRNAME

#: ``(path, inode, size, mtime_ns) -> verdict``. ``codesign --verify`` costs tens of
#: milliseconds and an installer renders several plists per run; a file whose stat
#: is unchanged has the same signature.
_LAUNCHER_VERDICTS: dict[tuple[str, int, int, int], bool] = {}


def launcher_bundle_path() -> Path:
    """``<stable>/bin/Local Operator.lopruntime`` — where the launcher is planted."""
    return daemon_image_path().parent / LAUNCHER_BUNDLE_DIRNAME


def launcher_executable(bundle: Path) -> Path:
    return bundle / "Contents" / "MacOS" / LAUNCHER_EXECUTABLE


def _launcher_signature(bundle: Path) -> dict[str, str] | None:
    """The signature fields of ``bundle`` once it verifies strictly, else ``None``.

    ``codesign -d`` and ``--verify`` read the embedded signature only; neither
    touches a keychain, so this is safe in a status command or an isolated rig.
    """
    from local_operator import procname

    rc, _text = procname._codesign_output("--verify", "--strict", str(bundle))
    if rc != 0:
        return None
    return procname.code_identity(bundle)


def launcher_verified(bundle: Path) -> bool:
    """Is ``bundle`` OUR launcher, signed by the organization? Never raises.

    All three are required: the identifier (it is the launcher, not some other
    signed bundle dropped at this path), the team, and the exact Radient Inc. leaf
    (the team alone also matches the retired individual certificate).
    """
    from local_operator import procname

    if not _HOST_IS_MACOS:
        return False
    try:
        exe = launcher_executable(bundle)
        stat = exe.stat()
        if not os.access(exe, os.X_OK):
            return False
        key = (str(bundle), stat.st_ino, stat.st_size, stat.st_mtime_ns)
        cached = _LAUNCHER_VERDICTS.get(key)
        if cached is not None:
            return cached
        signature = _launcher_signature(bundle)
        verdict = bool(
            signature
            and signature.get("Identifier") == LAUNCHER_BUNDLE_ID
            and signature.get("TeamIdentifier") == procname.SIGNING_TEAM_ID
            and procname.signing_authority_allowed(signature.get("Authority"))
        )
        _LAUNCHER_VERDICTS[key] = verdict
        return verdict
    except OSError:
        return False


def daemon_program() -> Path | None:
    """The path a LaunchAgent's ``Program`` should name, or ``None``.

    The verified CI-signed launcher when one is planted, else the shim
    (:func:`daemon_image`) exactly as before — so ``None`` still means "no
    generation layout" and every caller's fallback is unchanged.
    """
    shim = daemon_image()
    if shim is None:
        return None
    return signed_launcher() or shim


def signed_launcher() -> Path | None:
    """The planted launcher's executable when it verifies, else ``None``.

    Independent of THIS process's install kind on purpose: ``owned_process`` runs
    from a developer venv (which :func:`daemon_image` rightly answers ``None``
    for) and uses the launcher only in its target mode, which execs the job's own
    interpreter and never the shim.
    """
    if not _HOST_IS_MACOS:
        return None
    bundle = launcher_bundle_path()
    return launcher_executable(bundle) if launcher_verified(bundle) else None


def _tree_digest(root: Path) -> str | None:
    """sha256 over ``root``'s relative paths, modes and bytes; ``None`` if unreadable."""
    try:
        digest = hashlib.sha256()
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(str(path.stat().st_mode & 0o777).encode())
            digest.update(path.read_bytes())
        return digest.hexdigest()
    except OSError:
        return None


def ensure_daemon_launcher(generation: Path | None = None) -> Path | None:
    """Plant the launcher from ``generation``'s wheel beside the shim; the bundle or ``None``.

    Copies only a source bundle that itself verifies (:func:`launcher_verified`),
    so an unsigned or wrongly signed build can never displace a good launcher.
    Replaces by staging + rename in the same directory, so launchd never execs a
    half-copied bundle; an unchanged tree is not rewritten (a new inode would only
    churn the verification cache). A wheel without the launcher leaves any planted
    one in place: it still just execs the shim, which belongs to no generation.
    Never raises — the shim is a working fallback.
    """
    try:
        if generation is not None:
            site = _site_packages(_generation_install_root(generation))
            if site is None:
                return None
            source = site / LAUNCHER_PACKAGE_PATH
        else:
            source = Path(__file__).resolve().parent.parent / LAUNCHER_PACKAGE_PATH
        dest = launcher_bundle_path()
        if not source.is_dir():
            return dest if launcher_verified(dest) else None
        if not launcher_verified(source):
            logger.warning(
                "the launcher bundle in %s does not carry the organization signature; "
                "LaunchAgents keep naming the shim",
                source,
            )
            return dest if launcher_verified(dest) else None
        wanted = _tree_digest(source)
        if dest.is_dir() and wanted is not None and _tree_digest(dest) == wanted:
            return dest
        staging = Path(tempfile.mkdtemp(dir=str(dest.parent), prefix=".launcher."))
        aside: Path | None = None
        try:
            staged = staging / LAUNCHER_BUNDLE_DIRNAME
            shutil.copytree(source, staged, symlinks=True)
            if dest.exists():
                aside = staging / "previous"
                os.rename(dest, aside)
            os.rename(staged, dest)
        except OSError:
            if aside is not None and not dest.exists():
                os.rename(aside, dest)
            raise
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        return dest if launcher_verified(dest) else None
    except OSError:
        logger.debug("launcher not planted", exc_info=True)
        return None


def _is_generation_install(root: Path | None = None) -> bool:
    """Is ``root`` (this process's own install by default) one of OUR generations?

    Asked of the path rather than of a marker file because the path is the
    claim: a generation lives under ``generations_dir()`` and nothing else does.
    """
    candidate = Path(process_install_root()) if root is None else root
    try:
        resolved = candidate.resolve()
        generations = generations_dir().resolve()
    except OSError:  # pragma: no cover — an unresolvable path is not a generation
        return False
    return generations in resolved.parents


def _local_bin_dir() -> Path:
    """``~/.local/bin``: where the stable launchers live."""
    return Path(_LOCAL_BIN).expanduser()


def _interpreter_dir() -> str:
    """``bin``, or ``Scripts`` on Windows: the venv directory scripts live in.

    Spelled once because two readers must agree about the path a launcher names:
    :func:`write_stable_launchers` writes it, and :func:`_pointer_consumers` looks
    for it. Two spellings would make the probe blind on one platform only, which is
    the failure mode nobody reproduces.
    """
    return "Scripts" if os.name == "nt" else "bin"


def generation_layout_supported() -> bool:
    """Can this platform host the generation layout at all?

    STATED ONCE, so the three entry points that have to agree cannot drift: the
    two builders (:func:`install_into_generation`, :func:`clone_into_generation`)
    and the dispatcher that chooses between them (:func:`perform_upgrade`).

    ``False`` off POSIX, and that is a property of the layout rather than a
    policy. Its whole mechanism is a SYMLINK CHAIN: ``current`` points at a
    generation, and each ``~/.local/bin/<entry>`` points THROUGH ``current`` so
    that a command on PATH resolves whichever build is current at exec. On
    Windows a symlink needs Developer Mode or ``SeCreateSymbolicLinkPrivilege``,
    so today:

      * ``flip_pointer`` raises ``[WinError 1314]`` AFTER a whole venv has been
        built — the expensive half of an upgrade, thrown away; and
      * the launchers cannot be made at all (uv also spells them ``<name>.exe``
        there, which ``_console_script_names`` does not). Those launchers are
        what makes ``lop`` on PATH follow the pointer, so the pointer would move
        while PATH kept running the PREVIOUS install — the split machine design
        review round 1 (D1) made the migration refuse and roll back rather than
        accept.

    A directory junction (unprivileged, and the reason this is not simply
    "Windows cannot link") would cover ``current`` alone. The launcher half is
    FILES, where a junction does not exist and a hard link or a copy would PIN
    one generation — deleting the property the layout exists for. So Windows
    keeps the in-place upgrade it has always had until a launcher that needs no
    symlink exists; see :func:`generation_layout_refusal`.
    """
    return os.name == "posix"


def generation_layout_refusal() -> str:
    """The refusal sentence for a machine the layout cannot be adopted on.

    Names the OS and the alternative, which is this repo's rule for a platform
    that genuinely cannot do the thing: a legible EARLY refusal, never a
    traceback and never a half-built layout.
    """
    where = PLATFORM_LABEL
    return (
        f"the generation layout needs POSIX symlinks, and this is {where}: `lop update` "
        "installs each build into its own generation, points `current` at it, and links "
        "~/.local/bin/<entry> through that pointer so that `lop` on PATH follows the "
        "current build. Off POSIX a symlink needs Developer Mode or elevation, and uv "
        "writes those entries as <entry>.exe besides, so the second half of the layout "
        "cannot be built and `lop` on PATH would keep running the previous install while "
        "`current` had already moved.\n"
        "Use `lop update` instead: it updates this machine in place."
    )


def _pointer_consumers() -> tuple[Path, ...]:
    """What currently resolves THROUGH ``current``: the PATH launchers and the shim.

    RESOLUTION, not authorship (QA round 2, Q-R2-3). ``write_stable_launchers``
    reports what it (re)wrote, and ``_atomic_symlink`` short-circuits only for a
    byte-identical link — so a launcher that names the pointer under another
    spelling (``/tmp`` against ``/private/tmp`` is the everyday one here), one
    written by an older build, or one in a different ``UV_TOOL_BIN_DIR`` is
    load-bearing without being in that list. The question the undo has to answer is
    "does anything resolve through this pointer", and the way to answer it is to
    look rather than to trust this run's return value.

    Both sides are resolved, so the comparison also holds for a DANGLING pointer:
    ``realpath`` substitutes a link's target text for the link, on the launcher and
    on the pointer's own ``bin`` alike, and the two still meet.

    The shim counts because a supervised unit names it and it resolves the pointer
    at exec: while it exists, the pointer is load-bearing for the daemon even with
    no launcher in sight.
    """
    found: list[Path] = []
    shim = daemon_image_path()
    try:
        if shim.exists():
            found.append(shim)
    except (OSError, RuntimeError):  # pragma: no cover — unreadable is not "absent"
        found.append(shim)
    pointer_bin = _real(pointer_path() / _interpreter_dir())
    try:
        entries = list(_local_bin_dir().iterdir())
    except OSError:
        return tuple(found)
    for entry in entries:
        try:
            if not is_link(entry):
                continue
            target = Path(os.readlink(entry))
        except OSError:  # pragma: no cover — vanished under us, nothing to blame it for
            continue
        if not target.is_absolute():
            target = entry.parent / target
        # THE DIRECTORY, not the resolved file: ``<gen>/bin/<name>`` is itself a link
        # into ``<gen>/tools/local-operator/bin/<name>`` (``_link_generation_bin``), so
        # resolving the whole path lands one level deeper and matches nothing. What the
        # launcher names is ``<stable>/current/bin``, and that is the directory to
        # resolve and compare.
        if _real(target.parent) == pointer_bin:
            found.append(entry)
    return tuple(found)


def _atomic_symlink(link: Path, target: Path) -> bool:
    """Point ``link`` at ``target`` with a rename, so no reader sees a gap."""
    try:
        link.parent.mkdir(parents=True, exist_ok=True)
        if is_link(link) and os.readlink(link) == str(target):
            return True
        atomic_symlink(link, target, marker="tmp")
        return True
    except OSError:
        logger.debug("could not point %s at %s", link, target, exc_info=True)
        return False


#: An absolute POSIX path inside a text file: a shebang target, or a
#: ``VIRTUAL_ENV=`` value. Deliberately not exhaustive — it exists to find the
#: paths uv writes into an installed tree, and anything it does not match is left
#: byte-identical.
_ABSOLUTE_PATH = re.compile(rb"(?<![A-Za-z0-9_.\-/])(/[^\s'\"\n]*)")


def _repoint_paths(data: bytes, source_root: Path, install_root: Path) -> bytes:
    """Rewrite every absolute path in ``data`` whose PREFIX is ``source_root``.

    THE HALF OF THE REBINDING THAT MAKES IT WORK ON A REAL MACHINE.
    ``str(source_root)`` is the spelling the caller has, and the caller derives it
    from ``sys.prefix`` — which CPython has already RESOLVED. The spelling in the
    file is the one ``uv`` was given when the tree was installed, and on any host
    where the install path has a symlinked component the two never match:

        file:   #!/tmp/…/legacy/tools/local-operator/bin/python     (uv's spelling)
        caller: /private/tmp/…/legacy/tools/local-operator          (sys.prefix)

    A string search for the caller's spelling therefore found nothing, nothing
    failed, and the migration reported success with a copy that still executed the
    legacy venv (design review round 1, D2 — reproduced with the design's own §8
    walkthrough shape under an isolated ``HOME``, which on macOS is usually under
    ``/tmp``). This compares the venv's IDENTITY instead, so every spelling of it
    is found.

    THE MATCH IS ON A PREFIX, RESOLVED ONE COMPONENT AT A TIME, and that detail is
    load-bearing rather than fussy: resolving the WHOLE token does not work for
    the shebang, because a venv's ``bin/python3`` is itself a symlink to the base
    interpreter, so the full path resolves straight OUT of the venv (measured: a
    shebang naming the legacy tree resolved to ``/usr/bin/python3`` and was left
    untouched by the first version of this). The longest prefix that resolves to
    the source root is what gets rewritten; the remainder of the path — ``/bin/
    python3`` — is preserved verbatim.
    """
    real_source = str(_real(source_root))
    out = bytearray()
    cursor = 0
    for match in _ABSOLUTE_PATH.finditer(data):
        token = match.group(1)
        try:
            spelled = token.decode("utf-8")
        except UnicodeDecodeError:  # pragma: no cover — not text we wrote
            continue
        parts = spelled.split("/")
        matched = 0
        for cut in range(2, len(parts) + 1):
            try:
                if os.path.realpath("/".join(parts[:cut])) == real_source:
                    matched = cut
            except (OSError, ValueError):  # pragma: no cover — a path the OS rejects
                break
        if not matched:
            continue
        prefix = "/".join(parts[:matched])
        out += data[cursor : match.start(1)]
        out += str(install_root).encode("utf-8") + spelled[len(prefix) :].encode("utf-8")
        cursor = match.end(1)
    if not cursor:
        return data
    out += data[cursor:]
    return bytes(out)


def _rebind_scripts(install_root: Path, source_root: Path) -> tuple[list[Path], list[Path]]:
    """Point a COPIED tree's own scripts at itself instead of at the original.

    THE MIGRATION'S ONE REWRITE, and without it the migration does not work at
    all. ``uv tool install`` writes every console script with an ABSOLUTE
    shebang naming the venv it was installed into, so a verbatim copy executes
    the tree it was copied from:

        #!/Users/…/.local/share/uv/tools/local-operator/bin/python3

    Measured on the reporting host (review round 1, R-1): the chain
    ``~/.local/bin/lop → current/bin/lop → <gen>/…/bin/lop`` ended at the LEGACY
    interpreter, so every process started from the stable launcher after ``lop
    install migrate`` still had ``sys.prefix`` = ``~/.local/share/uv/tools/
    local-operator`` — the tree the host rewrites in place, which is exactly the
    hazard this layout exists to remove.

    Rewrites every TEXT file under ``<install_root>/bin`` that names the source
    root: the shebang of each console script, and the ``VIRTUAL_ENV`` line in
    ``activate``/``activate.csh``/``activate.fish``, which is the same claim in
    another form. The search is on the VENV'S IDENTITY rather than on a
    spelling: every absolute path in the file is resolved and compared against
    the resolved source root, so a file written with the unresolved spelling is
    re-pointed too (see :func:`_repoint_paths` — a plain string search missed
    exactly that case, design review round 1, D2). Symlinks are skipped:
    ``bin/python3`` points at a base interpreter OUTSIDE the tree,
    which must not be touched. Anything with a NUL byte in its first block is
    skipped as binary.

    Written atomically with the mode preserved, because a half-rewritten script
    is a script ``lop`` cannot execute and the pointer is about to name this
    tree. Bytes, not text: nothing here decodes or re-encodes a file it does not
    change.

    RETURNS WHAT IT COULD NOT REWRITE rather than only logging it, because the
    caller's promise IS this rewrite: a migration that flipped the pointer with a
    console script still naming the legacy venv would print "copied … into …" and
    hand the operator the R-1 symptom (review round 2, R2-4). The one caller
    fails the migration on a non-empty second element.
    """
    bin_dir = install_root / ("Scripts" if os.name == "nt" else "bin")
    if not bin_dir.is_dir():
        return [], []
    replacements = [(str(source_root).encode(), str(install_root).encode())]
    rewritten: list[Path] = []
    failed: list[Path] = []
    for entry in sorted(bin_dir.iterdir()):
        if is_link(entry) or not entry.is_file():
            continue
        try:
            data = entry.read_bytes()
        except OSError:
            # A file this process cannot read is very likely one it cannot
            # rewrite either, so it is reported rather than skipped: the caller
            # decides what a partial migration means, and "silently unchanged" is
            # the one answer it must not get.
            failed.append(entry)
            continue
        if b"\x00" in data[:4096]:
            continue
        patched = data
        for old, new in replacements:
            patched = patched.replace(old, new)
        patched = _repoint_paths(patched, source_root, install_root)
        if patched == data:
            continue
        try:
            mode = entry.stat().st_mode
            atomic_write_bytes(entry, patched, mode=mode & 0o7777, marker="rebind")
        except OSError:
            # The temp goes with the failure (the writer removes it): ``bin/`` is
            # meant to be a closed set, and a ``.rebind-<token>`` left inside a
            # generation is litter in the one directory a future reader globs
            # (review round 2, R2-5).
            logger.warning("could not rebind %s to %s", entry, install_root, exc_info=True)
            failed.append(entry)
            continue
        rewritten.append(entry)
    return rewritten, failed


def _link_generation_bin(generation: Path) -> None:
    """Give a generation its own ``bin``, for a generation uv did not build.

    ``install_into_generation`` gets this for free: uv is aimed at
    ``<generation>/bin`` with ``UV_TOOL_BIN_DIR`` and writes the console-script
    shims there itself. :func:`clone_into_generation` runs no installer, so it
    has to lay the same shape down by hand — and it MUST, because that directory
    is what the stable launchers point through (``~/.local/bin/lop ->
    <stable>/current/bin/lop``): a generation without it leaves every launcher on
    the machine DANGLING, which is a worse state than not having migrated.

    Found by the live walkthrough, not by the unit tests: the migration's
    "copied" and "pointer" lines printed cleanly while ``~/.local/bin/lop``
    pointed at nothing.
    """
    install_root = _generation_install_root(generation)
    interpreter_dir = "Scripts" if os.name == "nt" else "bin"
    for name in _console_script_names(install_root) or (DISTRIBUTION_NAME, "lop"):
        script = install_root / interpreter_dir / name
        if script.exists():
            _atomic_symlink(generation / interpreter_dir / name, script)


@_install_mutation
def write_stable_launchers(generation: Path) -> tuple[list[Path], list[Path]]:
    """Make ``~/.local/bin`` name the pointer for every console script.

    ``~/.local/bin/lop -> <stable>/current/bin/lop``: one file per entry point,
    written once per install and never otherwise touched, resolving through
    ``current`` at exec so it needs no maintenance on a flip. The entry points
    are read out of the generation's own metadata rather than hardcoded here, so
    a new ``[project.scripts]`` line gets a stable launcher without a second
    list to keep in step.

    The launchers are written AFTER the flip, and that order is deliberate: the
    legacy ``~/.local/bin/lop`` (uv's own symlink into the old fixed tree) keeps
    working until the pointer is in place, so an interrupted install leaves the
    machine on the build it had rather than with a launcher pointing nowhere.

    A launcher is only written when the path it will name EXISTS. Pointing
    ``~/.local/bin/lop`` at a target that is not there would replace a working
    command with a broken one, and that is strictly worse than leaving the
    previous install's launcher in place — so the missing case is a warning and
    a skip, never a link.

    RETURNS ``(written, failed)``, and the failures are a RETURN VALUE rather than
    a debug note because the caller's message claims the machine adopted the
    layout: with ``~/.local/bin`` unwritable, the migration printed the whole
    success block and exited 0 while ``lop`` on PATH still resolved to the LEGACY
    tree and ``<stable>/bin/python3`` (planted a moment earlier) had the
    supervised units on the new one — a machine split between two layouts,
    reported as a clean adoption (design review round 1, D1).
    """
    install_root = _generation_install_root(generation)
    names = _console_script_names(install_root) or (DISTRIBUTION_NAME, "lop")
    interpreter_dir = _interpreter_dir()
    written: list[Path] = []
    failed: list[Path] = []
    for name in names:
        if not (install_root / interpreter_dir / name).exists():
            continue
        link = _local_bin_dir() / name
        if not (generation / interpreter_dir / name).exists():
            logger.warning(
                "generation %s has no %s/%s for %s; leaving that launcher alone",
                generation.name,
                interpreter_dir,
                name,
                link,
            )
            failed.append(link)
            continue
        if _atomic_symlink(link, pointer_path() / interpreter_dir / name):
            written.append(link)
        else:
            failed.append(link)
    return written, failed


def _console_script_names(install_root: Path) -> tuple[str, ...]:
    """Every console script this distribution declares, from its own metadata."""
    found = _distribution_at(install_root)
    if found is None:
        return ()
    try:
        return tuple(
            entry.name
            for entry in found.entry_points
            if entry.group == "console_scripts" and entry.name
        )
    except Exception:  # noqa: BLE001 — unreadable entry points fall back to the names
        logger.debug("entry points unreadable at %s", install_root, exc_info=True)
        return ()


def _run_installer_env(
    argv: list[str],
    env: dict[str, str],
    *,
    on_output: Callable[[str], None] | None = None,
) -> int:
    """Run one installer argv with ``env``, returning its exit status."""
    return install_transaction.run_installer(argv, env=env, on_output=on_output)


def _format_health_failure(report: Any) -> str:
    """Render concise diagnostic details from an ``InstallHealthReport``."""
    parts: list[str] = []
    dep_issues = tuple(getattr(report, "dependency_issues", ()) or ())
    if dep_issues:
        shown = "; ".join(dep_issues[:5])
        extra = f" (+{len(dep_issues) - 5} more)" if len(dep_issues) > 5 else ""
        parts.append(f"dependencies: {shown}{extra}")
    runtime_error = str(getattr(report, "runtime_error", "") or "").strip()
    if runtime_error:
        parts.append(runtime_error)
    if parts:
        return "; ".join(parts)
    summary_fn = getattr(report, "summary", None)
    return str(summary_fn()) if callable(summary_fn) else "install health check failed"


def _verify_candidate_runtime(generation: Path) -> None:
    """Verify a candidate generation's dependencies and runtime health before promotion.

    Executes inside the candidate venv's own interpreter (PEP 508 markers,
    ``local_operator`` import, and in-process ASGI ``GET /health``) so broken
    transitive resolutions such as ``opentelemetry-api 1.46.0`` + FastAPI are
    blocked before ``current`` ever moves.
    """
    from local_operator import install_health

    report = install_health.verify_install_root(_generation_install_root(generation))
    if report.ok:
        return
    details = _format_health_failure(report)
    raise UpdateError(
        f"candidate runtime verification failed ({details}); "
        "nothing was promoted — run `lop install repair` or `lop install rollback`"
    )


def _verify_in_place_install(root: Path) -> Any:
    """Verify an in-place install root after mutation; isolated for tests."""
    from local_operator import install_health

    return install_health.verify_install_root(root)


def _reset_candidate_install_tree(generation: Path) -> None:
    """Wipe a candidate's built venv and shims while keeping attempt & wheel intact."""
    _remove_tree(generation / "tools")
    _remove_tree(generation / _interpreter_dir())


def _generation_uv_argv(
    *,
    source: str | Path | None,
    version: str,
    artifact: Path | None,
    rescue: bool = False,
) -> list[str]:
    """Assemble the uv tool install argv for a generation attempt."""
    if rescue:
        argv, _ = rescue_installer_invocation(
            InstallKind.UV_TOOL,
            version=version if source is None and artifact is None else "",
        )
    else:
        argv = installer_argv(
            InstallKind.UV_TOOL,
            version=version if source is None else "",
        )
    if artifact is not None:
        return [*argv[:-1], "--from", str(artifact), DISTRIBUTION_NAME]
    if source is not None:
        return [*argv[:-1], "--from", str(source), argv[-1]]
    return argv


def _installer_failure_detail(code: int, output: str) -> str:
    """Format an installer exit failure with any captured dependency diagnostic."""
    from local_operator import install_health

    lines = [line.strip() for line in output.splitlines() if line.strip()]
    tail = " | ".join(lines[-3:])[:300] if lines else ""
    dep_tag = (
        " (dependency conflict)" if install_health.looks_like_dependency_failure(output) else ""
    )
    base = f"installer exited {code}{dep_tag}"
    if tail:
        base = f"{base}: {tail}"
    return f"{base}; run `lop install repair` or `lop install rollback`"


def install_into_generation(
    source: str | Path | None = None,
    *,
    runner: Callable[[list[str], dict[str, str]], int] | None = None,
    version: str = "",
    commit: str = "",
    ref: str = "",
    origin: str = PYPI_SOURCE_TOKEN,
    note: str = "",
    target_mode: Literal["latest", "exact", "source"] = "exact",
    team_signing_prompt: bool = False,
    fresh: bool = False,
    publication: PublicationEvidence | None = None,
) -> Path:
    """Install ONE build into its own generation and point ``current`` at it.

    ``source`` is what uv installs: ``None`` for ``local-operator`` from PyPI
    (the ``lop update`` path), or a directory holding this project's source
    (``lop update --from-snapshot``; the host script that pre-builds the mobile
    web bundle passes its prepared directory here).

    ``runner`` is the test seam — it receives ``(argv, env)`` because the
    environment IS the mechanism under test: ``UV_TOOL_DIR``/``UV_TOOL_BIN_DIR``
    are what keep the installer away from every other tree, so a seam that could
    only see the argv would not be watching the thing that matters.

    ORDER, and every step is load-bearing:

    1. reserve ``generations/<id>`` exclusively; uv installs into it. Nothing
       references a generation until the flip, so a tree being built is
       invisible to every reader — and reserving it with ``os.mkdir`` is what
       keeps a second install from aimng uv at the same path;
    2. when a ``version`` was announced, verify the tree's OWN dist-info agrees
       with it. The version is a claim until the tree agrees: on 2026-09-26 the
       fresh PyPI check said 0.63.3 while uv installed 0.63.2 from its cached
       index, and the run flipped ``current`` onto the wrong tree (see the
       guard's comment below);
    3. write ``.lop-source`` into the new tree, so the marker is in place BEFORE
       the generation becomes visible to any reader (and so "no marker" means
       "still installing" for :func:`prune_generations`); ``note`` rides into
       that marker as its trailing annotation — the ``--from-snapshot``
       fallback rationale, see :func:`write_source_marker`;
    4. flip ``current``;
    5. write the stable launchers and the daemon shim.

    A failure at step 1, 2 or 3 removes the tree and raises: nothing observable
    has changed — the marker and the pointer never moved — and the caller
    reports what stopped it (the installer's own error, or the version
    refusal). Step 5 is best-effort by design: the build is already current at
    that point, and a machine whose sandbox denies a write must not be told the
    upgrade failed. PRUNING IS THE CALLER'S, not this function's: it is a
    deletion, so a caller that wants one asks for it explicitly where it can
    report what went. The update tails ask for one AFTER this returns, through
    :func:`reclaim_after_promotion` — the same guarded :func:`prune_generations`
    ``lop install prune`` runs, on by default since 2026-11-16 (``update.auto_prune``,
    ``update.keep_generations``); see that function for why the freeze ended.

    NO STAGING RENAME, deliberately. Building in ``<id>.partial`` and renaming
    it into place looks tidier and is WRONG here: uv bakes the installation path
    into the console-script shims it writes under ``UV_TOOL_BIN_DIR``, so every
    one of them would name the renamed-away directory and dangle. Reserved-and-
    built-in-place keeps uv's own artefacts pointing at paths that survive.
    """
    # BEFORE the gate: a refusal here is an ENVIRONMENT fact, and the caller's
    # step must not still name whatever it was doing (``download``, on the
    # snapshot path).
    _reach("environment")
    if not generation_layout_supported():
        # REFUSED BEFORE the reservation, the installer and the flip: the reason
        # this gate exists is that the same refusal discovered later costs a
        # whole built venv, and leaves nothing behind to show for it.
        raise LayoutRefusal(generation_layout_refusal())
    token = commit[:12] or version or "pypi"
    mode = "source" if source is not None else target_mode
    # The publication gate is its own stage, marked by the caller as well as by
    # the helper: the boundary belongs to the pipeline, so a failure raised BY
    # the gate (or by anything that replaces it) is still reported as publish.
    _reach("publish")
    if (
        publication is not None
        and mode != "source"
        and publication.target == version
        and publication.mode == mode
        and time.monotonic() < publication.fresh_until
        and _valid_publication_evidence(publication)
    ):
        built: PublicationEvidence | None = publication
    else:
        built = _fresh_publication(version, mode)
    if not fresh:
        reused = _reuse_exact_current(built)
        if reused is not None:
            return reused
    # Everything from here to the installer's exit is preparation: reserve the
    # tree, persist the recovery operation, assemble the argv. A failure here
    # is an environment failure, not a failed install — nothing ran yet.
    _reach("environment")
    generation, nonce, baseline = _register_candidate(
        token, version, mode, commit or (str(source) if source is not None else "")
    )
    # The public immutable primitive is shared by default CLI, snapshot, mesh
    # and the verified controller. Tie recovery to THIS candidate, not a latest
    # timestamp that could belong to a concurrent newer operation.
    try:
        operation = install_transaction.start_operation(
            stable_root(),
            baseline=baseline,
            target=version,
            route=mode,
        )
        operation.advance("preparing", candidate=str(generation))
        install_transaction.link_operation(operation, generation)
    except install_transaction.InstallTransactionError as exc:
        _discard_candidate(generation, nonce)
        raise UpdateError(f"could not persist update recovery: {exc}") from exc
    artifact: Path | None = None
    env = _generation_env(generation)
    # When ``fresh=True`` (e.g. ``lop install repair``), go straight to the
    # no-cache full-refresh flags; otherwise try the standard cached invocation
    # first and allow ONE bounded rescue retry on exit failure or failed
    # runtime/dependency verification.
    attempt_modes = (True,) if fresh else (False, True)
    code = 0
    last_output = ""
    try:
        if built is not None:
            artifact = _download_candidate_artifact(generation, built)
        _reach("install")
        for idx, is_rescue in enumerate(attempt_modes):
            if idx > 0:
                _reset_candidate_install_tree(generation)
                logger.warning(
                    "candidate install attempt %d failed; retrying once with "
                    "--reinstall --refresh --no-cache",
                    idx,
                )
            attempt_argv = _generation_uv_argv(
                source=source,
                version=version,
                artifact=artifact,
                rescue=is_rescue,
            )
            captured_chunks: list[str] = []
            if runner is not None:
                code = runner(attempt_argv, env)
            else:
                code = _run_installer_env(attempt_argv, env, on_output=captured_chunks.append)
            last_output = "".join(captured_chunks)
            if code != 0:
                # Preserve visibility of captured installer diagnostics on failure
                # instead of silently discarding them behind the bounded summary.
                if last_output.strip():
                    print(
                        last_output,
                        file=sys.stderr,
                        end="" if last_output.endswith("\n") else "\n",
                    )
                if idx + 1 < len(attempt_modes):
                    continue
                raise UpdateError(_installer_failure_detail(code, last_output))
            if version:
                found = _distribution_at(_generation_install_root(generation))
                found_version = (
                    found.version if found is not None else "no local-operator distribution"
                )
                if found_version != version:
                    if idx + 1 < len(attempt_modes):
                        continue
                    raise UpdateError(
                        f"refusing to make it current: the built tree carries "
                        f"{found_version}, not the {version} this update resolved — "
                        "nothing was made current"
                    )
            try:
                _verify_candidate_runtime(generation)
            except UpdateError:
                if idx + 1 < len(attempt_modes):
                    continue
                raise
            break
    except OSError as exc:
        # A missing ``uv``, an unwritable generations dir: the caller gets one
        # refusal sentence, not a traceback out of a spawn it did not make.
        operation.advance("failed", failure=type(exc).__name__)
        _discard_candidate(generation, nonce)
        raise UpdateError(f"could not run uv: {exc}") from exc
    except BaseException as exc:
        operation.advance("failed", failure=type(exc).__name__)
        _discard_candidate(generation, nonce)
        raise
    operation.advance("prepared", candidate=str(generation))
    _reach("promote")
    try:
        with _promotion_transaction(generation, version, mode, built):
            try:
                if code != 0:
                    raise UpdateError(f"installer exited {code}")
                if version:
                    # THE TREE MUST AGREE WITH THE ANNOUNCED VERSION BEFORE ANYTHING CAN
                    # SEE IT (2026-09-26). The version the caller resolved (a fresh
                    # PyPI check, or a snapshot's pyproject) and the version the
                    # installer actually put in the tree are two independent reads, and
                    # uv's side can answer from cached index metadata: measured that
                    # day, the check fetched 0.63.3 2.5 minutes after publication while
                    # ``uv tool install`` resolved 0.63.2, and the run ended exit 0
                    # with ``current`` on a 0.63.2 tree whose marker claimed a 0.63.3
                    # build. The dist-info is the one place the two claims meet, so a
                    # tree that disagrees is refused HERE — before the marker and the
                    # flip — and the handler below removes it.
                    found = _distribution_at(_generation_install_root(generation))
                    found_version = (
                        found.version if found is not None else "no local-operator distribution"
                    )
                    if found_version != version:
                        # This raise lands in the failure handler below, which removes
                        # the tree: the marker is never written and the flip never
                        # happens, so nothing was made current and ``current`` still
                        # names the previous build.
                        raise UpdateError(
                            f"refusing to make it current: the built tree carries "
                            f"{found_version}, not the {version} this update resolved — "
                            "nothing was made current"
                        )
                _check_promotion(generation, nonce, baseline, version, mode, note)
                write_source_marker(
                    _generation_install_root(generation),
                    version=version,
                    commit=commit,
                    ref=ref,
                    origin=origin,
                    note=note,
                )
                # EXPOSURE BEGINS AT THE SWAP, NOT BEFORE IT (manager decision, this
                # commit). ``preserve_publication`` starts the retention boundary, and
                # the boundary is real only once a runtime can observe B — which is the
                # instant ``flip_pointer`` RETURNS. Marking before the call over-retained
                # a candidate a failed flip never exposed: the base contract (and its
                # test) is that a flip that raises before the swap discards its own tree
                # and leaves the previous generation alone. ``flip_pointer``'s atomic
                # ``os.rename`` either swapped the pointer or raised before it did (its
                # post-rename staged-unlink errors are swallowed), so a successful return
                # IS the proof. A failure AFTER this point retains for the independent
                # reason ``_discard_candidate`` checks first: the pointer now names B.
                _publish_team_runtime(generation, allow_prompt=team_signing_prompt)
                try:
                    flip_pointer(generation)
                except OSError as exc:
                    raise UpdateError(
                        f"could not point current at {generation.name}: {exc}"
                    ) from exc
                install_transaction.preserve_publication(generation, nonce)
            except BaseException as exc:
                # A pointer operation could expose B before a later refusal or
                # rollback. Only the owned discard guard may reclaim a candidate
                # that never reached publication; unknown/exposed roots stay.
                _discard_prepared_candidate(operation, generation, nonce, exc)
                raise
            operation.advance("promoted", current=str(generation))
            install_transaction.finish_attempt(generation, nonce)
            _written, not_written = write_stable_launchers(generation)
            if not_written:
                # A WARNING here, not a refusal: this machine's ``~/.local/bin/lop`` already
                # points THROUGH ``current`` (an earlier install wrote it), so it feeds off
                # the new generation the moment the flip lands and the install is complete
                # either way. The MIGRATION is the path where a missing launcher leaves the
                # machine split, and that one refuses and rolls back.
                logger.warning(
                    "could not write %s; that launcher still names the previous layout",
                    ", ".join(str(path) for path in not_written),
                )
            # ``generation`` explicitly, for the same reason the migration passes it: the
            # process running this may be a LEGACY uv-tool install (``lop update`` from a
            # tree that predates the layout), so the this-process gate is False on the
            # very run that creates the layout (review round 1, R-2).
            ensure_daemon_image(generation)
            return generation
    except BaseException as exc:
        # Covers failures BEFORE the inner block too (key-agent carry-over or
        # _promotion_transaction's signed-candidate / secure-enclave refusal).
        _discard_prepared_candidate(operation, generation, nonce, exc)
        raise


def clone_into_generation(
    source: str | Path | None = None,
) -> Path:
    """Clone an INSTALLED tree into a generation and point ``current`` at it.

    THE MIGRATION, and it is non-destructive on purpose: the legacy fixed tree is
    copied, never moved or deleted, so a machine that has just adopted the
    layout still has the install it was running on and can fall back to it by
    hand. ``source`` defaults to ``sys.prefix`` — the tree the running ``lop``
    imports from, which for a pre-layout machine IS the fixed tree.

    A real copy rather than hardlinks (the tempting cheap shape): a hardlinked
    generation shares inodes with a tree that ``uv tool install --force`` is
    about to rewrite, and this layout's entire promise is that a generation's
    bytes are written once. 136 MB and ~4.8k files is the honest price of that
    promise, paid once per machine.

    ``.lop-source`` rides along inside the copied venv, so the generation is
    stamped with the build it really is — including the ``commit ref`` form that
    makes two same-version builds distinguishable. A source tree that carries no
    marker gets one here, because every other reader treats an unmarked
    generation as an install still in flight (``prune_generations``) and a
    generation we just adopted is finished by definition.
    """
    if not generation_layout_supported():
        # Same gate as the other builder, and it has to be here too: the
        # migration copies a tree and flips the pointer, so a platform that
        # cannot link would build a 136 MB copy and then fail on the pointer.
        raise LayoutRefusal(generation_layout_refusal())
    origin = Path(source) if source is not None else Path(sys.prefix)
    if not origin.is_dir():
        raise UpdateError(f"nothing to clone: {origin} is not a directory")
    token = f"migrate-{source_ref(origin)[:12] or 'legacy'}"
    generation, nonce, baseline = _register_candidate(
        token, generation_version_from_root(origin), "source", str(origin.resolve())
    )
    try:
        try:
            shutil.copytree(origin, _generation_install_root(generation), symlinks=True)
        except (OSError, shutil.Error) as exc:
            _remove_tree(generation)
            raise UpdateError(f"could not copy {origin} into {generation.name}: {exc}") from exc
        install_root = _generation_install_root(generation)
        if not (install_root / ".lop-source").is_file():
            found = _distribution_at(install_root)
            write_source_marker(
                install_root,
                version=found.version if found is not None else "",
                origin=SNAPSHOT_SOURCE_TOKEN,
            )
        # The copied scripts still name the tree this was copied FROM (see
        # ``_rebind_scripts``), so they are re-pointed at the copy before anything
        # executes them — and before the pointer flip below, which is what makes
        # ``~/.local/bin/lop`` mean the generation afterwards.
        #
        # A PARTIAL REWRITE FAILS THE MIGRATION. This is a one-time step whose entire
        # promise is that the copy runs from the copy, so flipping the pointer with a
        # console script still naming the legacy venv would print success and hand
        # the operator exactly the symptom R-1 exists to remove (review round 2,
        # R2-4). Nothing has been flipped or linked yet, so the copy is removed and
        # the machine is left as it was.
        _rewritten, unrepointed = _rebind_scripts(install_root, origin)
        if unrepointed:
            _remove_tree(generation)
            raise UpdateError(
                "could not re-point "
                + ", ".join(sorted(path.name for path in unrepointed))
                + f" in {install_root}; the migration was abandoned before the pointer moved, "
                "so this machine is unchanged"
            )
        # No installer ran, so this tree has no ``bin`` of its own: lay one down
        # before anything points through it (see ``_link_generation_bin``).
        _link_generation_bin(generation)
        with install_transaction.transaction(stable_root(), operation="adopt migration"):
            shim_was_absent = not daemon_image_path().exists()
            # Captured BEFORE the flip, because after it the pointer names our generation
            # whether or not this run created it (review round 6, R6-1).
            _check_promotion(
                generation,
                nonce,
                baseline,
                generation_version(generation),
                "source",
                DOWNGRADE_NOTE,
            )
            previous = current_generation()
            _publish_team_runtime(generation)
            flip_pointer(generation)
            _written, not_written = write_stable_launchers(generation)
            if not_written:
                # THE MIGRATION REFUSES AND ROLLS BACK, because a migration that cannot
                # write ``~/.local/bin/lop`` has adopted nothing: `lop` on PATH still runs
                # the legacy tree while the shim planted a moment later would have the
                # supervised units on the new layout. Half a layout is harder to reason
                # about than none (design review round 1, D1).
                #
                # The undo is told nothing about what this run wrote: what it needs to know is
                # what RESOLVES through the pointer, and it asks the filesystem for that (see
                # ``_pointer_consumers`` — review round 2, Q-R2-3).
                undone = _undo_migration(generation, remove_shim=shim_was_absent, previous=previous)
                raise UpdateError(
                    "could not write "
                    + ", ".join(str(path) for path in not_written)
                    + "\n`lop` on your PATH would still run the old install, so the migration was "
                    "rolled back: "
                    + ", ".join(undone.parts)
                    + (", so this machine is as it was." if undone.complete else ".")
                )
            # ``generation`` explicitly: this process is the LEGACY tree, so the
            # this-process gate in :func:`ensure_daemon_image` cannot see the layout
            # that now exists.
            install_transaction.finish_attempt(generation, nonce)
            ensure_daemon_image(generation)
            return generation
    except BaseException:
        _discard_candidate(generation, nonce)
        raise


@_install_mutation
def _sweep_staging_links(moment: float) -> list[Path]:
    """Remove ``current.tmp-*`` leaves an interrupted flip left in the stable root.

    ``flip_pointer``'s writer unlinks its own staging name on failure, which covers
    every failure INSIDE that call but not a ``kill -9`` between ``os.symlink``
    and ``os.rename``. Nothing else reclaims one: ``prune_generations`` walks
    ``generations/``, and the stable root is the one directory whose contents are
    meant to be a closed set (``current``, ``bin/``, ``generations/``), so a
    stray link there is permanent litter that also happens to look like a
    pointer (review round 1, R-6).

    Aged by :data:`_PARTIAL_TTL_S`, the same "young means in flight" rule the
    generation sweep uses: a concurrent ``flip_pointer`` that is between its
    symlink and its rename must not have its staging name deleted underneath it.
    """
    root = stable_root()
    if not root.is_dir():
        return []
    swept: list[Path] = []
    for entry in sorted(root.glob(f"{pointer_path().name}.tmp-*")):
        try:
            # ``lstat``: the entry is a SYMLINK, and ``stat`` would follow it to
            # the generation and report that tree's (fresh) mtime — so every
            # staging link would look in-flight and none would ever be swept.
            if moment - entry.lstat().st_mtime < _PARTIAL_TTL_S:
                continue
            entry.unlink()
        except OSError:  # pragma: no cover — vanished or unreadable: nothing to do
            continue
        logger.info("removed an interrupted flip's staging link: %s", entry)
        swept.append(entry)
    return swept


@dataclass(frozen=True)
class ReferencedTrees:
    """The install roots records name, and whether that answer is COMPLETE.

    ``complete`` is ``False`` when a namespace held an entry this build could not
    read at all — a torn record, a payload that is JSON but not a record of that
    kind, or a run directory that could not be listed. The absence of a tree from
    ``roots`` then proves NOTHING about it, which is why
    :func:`prune_generations` keeps every candidate rather than delete one an
    unreadable record might name: an unparseable record means KEEP the tree it
    might name, because the other direction deletes the tree a live runtime may be
    running from.

    IT ANSWERS AS A SEQUENCE OF ROOTS — iteration, ``len``, ``in`` — so every caller
    that only wants the trees to READ is unchanged by the second fact
    (``install_status``'s "held by a live session", the tests that ask whether a
    generation is named): only a caller that is about to DELETE has to answer for
    it.

    ``gaps`` IS THE SAME FACT IN WORDS, one clause per namespace that could not be
    read whole, because the reason is not always corruption and the plan has to be
    able to say which it is (review round 3, MINOR 3; see
    :func:`prune_notice_lines`).
    """

    roots: tuple[Path, ...] = ()
    complete: bool = True
    #: WHY it is incomplete, one clause per namespace, in the words the notice line
    #: reads (review round 3, MINOR 3 and NIT 2). ``complete`` False with ``gaps``
    #: empty is only possible from a caller that constructs this itself; the readers
    #: always name a reason.
    gaps: tuple[str, ...] = ()

    def __iter__(self) -> Iterator[Path]:
        return iter(self.roots)

    def __len__(self) -> int:
        return len(self.roots)

    def __contains__(self, item: object) -> bool:
        return item in self.roots


#: Why a prune keeps a candidate when the record read could not be completed.
#:
#: Spelled once: the prune's own report and the tests that read a decision's text
#: must not be free to disagree about what the safe direction was called.
_UNREADABLE_RECORD_REASON = "a record could not be read, so it may name this tree"

#: Why a prune keeps a candidate a session record names. Spelled once so the
#: snapshot keep and the per-candidate fresh-census veto cannot drift apart.
_RECORD_NAMES_REASON = "a live or saved session record names it"


def referenced_install_roots() -> ReferencedTrees:
    """The install roots named by live and persisted records, and whether all of them were read.

    FOUR NAMESPACES, because four kinds of record can name a tree a runtime is
    importing from, and a prune that reads only some of them deletes the tree
    under the runtimes only the others describe:

    * a session runtime (``run/mobile``), and
    * the ``lop serve`` daemon (``run/serve``, whose record has carried a
      ``prefix`` field all along for the update path) — the two the readers and
      the processes that publish them have to agree on, each read through its own
      registry so they cannot drift apart; and
    * the ``run/mobile/reaped`` SIDECAR — a record ``registry.scan`` has proven
      dead and MOVED there rather than deleted, because it is the evidence a
      death is classified from. It still describes a runtime that may exist: the
      scan proves the pid it names is gone, and a prune runs beside a fleet in
      which the same session may already have been re-engaged under a new pid
      from the SAME tree. Reading only the live directory made this the one
      namespace where a record could vouch for nothing.
    * the ``run/host`` BOOT records — a record published about 1.2 s before the
      first heartbeat, which is exactly the window this left unprotected (see
      ``journal.write_boot_record``): a runtime that has just started has a boot
      record and no heartbeat yet, so between those two moments the tree it is
      importing from was named by nothing here at all. That window is where a
      prune is most likely to find a "superseded, unreferenced" tree whose owner
      is in fact mid-start.

    THE TURN JOURNAL IS NOT ONE OF THE FOUR, and that is a decision rather than
    an oversight (review round 1, MINOR 1). A ``TurnJournalRow`` carries an
    ``install_root`` too, but it lives in the CONVERSATION directory rather than in
    a run namespace, and a live runtime that owns one is named by its live record
    and by its boot record as well — two independent reads would have to fail
    before the row were the only holder, and ``journal.prune_boot_records`` never
    touches a live pid's row. Reading it would mean walking every conversation under
    every config root on every prune, which is a second traversal whose own failure
    mode would then have to be answered for; the four above are the namespaces whose
    WRITERS publish a tree before anything else can name it.

    Every one of those imports is FUNCTION-LOCAL because they reach the session and
    server layers: this module is on ``lop --version``'s path and must not drag
    either in.

    AND TWO CONFIG ROOTS. ``registry.scan()`` reads ``config_dir()``, which is the
    AMBIENT one — an isolated run, a second profile, a QA pass each have their
    own — so a prune invoked under a different root could not see sessions
    published under the default one, and their generations fell back to the
    ``keep`` margin alone (review round 1, R-7). Both roots are read, deduped;
    the default (``~/.local-operator``) is the one every ordinary session on the
    machine publishes under, and reading it is what makes rule 2 mean what its
    docstring says.

    THE FAILURE DIRECTION IS THE ONE READ THIS GETS TO CHOOSE, AND IT IS NOT
    "MORE TREES" BY ACCIDENT (review round 1, MINOR 4; measured as QA round 1,
    Q2). Fewer records means FEWER protected trees and therefore MORE deletion —
    the direction that ends a running session — so a namespace that cannot be read,
    or an entry that cannot be parsed, makes this answer INCOMPLETE rather than
    empty, and an incomplete answer keeps EVERY candidate
    (``ReferencedTrees.complete``; :func:`prune_generations`). What the per-entry
    rescue in :func:`_entries_in_directory` bounds is the cost to the OTHER
    records: a torn sidecar must not be why the twenty-nine good ones beside it
    stop protecting their trees.
    """
    roots: list[Path] = []
    seen: set[str] = set()
    reasons: list[str] = []
    for config_root in _config_roots():
        records, gaps = _records_under(config_root)
        reasons.extend(gaps)
        for _record, value in records:
            key = str(value)
            if key and key not in seen:
                seen.add(key)
                roots.append(Path(key))
    return ReferencedTrees(tuple(roots), not reasons, tuple(reasons))


def _records_under(config_root: Path) -> tuple[list[tuple[Any, str]], tuple[str, ...]]:
    """``(record, install_root)`` for every record published under one config root, and
    the reasons that read is INCOMPLETE (empty when it is whole).

    ONE GATHERING, because two readers need the same four namespaces and each
    wants a different part of the answer: ``referenced_install_roots`` wants the
    roots (what a prune must keep), and ``note_doomed_runtimes`` wants the records
    together with their config root (where a marker must land, and whose run key it
    must carry). A second traversal per reader would be free to disagree with this
    one about which namespaces count, and the disagreement would show up as a
    deleted tree rather than as a failing test.

    THE SECOND VALUE IS THE SAFE DIRECTION, and it is a fact rather than a
    decoration. Each of the four readers can come back with FEWER records than its
    namespace holds — an entry that will not parse, a payload that is JSON but not
    a record of that kind, a run directory that cannot be listed, a namespace path
    that is not a directory at all, an exception in the reader itself — and fewer
    records means FEWER protected trees, which is the direction that deletes the
    tree a live runtime may be running from. NO REASONS means every record that
    exists in those namespaces was READ, so a tree absent from the first value is
    PROVEN unnamed; any reason at all means it might be named by something this
    read could not see, so :func:`prune_generations` keeps every candidate instead
    of deleting one of them. The reasons ride along because a prune that keeps
    everything has to be able to say WHY without claiming more than it knows
    (review round 3, MINOR 3).
    """
    found: list[tuple[Any, str]] = []
    reasons: list[str] = []
    for read in (
        _session_records_under(config_root),
        _serve_records_under(config_root),
        _reaped_records_under(config_root),
        _boot_records_under(config_root),
    ):
        found.extend(read.entries)
        if read.unreadable:
            reasons.append(read.note or f"{config_root} holds records this build could not read")
    return found, tuple(reasons)


def _roots_from(records: Iterable[Any], field: str) -> list[tuple[Any, str]]:
    """``(record, value)`` for every record whose root field is set.

    A record with no root field says nothing about a tree — it is dropped rather
    than coerced to a bare ``""``, which ``Path("")`` would silently read as the
    current directory and so protect or doom an unrelated tree.
    """
    found: list[tuple[Any, str]] = []
    for record in records:
        value = str(getattr(record, field, "") or "")
        if value:
            found.append((record, value))
    return found


def _config_roots() -> tuple[Path, ...]:
    """The ambient config root and the home default, deduped, when both exist."""
    from local_operator.paths import DEFAULT_CONFIG_DIRNAME, config_dir

    ambient = config_dir()
    default = Path.home() / DEFAULT_CONFIG_DIRNAME
    if _real(ambient) == _real(default):
        return (ambient,)
    return (ambient, default)


def live_records_by_root() -> dict[Path, list[tuple[Any, Path]]]:
    """Per install root, the live records that name it, with their config root.

    THE READER THE CAPACITY CONTROLLER'S COHORTS NEED, factored beside
    :func:`referenced_install_roots` rather than reimplemented so the two cannot
    disagree about which namespaces count. ``prune_generations`` wants the FLAT SET
    of named roots; the controller wants them GROUPED, because it asks ONE cohort
    — the sessions on ONE root — to checkpoint, and never the whole fleet. Keys are
    resolved roots (``_real``) so they compare equal to a listed generation name.
    """
    grouped: dict[Path, list[tuple[Any, Path]]] = {}
    for config_root in _config_roots():
        records, _gaps = _records_under(config_root)
        for record, value in records:
            # THE SAME NORMALISATION THE PRUNE MAKES (``prune_generations`` does
            # ``Path(root).parent.parent``): a record names the VENV
            # (``<gen>/tools/local-operator``) and the generation is two levels up,
            # so the two readers must agree about which generation a record names or
            # the controller would ask the wrong cohort to move.
            try:
                generation = _real(Path(value).parent.parent)
            except OSError:  # pragma: no cover — an unresolvable reference names nothing
                continue
            grouped.setdefault(generation, []).append((record, config_root))
    return grouped


@dataclass(frozen=True)
class _NamespaceRead:
    """One namespace's answer: what it named, and whether it could be READ AT ALL.

    TWO FACTS RATHER THAN ONE LIST, because "this namespace names nothing" and
    "this namespace could not be read" protect different numbers of trees and only
    one of them is evidence. A reader that returns ``[]`` for both is the bug QA
    round 1 measured: the prune then deleted the tree the unreadable record might
    have named, and — because the same traversal feeds ``note_doomed_runtimes`` —
    removed it with no attestation either.

    ``note`` IS WHY IT IS UNREADABLE, and it exists because the reasons must be able
    to differ (review round 3, MINOR 3 and NIT 2). The registry-backed readers key on
    a COUNT mismatch, which ordinary churn also produces — a session starting or
    exiting between the two listings — so the only sentence a plan could otherwise
    print for both is "a record could not be read", which is false on a healthy
    machine. The clause carries the namespace and the reason, so the line says what
    this read actually knows rather than the worst thing it could have been.
    """

    entries: tuple[tuple[Any, str], ...] = ()
    unreadable: bool = False
    #: WHY it is unreadable, as one clause the upgrade path can print; ``""`` when
    #: the read was whole (see the class docstring and :func:`prune_notice_lines`).
    note: str = ""


def _entries_in_directory(directory: Path, parse: Any, field: str) -> _NamespaceRead:
    """``(record, value)`` for every record file in one directory, one bad entry at a time.

    THE PER-ENTRY RESCUE IS THE WHOLE REASON THIS FUNCTION EXISTS rather than four
    inline loops. A rescue around the LOOP — the shape this replaced — made one
    wrong payload cost every good record beside it: ``BootRecord.from_json``,
    ``SessionRecord.from_json`` and ``ServeRecord.from_json`` all raise
    ``TypeError`` for a wrong-typed field and for a payload missing a required key,
    which is the shape each of their own docstrings calls "a torn file", and that
    ``TypeError`` escaped the ``(OSError, ValueError)`` the loop expected, reached
    the caller's outer handler, and left the WHOLE namespace reading as empty.
    Measured (review round 1 BLOCKER; QA round 1, Q1): with one malformed record
    beside a good one, in EITHER order, ``referenced roots read: 0`` and the good
    record's tree was REMOVED — unattested, because the same traversal feeds
    ``note_doomed_runtimes``.

    ``except Exception`` rather than an exception list: what a parser raises for a
    payload it cannot use is not this reader's contract to enumerate, and a list is
    one shape away from the same bug (the next ``from_json`` raising ``KeyError``,
    or ``AttributeError`` for a non-object, would walk straight out again).

    ``None`` FROM A PARSER IS AN UNREADABLE ENTRY TOO, not a harmless one. The
    parsers return ``None`` for JSON that is not an object, and this reader does not
    get to decide that a payload it cannot read NAMED NO TREE — the whole point of
    the flag is that "says nothing" and "says something I could not read" must not
    be the same answer to a caller about to delete a tree.

    AND THE ENTRY IS NAMED IN THE LOG, at ``warning`` rather than ``debug``: an
    unreadable entry keeps EVERY generation until it is dealt with (see
    :func:`prune_generations`), which is a state the operator has to be able to see
    from ``~/.local-operator/logs`` on the automatic path, where nothing prints. A
    level that only appears under ``-v`` is how this condition stayed invisible in
    the first place (review round 2, MAJOR 1).
    """
    try:
        paths = sorted(directory.glob("*.json"))
    except OSError:
        # Cannot even see what is there. That is "unreadable", not "empty".
        logger.warning("cannot list the record namespace %s: keeping every generation", directory)
        return _NamespaceRead(
            unreadable=True,
            note=f"{directory} could not be listed, so every generation is kept",
        )
    records: list[Any] = []
    unreadable = False
    torn = False
    changed = False
    for path in paths:
        try:
            record = parse(json.loads(path.read_text(encoding="utf-8")))
        except FileNotFoundError:
            # LISTED AND THEN GONE IS NOT A RECORD THAT COULD NOT BE READ (review
            # round 3, MINOR 3). A publisher unlinks its own record when it exits and
            # another process's sweep moves a dead one into the sidecar, so the
            # window between this listing and this read is enough for either. The
            # answer stays INCOMPLETE — the record that was here a moment ago may
            # name any generation — but it must not be WORDED as corruption, or a
            # healthy machine is told its records are torn every time a session
            # starts or exits.
            logger.info("%s changed while it was read: %s went away", directory, path.name)
            unreadable = True
            changed = True
            continue
        except Exception as exc:  # noqa: BLE001 — one bad entry costs itself, not its neighbours
            # THE REASON IS IN THE LINE rather than in a traceback: the condition is
            # expected from time to time (a torn write, a record from a build that
            # is not this one), and one ``warning`` the operator can act on beats a
            # stack they have to read. ``logger.debug`` still has the whole thing.
            logger.warning(
                "unreadable record %s in %s (%s): it may name any generation, so "
                "every generation is kept until it is dealt with",
                path.name,
                directory,
                type(exc).__name__,
            )
            logger.debug("unreadable record %s", path, exc_info=True)
            unreadable = True
            torn = True
            continue
        if record is None:
            logger.warning(
                "record %s in %s is not a record of this kind: it may name any "
                "generation, so every generation is kept until it is dealt with",
                path.name,
                directory,
            )
            unreadable = True
            torn = True
            continue
        records.append(record)
    # A TORN ENTRY OUTRANKS A VANISHED ONE in the words, because it is the condition
    # an operator can act on; the vanished-only case says only what it knows.
    if torn:
        note = (
            f"{directory} holds a record that could not be read, so every generation "
            "is kept until it is dealt with"
        )
    elif changed:
        note = f"{directory} changed while it was read, so this pass kept every generation"
    else:
        note = ""
    return _NamespaceRead(tuple(_roots_from(records, field)), unreadable, note)


def _entry_names(config_root: Path, dirname: str) -> tuple[str, ...] | None:
    """The record file NAMES a namespace holds, listed WITHOUT reading them.

    Names beside a parse are what tell the registry-backed readers whether they saw
    everything: ``registry.scan`` returns one entry per file it could parse and
    silently drops the rest, so a listing that does not match IS the unreadable
    signal (see :func:`_records_under`) without a second parse pass that could
    disagree with the first. NAMES RATHER THAN A COUNT, because the two listings
    that bracket ``scan`` are also how a record that could not be parsed is told
    apart from a namespace that changed under the read (review round 3, MINOR 3) —
    the counts of the two shapes are identical, and a count cannot say which one
    happened. ``None`` means the directory could not be listed at all.

    The path is spelled here rather than asked for through ``registry.run_dir``,
    which CREATES the directory: this whole traversal is a read, and the same rule
    the sidecar reader states — a read must not leave a directory behind on a
    machine whose only problem is that something died — binds the listing too.
    """
    try:
        return tuple(sorted(entry.name for entry in (config_root / dirname).glob("*.json")))
    except OSError:
        return None


def _unreachable_namespace(config_root: Path, dirname: str) -> _NamespaceRead | None:
    """An ANSWER when a namespace cannot be read at all, or ``None`` to go and read it.

    TWO STATES LOOK ALIKE AND ARE NOT (review round 3, MAJOR 1). A namespace that was
    never created names nothing, and reading it must not create it (round 2, MINOR 1:
    ``registry.scan`` resolves its directory through ``run_dir``, which mkdirs). A
    namespace whose PATH EXISTS AND IS NOT A DIRECTORY — a stray file, an unpacked
    archive, a partial restore, a clobbered ``run/`` — used to get the same "empty,
    complete" answer through the same check, and that is a different fact: the
    records that were there are gone, and every runtime still importing from a
    generation has no record left to name it. Answering the obstructed path complete
    removed three generations where the build before it removed none.

    THE PARENT IS PART OF THE QUESTION, because the obstruction can BE the parent:
    with ``run/`` a regular file, ``run/mobile`` cannot exist, so a test on the leaf
    alone would file a clobbered ``run/`` under "never created".

    THE ABSENT BRANCH IS ALSO WHAT KEEPS ROUND 2'S MINOR 1 CLOSED: one
    ``referenced_install_roots()`` on a machine with nothing under ``run/`` created
    ``run/``, ``run/mobile`` and ``run/serve`` (measured), because both readers
    called ``scan``, which resolves its directory through ``run_dir``. Answering
    here, before ``scan``, is the fix; round 3 changed only which states are filed
    under it.
    """
    namespace = config_root / dirname
    if namespace.is_dir():
        return None
    if not namespace.exists() and (namespace.parent.is_dir() or not namespace.parent.exists()):
        # NEVER CREATED, or its parent is a directory that holds nothing: either way
        # there is nothing to protect, and answering without calling ``scan`` is what
        # keeps this read from creating the directories it was pointed at.
        return _NamespaceRead()
    if namespace.exists():
        note = f"{namespace} is not a directory, so its records could not be read"
    else:
        note = f"{namespace} cannot be listed: its parent {namespace.parent} is not a directory"
    logger.warning("%s: every generation is kept until it is dealt with", note)
    return _NamespaceRead(unreadable=True, note=f"{note}, so every generation is kept")


def _verdict_from_listing(
    namespace: Path,
    before: tuple[str, ...] | None,
    after: tuple[str, ...] | None,
    parsed: int,
) -> tuple[bool, str]:
    """Whether one registry-backed read was COMPLETE, and — when not — why, in words.

    THREE SHAPES, and the level each is logged at follows from what it can honestly
    claim (review round 3, MINOR 3):

    * UNLISTABLE — the namespace cannot be listed at all: ``warning``, read
      incomplete.
    * TORN — the listing did not change and fewer records came back than it holds, so
      a record that was there for the whole read could not be parsed: ``warning``,
      because this is the condition an operator can clear.
    * CHANGED — the listing changed under the read, i.e. a session started or exited
      between the two listings: ``info``, because the count mismatch this reader keys
      on is ALSO what ordinary churn produces, and a ``warning`` claiming a corrupt
      record every time a session starts or exits is how an operator learns to
      ignore the one that matters. The read is still INCOMPLETE either way — the
      record that appeared may name a tree, and the one that went away may have named
      another — so only the sentence changes, never the direction.
    """
    if before is None or after is None:
        logger.warning(
            "%s could not be listed: every generation is kept until it is dealt with", namespace
        )
        return True, f"{namespace} could not be listed, so every generation is kept"
    if before == after and len(before) == parsed:
        return False, ""
    if before == after:
        logger.warning(
            "%s holds a record this build could not read (%s listed, %s parsed): every "
            "generation is kept until it is dealt with",
            namespace,
            len(before),
            parsed,
        )
        return True, (
            f"{namespace} holds a record that could not be read, so every generation is "
            "kept until it is dealt with"
        )
    logger.info(
        "%s changed while it was read (%s records before, %s after, %s parsed): every "
        "generation is kept for this pass",
        namespace,
        len(before),
        len(after),
        parsed,
    )
    return True, f"{namespace} changed while it was read, so this pass kept every generation"


def _session_records_under(config_root: Path) -> _NamespaceRead:
    """``(record, install_root)`` from every live session record under one root.

    READ IN READER MODE (``reap=False``), and that is a decision rather than
    tidiness: the reaping scan DELETES a record it cannot parse ("unparseable
    records are deleted, not moved", ``registry.scan``). A prune that swept would
    therefore destroy the one artifact that might have named a tree and delete that
    tree on its NEXT run, having found a clean namespace — a read whose whole
    purpose is to decide whether a tree is named must not be the thing that erases
    the answer. Reader mode leaves every record where it is, and the count of
    entries beside the count of parsed records is then what says whether the
    namespace was read whole.

    AN ABSENT NAMESPACE IS ANSWERED WITHOUT CALLING ``scan``, because ``scan``
    creates it, and so is one that cannot be a directory at all — see
    :func:`_unreachable_namespace`, which draws the line between the two. The absent
    branch says the same thing the parse would — no records — so the only difference
    is the directory left behind on a machine where the only thing that happened was
    a read.
    """
    from local_operator.session.runtime.types import RUN_DIRNAME

    unreachable = _unreachable_namespace(config_root, RUN_DIRNAME)
    if unreachable is not None:
        return unreachable
    try:
        from local_operator.session.runtime import registry
        from local_operator.session.runtime.types import SessionRecord

        # THE LISTING BRACKETS THE READ (review round 3, MINOR 3): the mismatch that
        # says "something did not come back" cannot also say WHY it did not, and the
        # two names can.
        before = _entry_names(config_root, RUN_DIRNAME)
        parsed = registry.scan(config_root, parse=SessionRecord.from_json, reap=False)
        after = _entry_names(config_root, RUN_DIRNAME)
        unreadable, note = _verdict_from_listing(
            config_root / RUN_DIRNAME, before, after, len(parsed)
        )
        return _NamespaceRead(
            tuple(_roots_from([record for record, _state in parsed], "install_root")),
            unreadable=unreadable,
            note=note,
        )
    except Exception:  # noqa: BLE001 — unreadable is not empty; see ``_records_under``
        logger.warning(
            "session records unreadable under %s: every generation is kept until "
            "they are dealt with",
            config_root,
            exc_info=True,
        )
        return _NamespaceRead(
            unreadable=True,
            note=(f"{config_root / RUN_DIRNAME} could not be read, so every generation is kept"),
        )


def _serve_records_under(config_root: Path) -> _NamespaceRead:
    """``(record, prefix)`` from every ``lop serve`` record under one root.

    The same reader mode and the same count-beside-parse as the session namespace,
    for the same two reasons: this reader must not delete what it cannot read, and
    a daemon record that did not come back has to be distinguishable from one that
    was never there.

    THIS NAMESPACE'S HALF OF REVIEW ROUND 2's MAJOR 1 lives in the mismatch branch
    below. ``run/serve`` had no production reaper at all until
    :func:`server.registry.prune_serve_records` — the daemon's own boot now reaps
    it, past ``registry.REAPED_MAX_AGE_S`` so fresh evidence survives the first boot
    (review round 3, MINOR 2) — so an unreadable entry here used to pin this reader
    to ``complete=False`` on every later ``lop update``, for good. The reader still
    does not sweep (that is what makes it safe); what it does now is SAY SO, naming
    the namespace at a level an operator reads.
    """
    from local_operator.session.runtime.types import SERVE_RUN_DIRNAME

    unreachable = _unreachable_namespace(config_root, SERVE_RUN_DIRNAME)
    if unreachable is not None:
        return unreachable
    try:
        from local_operator.server import registry as serve_registry

        before = _entry_names(config_root, SERVE_RUN_DIRNAME)
        parsed = serve_registry.scan(config_root, reap=False)
        after = _entry_names(config_root, SERVE_RUN_DIRNAME)
        unreadable, note = _verdict_from_listing(
            config_root / SERVE_RUN_DIRNAME, before, after, len(parsed)
        )
        return _NamespaceRead(
            tuple(_roots_from([record for record, _state in parsed], "prefix")),
            unreadable=unreadable,
            note=note,
        )
    except Exception:  # noqa: BLE001 — same direction as above
        logger.warning(
            "serve records unreadable under %s: every generation is kept until they "
            "are dealt with",
            config_root,
            exc_info=True,
        )
        return _NamespaceRead(
            unreadable=True,
            note=(
                f"{config_root / SERVE_RUN_DIRNAME} could not be read, so every generation "
                "is kept"
            ),
        )


def _reaped_records_under(config_root: Path) -> _NamespaceRead:
    """``(record, root)`` from every reaped sidecar record under one config root.

    BOTH session namespaces, because ``registry.scan`` reaps whichever directory
    it is asked about and a serve daemon's record moves into its own sidecar. The
    records are parsed with the SAME types the live reader uses — a sidecar is a
    record that moved, not a different kind of file — so the two readers cannot
    come to disagree about what a root field means.

    EACH SIDECAR'S NOTE IS CARRIED OUT (review round 4, MAJOR 1). ``unreadable``
    alone said the read was incomplete without saying WHICH namespace failed, and
    this reader is the only route to the sidecars: a clobbered ``run/mobile/reaped``
    would then reach the operator as the generic "this build could not read" line,
    which is the naming that round 3's NIT 2 exists to require (it is also what
    lets the test assert the namespace by name rather than infer it from a count).
    """
    entries: list[tuple[Any, str]] = []
    unreadable = False
    notes: list[str] = []
    try:
        from local_operator.server.registry import ServeRecord
        from local_operator.session.runtime.types import (
            RUN_DIRNAME,
            SERVE_RUN_DIRNAME,
            SessionRecord,
        )

        for dirname, field, parse in (
            (RUN_DIRNAME, "install_root", SessionRecord.from_json),
            (SERVE_RUN_DIRNAME, "prefix", ServeRecord.from_json),
        ):
            read = _sidecar_records(config_root, dirname, parse, field)
            entries.extend(read.entries)
            unreadable = unreadable or read.unreadable
            if read.note:
                notes.append(read.note)
    except Exception:  # noqa: BLE001 — same direction as above
        logger.debug("reaped records unreadable under %s", config_root, exc_info=True)
        unreadable = True
        notes.append(f"{config_root} holds reaped records this build could not read")
    return _NamespaceRead(tuple(entries), unreadable=unreadable, note="; ".join(notes))


def _sidecar_records(config_root: Path, dirname: str, parse: Any, field: str) -> _NamespaceRead:
    """Every record in one namespace's ``reaped/`` sidecar, and whether it was all readable.

    GLOBBED rather than asked for through ``registry.reaped_dir``, which CREATES
    the directory (and its 0700 mode) on first use: a read must not leave a
    directory behind on a machine whose only problem is that something died. This
    is the same rule and the same reason ``attention._run_record_evidence``
    states for this sidecar.

    AND THE TREE A TORN SIDECAR NAMED IS KEPT, which is the second half of what a
    malformed entry costs. "A torn sidecar must not be why a prune stops protecting
    the other twenty-nine" is a bound on the OTHER records; it is not an exemption
    for the tree the torn one named, because that tree may be the one a live
    runtime is importing from and the record is unreadable precisely where it would
    have said so (review round 1, MINOR 4; QA round 1, Q3).

    A SIDECAR THAT IS NOT A DIRECTORY IS UNREADABLE, NOT EMPTY, for exactly the
    reason :func:`_unreachable_namespace` gives for the live namespaces (review
    round 4, MAJOR 1). ``_entries_in_directory`` lists through ``Path.glob``, and
    ``Path.glob`` SWALLOWS the ``OSError`` a path under a non-directory raises —
    measured, with ``reaped`` clobbered: ``list((root / dirname / "reaped").glob(
    "*.json")) == []``, not a raised error. A zero-entry listing is an "empty,
    complete" read, so the records that were there are gone from the answer while
    the plan still calls the namespace read whole, and the prune then removes a
    generation only this sidecar named. The predicate is asked at the LEAF, and
    its parent arm covers a ``run/<namespace>`` that is itself the obstruction.
    """
    from local_operator.session.runtime.registry import REAPED_DIRNAME

    unreachable = _unreachable_namespace(config_root, f"{dirname}/{REAPED_DIRNAME}")
    if unreachable is not None:
        return unreachable
    return _entries_in_directory(config_root / dirname / REAPED_DIRNAME, parse, field)


def _boot_records_under(config_root: Path) -> _NamespaceRead:
    """``(record, install_root)`` from every ``run/host`` boot record under one root.

    THE WINDOW THIS CLOSES. A runtime publishes its boot record before its first
    heartbeat — the design measured that gap at ~1.2 s — and the boot record is the
    only artifact that names the tree such a runtime is importing from during it.
    A prune in that window saw a superseded-looking tree with no record holding it
    and deleted the tree a runtime was mid-start on. The boot namespace is read
    here for the same reason ``journal.prune_boot_records`` reads it: it is the only
    place a starting runtime is visible at all.

    AND AN OBSTRUCTED ``run/host`` IS UNREADABLE, NOT EMPTY (review round 4, MAJOR
    1). This reader was left outside the predicate the live readers were moved
    onto, and ``Path.glob`` swallows the ``OSError`` a path under a non-directory
    raises, so a clobbered ``run/host`` — the same stray file, unpacked archive or
    partial restore the live namespaces are guarded against — read as zero boot
    records and ``unreadable=False``. Measured on a store of four generations with
    a real boot record naming one of them: ``complete=True``, and the prune removed
    the generation that record was the only witness for. The consequence is the
    direction this whole traversal exists to forbid, on the ONE artifact that names
    a runtime during its ~1.2 s pre-heartbeat window.
    """
    try:
        from local_operator.session.runtime.journal import BootRecord
        from local_operator.session.runtime.types import HOST_RUN_DIRNAME

        unreachable = _unreachable_namespace(config_root, HOST_RUN_DIRNAME)
        if unreachable is not None:
            return unreachable
        return _entries_in_directory(
            config_root / HOST_RUN_DIRNAME, BootRecord.from_json, "install_root"
        )
    except Exception:  # noqa: BLE001 — same direction as above
        logger.debug("boot records unreadable under %s", config_root, exc_info=True)
        return _NamespaceRead(unreadable=True)


#: The front end's own name for each act that can take an install tree away from
#: under a running runtime, stamped as the ``actor`` field of the stop marker that
#: act stages (see :func:`note_doomed_runtimes`).
#:
#: A CONSTANT RATHER THAN THIS PROCESS'S ``argv``, deliberately: the same act
#: reaches here from a direct ``lop install prune``, from an upgrade's own prune,
#: and — later — from whatever wraps them, and what a reader needs is the NAME OF
#: THE ACT rather than the spelling of whichever layer happened to be on top.
#: ``control._stop_marker_payload`` records this process's argv0 beside it, so the
#: artifact still answers "which process" as well as "what did it do".
ACTOR_PRUNE = "lop install prune"
ACTOR_REPAIR = "lop install repair"
ACTOR_UPGRADE = "lop update"

#: The mechanism tokens those markers carry.
#:
#: The operator-facing words live with the renderer
#: (``incidents.INVOLUNTARY_MECHANISM_LABELS``); the tokens are spelled at the
#: write site for the same reason ``control`` spells its rung tokens
#: (``"socket"``/``"sigterm"``/``"sigkill"``) literally — one vocabulary, and a
#: renderer that does not know a token degrades to naming the actor alone rather
#: than leaking the writer's spelling onto an operator's screen.
MECHANISM_GENERATION_PRUNE = "generation-prune"
MECHANISM_IN_PLACE_INSTALL = "in-place-install"


def _record_index_with_status() -> tuple[list[tuple[Any, Path]], tuple[Path, ...], tuple[str, ...]]:
    """One fresh census, retaining both provenance and uncertainty.

    Destructive generation collection needs the same read's references AND
    gaps. Dropping gaps was acceptable for best-effort attribution, never for
    deciding whether a tree may be removed. No process-lifetime guarantee is
    implied by a complete census; later or undiscoverable consumers remain a
    separate admission/removal problem.
    """
    index: list[tuple[Any, Path]] = []
    roots: list[Path] = []
    gaps: list[str] = []
    for config_root in _config_roots():
        records, missing = _records_under(config_root)
        gaps.extend(missing)
        for record, value in records:
            index.append((record, config_root))
            roots.append(_real(Path(value)))
    return index, tuple(roots), tuple(gaps)


def _record_index() -> list[tuple[Any, Path]]:
    """Best-effort attribution index; callers authorizing removal need status."""
    return _record_index_with_status()[0]


def note_doomed_runtimes(
    tree: Path,
    *,
    mechanism: str,
    actor: str = "",
    records: Sequence[tuple[Any, Path]] | None = None,
) -> list[tuple[Any, Path]]:
    """Attest, for every runtime importing from ``tree``, that ``tree`` is going away.

    EVERY HARNESS-CAUSED DEATH NAMES ITS ACTOR, and this is the call that makes the
    deletions do it. Called by the process that is about to remove the tree,
    immediately before it does, because from that moment the runtimes inside it
    cannot record anything themselves: an install that ran over a busy fleet left
    every session on the machine dead mid-turn with no exit record anywhere
    (AGENTS.md, "Installing over a live fleet"), and the 2026-09-18 sweep of 25
    runtimes in 13 s left no artifact naming any actor at all. A marker staged here
    turns both into attributable deaths — ``runtime-killed`` with the mechanism and
    actor on the reason — instead of a silent disappearance.

    ONLY THE RUNTIMES THE TREE ACTUALLY FEEDS are attested, by install root rather
    than by record kind: a session mid-turn, a session whose record has already been
    reaped (its runtime may still hold the tree), one that has booted but not yet
    heartbeated, and the ``serve`` daemon serving from it are all in
    :func:`_records_under`. A record with no conversation to write into — the serve
    daemon's — is skipped by ``control.note_involuntary_stop`` itself, which is why
    the returned list is the records a marker was actually written for and not the
    records that named the tree.

    ``records`` lets a caller hand over the exact traversal used for its
    decision. The prune now checks a fresh complete census per candidate and
    vetoes removal whenever that same read names the tree.

    THE RETURN VALUE IS ``(record, config root)`` PAIRS, not bare records, and the
    second element is carried for the one caller that has to take an attestation
    BACK: a marker is written into the conversation directory under that root, so
    that is what a withdrawal has to be able to name (see
    ``control.withdraw_involuntary_stop``, which the prune and the in-place install
    call when the act they attested does not complete).

    An attestation is not permission to delete a referenced generation. The
    collector's fresh census is a veto before this call, including references
    absent from its initial snapshot. Consumers publishing after that final
    census, or absent from all supported namespaces, still require a lifetime
    lease design; attribution alone does not make their removal safe.
    """
    target = _real(tree)
    attested: list[tuple[Any, Path]] = []
    index = _record_index() if records is None else records
    for record, config_root in index:
        # TWO SPELLINGS, ONE MEANING, and both are named here rather than reached
        # for by a third reader (review round 1, NIT 4): a session record (live,
        # reaped, or boot) spells the tree ``install_root``, and the ``lop serve``
        # record spells the same fact ``prefix``. A record kind carrying a third
        # spelling would attest nothing at all here, silently — which is why the
        # readers that PARSE those kinds pass the field explicitly
        # (:func:`_roots_from`) and only this caller, which holds a record of
        # either kind without knowing which, reads both.
        value = str(getattr(record, "install_root", "") or getattr(record, "prefix", "") or "")
        if not value:
            continue
        install_root = _real(Path(value))
        if install_root != target and target not in install_root.parents:
            continue
        if _attests(record, config_root, mechanism=mechanism, actor=actor):
            attested.append((record, config_root))
            continue
        # A RUNTIME THAT COULD NOT BE ATTESTED IS ITSELF WORTH A LINE. The marker
        # goes into the victim's conversation directory and ``registry.write_stop_marker``
        # deliberately does not create one (a stop must not leave a directory behind
        # for a session that never existed) — so a record whose conversation was
        # deleted, or a serve daemon that has no conversation at all, cannot be
        # attested. That is a real gap in the artifact, and the acting process is the
        # only party that can say so: silent here, it would read afterwards as "nobody
        # was affected", which is the exact confusion this whole path exists to end.
        logger.warning(
            "removing %s could not attest pid %s: no conversation directory under %s",
            tree,
            getattr(record, "pid", "?"),
            config_root,
        )
    return attested


def _attests(record: Any, config_root: Path, *, mechanism: str, actor: str) -> bool:
    """``note_involuntary_stop``, with its failures LOUD rather than fatal.

    The marker write is best-effort by contract, but this caller must not be its
    exception path either: a prune that raised here would abort with some
    generations already deleted and the rest standing — a worse outcome than an
    unattested deletion, and one no operator asked for. A record shape this writer
    cannot read is logged as the gap it is (never swallowed silently) and the
    deletion proceeds, because the alternative is a prune that cannot run at all.
    """
    from local_operator.session.runtime.control import note_involuntary_stop

    try:
        return note_involuntary_stop(record, config_root, mechanism=mechanism, actor=actor)
    except Exception:  # noqa: BLE001 — the deletion outranks the paperwork
        logger.warning(
            "could not attest pid %s before removing its tree",
            getattr(record, "pid", "?"),
            exc_info=True,
        )
        return False


def withdraw_involuntary_stops(attested: Iterable[tuple[Any, Path]], *, mechanism: str) -> None:
    """Take back the attestations of an act that did NOT complete.

    The counterpart of :func:`note_doomed_runtimes`, for the same reason the stop
    ladder has one: a marker is keyed to the live RUN (session, pid, start time),
    so it covers every later death of that same process until something displaces
    it — and an act that failed, or never started, leaves a verdict on disk that
    names it for a death it may have had nothing to do with. The tree is still
    there and the command says so (``_REMOVAL_FAILED_REASON``, or the raised
    ``UpdateError``), so the artifact has to agree with the report the operator
    read (review round 1, MINOR 2).

    THE RESIDUAL GAP IS STATED RATHER THAN HIDDEN. A FAILED act can still have
    touched part of a tree — ``shutil.rmtree`` continues past an entry it cannot
    remove, and pip rewrites as it goes — so a runtime that dies afterwards reads
    ``unattributed`` where a name would have been possible. That is the gap
    :data:`incidents.KILL_UNATTRIBUTED` exists to state affirmatively, and it is
    the direction this file already prefers: a false attribution is worse than
    none, because it sends an investigation at a party that did not act.

    Best-effort like every other evidence write, and per record: one withdrawal
    that raises must not leave the rest on disk, so each is attempted and the
    failure is logged as the gap it is.
    """
    try:
        from local_operator.session.runtime import control

        for record, config_root in attested:
            try:
                control.withdraw_involuntary_stop(record, config_root, mechanism=mechanism)
            except Exception:  # noqa: BLE001 — cleanup of one marker never fails the act's report
                logger.warning(
                    "could not withdraw the attestation for pid %s",
                    getattr(record, "pid", "?"),
                    exc_info=True,
                )
    except Exception:  # noqa: BLE001 — see above
        logger.warning("could not withdraw involuntary stop markers", exc_info=True)


def _real(path: Path) -> Path:
    """``path`` with links resolved, and never raising.

    Every comparison in :func:`prune_generations` is between a directory the
    pointer NAMED and a directory this function LISTED, and the two are two
    spellings of one path (``/tmp`` is a symlink to ``/private/tmp`` on this
    platform, and the pointer is written from ``Path.home()``). They must
    compare equal, so both sides go through here. ``Path.resolve`` is the wrong
    tool for it: it raises when a component is replaced underneath it
    (measured — see :func:`current_generation`), and a prune that raised
    halfway through would be the worst of both outcomes.
    """
    return Path(os.path.realpath(path))


@dataclass(frozen=True)
class UndoOutcome:
    """What :func:`_undo_migration` actually did, and whether all of it landed.

    ``parts`` are the clauses the refusal sentence is built from, one per step,
    because the sentence used to state ONE fixed outcome for all three — and on
    an already-adopted machine the pointer is put back and the existing shim is
    kept, so "the pointer, the daemon shim and the copied tree are gone" was
    false twice over on the very state R6-1 created (Q1). ``complete`` is what
    licenses the closing "this machine is as it was": it is true only when every
    step reached its outcome, so a copy that survived removal does not get
    described as the machine being as it was.
    """

    parts: tuple[str, ...]
    complete: bool


@_install_mutation
def _undo_migration(
    generation: Path, *, remove_shim: bool, previous: Path | None = None
) -> UndoOutcome:
    """Put the machine back when a migration fails after the flip (D1, R6-1).

    Best-effort and never raising, for the same reason ``_remove_tree`` is: the
    caller is about to report the real error, and cleanup that raises would
    replace it. Each step is narrow on purpose:

    * the pointer is put back to whatever it named BEFORE this run (``previous``);
      "it names our generation" cannot tell whether this run created it — after
      ``flip_pointer`` that is true either way — and unlinking an already-adopted
      machine's pointer leaves ``lop`` on PATH DANGLING while the refusal claims
      the machine is as it was (review round 6, R6-1: measured, `lop` on PATH
      stopped resolving and the generation that had been current became
      unreferenced);
    * the shim is unlinked when this run found none (``remove_shim``), which is the
      only case in which it can have planted one — and the plant happens AFTER the
      step that fails, so on a fresh machine there is usually nothing there at all.
      The clause reports which of the two it was (review round 1, R1-2);
    * the copy goes through ``_remove_tree``, which reports what it could not
      remove instead of claiming it.

    ``previous`` CAN BE GONE BY THE TIME THIS RUNS, which is why the handler below
    catches ``UpdateError`` as well as ``OSError`` (review round 7, R7-1). Pruning
    is exactly the operation this layout invites while an install runs, and
    ``flip_pointer`` answers a target that has been removed with ``UpdateError``,
    not ``OSError``: catching only the latter let that escape a function whose
    contract is that it does not raise — past the shim and past the copy — so the
    pointer stayed on the refused generation WITH that generation's tree still on
    disk. That is the half-layout state D1 exists to prevent, reached by the race
    this layout makes reachable, and it was measured rather than argued.

    THE COPY IS WHERE AN UN-RESTORABLE POINTER GOES, because both consumers of
    ``current`` insist on the layout's SHAPE. ``~/.local/bin/<name>`` names
    ``<stable>/current/bin/<name>``, and the supervised shim resolves the pointer
    once and execs ``<current>/tools/local-operator/bin/python3``. That rules out
    the two obvious answers, both measured: REMOVING the pointer leaves the launcher
    with no code to run (review round 1, Q1: ``lop --version`` answered *No such file
    or directory*), and MOVING it to the install this run copied FROM aims the shim
    at a venv whose install sits at its own root, so ``<target>/tools/local-operator/
    bin/python3`` cannot exist, ``/bin/sh`` exits 126 before the shim's own legible
    ``exit 78`` can fire, and the refusal still read as if the supervised path lived
    (review round 2, R2-1/Q-R2-1). The refused COPY is the one tree here that is
    generation-shaped by construction — ``copytree`` put the legacy venv at
    ``<copy>/tools/local-operator`` and ``_link_generation_bin`` gave the root its
    own ``bin`` — so the copy is KEPT and the pointer is aimed at it. That is the
    pair ``flip_pointer`` had already made when the failure happened, which is why
    the sentence now says the copy was kept rather than claiming a clean rollback.

    WHAT DECIDES WHETHER THE COPY MUST STAY IS RESOLUTION, not authorship: whether
    anything resolves through the pointer right now (:func:`_pointer_consumers`,
    asked of the filesystem rather than of the return value of the call that wrote
    the launchers — a launcher spelled differently, or written by an older build, is
    load-bearing without being in that list; QA round 2, Q-R2-3). With nothing
    resolving through the pointer there is no consumer to keep alive, so unlinking
    it IS the pre-migration state — which is what a machine that had not adopted the
    layout wants back, and what the refreshed D1 test pins (review round 1, R1-1).
    """
    parts: list[str] = []
    complete = True
    keep_copy = False
    target = current_generation()
    names_our_copy = target is not None and _real(target) == _real(generation)
    if target is not None and not names_our_copy:
        # A late rollback owns its refused copy, not another writer's pointer,
        # launchers or daemon shim. Leave all shared state untouched.
        return UndoOutcome(parts=("the pointer left naming another generation",), complete=False)
    record = install_transaction.read_record(generation / install_transaction.ATTEMPT_NAME)
    if record and record.get("pid") == os.getpid() and isinstance(record.get("nonce"), str):
        install_transaction.finish_attempt(generation, record["nonce"])
    consumers = _pointer_consumers()

    # The path the pointer was actually put back to, or ``None``. Held separately
    # from ``previous`` so the clauses below can say what HAPPENED rather than what
    # was intended — and so the claim sits inside the same condition as the
    # narrowing it depends on.
    restored_to: Path | None = None
    if names_our_copy and previous is not None:
        try:
            flip_pointer(previous)
            restored_to = previous
        except (OSError, UpdateError) as exc:
            # NOT "as it was": the generation this run found is gone (or unreadable),
            # so the state it found cannot be restored — the closing clause of the
            # refusal is left off rather than claimed.
            #
            # ONE LINE, with no stack (QA round 1, Q2): this now fires for
            # ``UpdateError`` too, and the operator's next line is the refusal
            # itself. An eight-line traceback above it buried the two sentences that
            # matter — 1165 of 1165 stderr bytes were the warning and its stack.
            complete = False
            logger.warning("could not put %s back: %s", pointer_path(), exc)

    # ``None`` means the pointer is left alone; a string is the reason it is removed.
    # ONE removal site for both dead-pointer shapes, so the deletion guard that
    # counts the unlinks this function holds stays honest.
    unlink_reason: str | None = None
    if restored_to is not None:
        parts.append(f"the pointer put back to {restored_to.name}")
    elif target is not None and not names_our_copy:
        # Somebody else's flip landed while this migration was failing. Their
        # generation is live, so the pointer resolves through it and is not ours to
        # move — and it is not "as it was" either, because it names neither this
        # run's copy nor what it named before this run.
        parts.append("the pointer left naming another generation")
        complete = False
    elif consumers:
        # KEEP THE COPY AND PUT THE POINTER ON IT. It is the only generation-shaped
        # tree in this scenario, and both consumers resolve through the shape.
        if names_our_copy:
            parts.append(
                f"the copy {generation.name} kept, with {pointer_path()} left on it — the only "
                "generation root left, and the daemon image and `lop` on your PATH both "
                "resolve through it"
            )
            keep_copy = True
        else:
            try:
                flip_pointer(generation)
                parts.append(
                    f"the copy {generation.name} kept, with {pointer_path()} moved onto it — the "
                    "only generation root left, and the daemon image and `lop` on your PATH both "
                    "resolve through it"
                )
            except (OSError, UpdateError) as exc:
                # Nothing better exists to point at, and a pointer on a tree that is
                # not there is the state this whole layout exists to avoid — so the
                # copy stays and the sentence says the pointer did not move.
                logger.warning("could not point %s at %s: %s", pointer_path(), generation, exc)
                parts.append(
                    f"the copy {generation.name} kept, but {pointer_path()} could not be moved "
                    f"onto it: {exc}"
                )
            keep_copy = True
        complete = False
    else:
        # Nothing resolves through the pointer, so unlinking it IS the pre-migration
        # state: it is what this run created, and removing it puts the machine back
        # exactly as D1 asked. With a ``previous`` that could not be restored, the
        # machine is not as it was either way, and the clause says which of the two
        # happened.
        unlink_reason = "the generation it named is gone" if previous is not None else ""
        if previous is not None:
            complete = False
    if unlink_reason is not None:
        try:
            pointer_path().unlink(missing_ok=True)
            parts.append(
                f"the pointer removed — {unlink_reason}" if unlink_reason else "the pointer removed"
            )
        except OSError as exc:  # pragma: no cover — nothing further to do about it
            logger.warning("could not undo %s: %s", pointer_path(), exc)
            parts.append(f"the pointer still at {pointer_path()}")
            complete = False
    shim = daemon_image_path()
    if remove_shim:
        # ``remove_shim`` MEANS "it was absent before this run", NOT "this run planted
        # one": the only plant happens after the step that failed, so on a fresh
        # machine there is nothing here to unlink, and the clause claimed a removal
        # that never happened (review round 1, R1-2).
        try:
            if shim.exists():
                shim.unlink(missing_ok=True)
                parts.append("the daemon shim removed")
            else:
                parts.append("no daemon shim to remove")
        except (OSError, RuntimeError) as exc:  # pragma: no cover — unreadable or gone
            logger.warning("could not undo %s: %s", shim, exc)
            parts.append(f"the daemon shim still at {shim}")
            complete = False
    else:
        parts.append("the daemon shim that was already there kept")
    if not keep_copy:
        # The pointer names something else (or names nothing, with nothing resolving
        # through it), so this copy is nobody's and removing it is the whole of the
        # cleanup. When the pointer DOES name it, the copy was kept above and there
        # is nothing to do here — deleting it is the one thing that would leave the
        # launcher and the shim with nothing to resolve through.
        if _remove_tree(generation):
            parts.append(f"the copy {generation.name} removed")
        else:
            logger.warning("the refused migration's copy is still at %s", generation)
            parts.append(f"the copy still at {generation}")
            complete = False
    return UndoOutcome(parts=tuple(parts), complete=complete)


#: The reason a removal candidate carries when the attempt failed. Spelled once
#: because the SUMMARY reads it back: a header saying ``nothing to remove`` above
#: rows saying ``could not be removed; it is still there`` is the one pair of
#: lines on this surface that contradicted each other (Q2).
_REMOVAL_FAILED_REASON = "could not be removed; it is still there"


@dataclass(frozen=True)
class PruneDecision:
    """One generation's fate, and the reason for it, in the CLI's own words."""

    path: Path
    removed: bool
    reason: str


@dataclass(frozen=True)
class PrunePlan:
    """What a prune decided: the removals, and the keeps WITH their reasons.

    The keeps are part of the answer because the command that runs this exists to
    explain a retention decision. Reporting only the removals left ``nothing to
    remove`` with three different meanings, and made the one tree a live session
    was still running from — the single most important thing that output could
    say — invisible (design review round 1, D3).

    ``references_complete`` IS PART OF THE ANSWER for the same reason, and it is
    the one field here that is about the READ rather than about a generation
    (review round 2, MAJOR 1). When it is ``False`` every candidate carries
    ``_UNREADABLE_RECORD_REASON``, and a caller that prints only removals
    therefore prints NOTHING on every subsequent run — the operator sees a prune
    that reclaims no disk and says nothing, on a machine whose generation count is
    the reason this function exists at all. The flag travels with the plan so that
    the automatic path (:func:`prune_notice_lines`) can say so in one line.
    """

    removed: tuple[Path, ...]
    decisions: tuple[PruneDecision, ...]
    #: Whether the record read behind this plan finished. ``False`` means at least
    #: one namespace could not be read whole, so nothing was removed and the
    #: condition is the one an operator has to clear (see the class docstring).
    references_complete: bool = True
    #: WHY it did not finish, one clause per namespace, in the words the notice line
    #: reads — carried rather than reconstructed, because "a record could not be
    #: read" is a claim the churn case does not support (review round 3, MINOR 3).
    references_gaps: tuple[str, ...] = ()

    @property
    def kept(self) -> tuple[PruneDecision, ...]:
        """The generations that survived, in the order they were considered."""
        return tuple(decision for decision in self.decisions if not decision.removed)


def _running_generation() -> Path | None:
    """The generation THIS process imports from, or ``None`` when it is not one of ours.

    THE PRUNE'S OWN REFERENCE, and the one no record can carry for it: an
    updater process runs from the generation it is REPLACING, and the pointer
    flip lands before the prune — so mid-flow the running tree is named by
    neither the pointer nor any namespace :func:`referenced_install_roots`
    reads. The keep margin covered it only incidentally, through a sort
    position, and on 2026-10-10 that was the exact thing a directory mtime
    bump moved (the #2173 QA victim; see :func:`prune_generations`).

    Identity is the fix, resolved the way a record's ``install_root`` is: the
    process's own install root is its venv (``<gen>/tools/local-operator`` —
    ``process_install_root`` reads ``sys.prefix``), and the generation it
    belongs to is two levels up. Only a path that IS one of our generations
    may claim a generation (:func:`_is_generation_install`), so an editable
    checkout or a plain ``uv tool`` install protects nothing — and an answer
    that cannot be established is simply absent, which leaves every other rule
    in the caller exactly as it was.
    """
    root = Path(process_install_root())
    if not _is_generation_install(root):
        return None
    return _real(root.parent.parent)


@_install_mutation
def prune_generations(
    *,
    keep: int = DEFAULT_KEEP_GENERATIONS,
    referenced: Iterable[str | Path] | ReferencedTrees = (),
    now: float | None = None,
    actor: str = "",
    dry_run: bool = False,
) -> PrunePlan:
    """Delete the generations nothing can still be importing from.

    ``dry_run`` DECIDES WITHOUT DELETING, and it is the same predicate rather than
    a second one. The capacity controller must ask "what is provably
    unreferenced?" without acting, and a parallel read-only implementation of the
    safety rules is exactly how the two would drift and the weaker one would end up
    doing the deleting. With ``dry_run`` set a candidate that WOULD be removed is
    recorded as a removal in the returned plan and its tree is left alone; no
    attestation is written, because there is no act to name (the same reason a kept
    candidate is never attested).

    RETENTION IS STRUCTURAL, NOT A COUNT. A generation is kept when it is the
    pointer's target, when a live or persisted record names its install root,
    when it is the tree this process is running from, or when it is one of the
    last ``keep`` generations nothing refers to. The first three are the reason
    this is safe to run while the machine is busy: a runtime's own tree is never
    a candidate, and the count is only the margin for a session that has no
    record yet.

    THE EVICTION ORDER IS THE NAME, NOT THE mtime, AND THE RUNNING TREE IS KEPT
    BY IDENTITY (2026-10-10, QA round 1 on #2173's install flow). The pick used
    to be the oldest directory mtime, and a single ``rm`` inside a stale
    generation moves that directory's mtime to now — the harness did exactly
    that, the touched tree jumped ahead, and the victim became the generation
    the updater was RUNNING from, which is unreferenced mid-flow because the
    install has already flipped ``current``. The name is ``<stamp>-<token>``
    (``_new_generation_id``), so name order IS creation order and no touch can
    move it; the mtime remains the right read where the question is AGE, not
    order — the in-flight rule below — and that direction is fail-closed (a
    fresher mtime keeps the tree).

    EVERY CANDIDATE GETS A FRESH CENSUS IMMEDIATELY BEFORE REMOVAL, AND A
    REFERENCE IT FINDS VETOES THE REMOVAL. The ``referenced`` snapshot the caller
    passes is taken before the pass, so a runtime that publishes its boot record
    afterwards — or between two candidates — is invisible to it. The per-candidate
    read (:func:`_record_index_with_status`) keeps the candidate when a record
    names it and also when any namespace could not be read, and a candidate that
    survives is never attested (a marker for a tree that survives would be a false
    attribution).

    WHAT THIS DOES NOT GIVE. It is a census, not a lease: a runtime that publishes
    after the final read, or one no supported namespace describes (a resource
    helper, an attached process), is not protected, and nothing here claims
    otherwise. It also does not name who removed a tree: ``actor`` is the front
    end's own name for the request (see :data:`ACTOR_PRUNE`), recorded in a marker
    only when :func:`note_doomed_runtimes` still finds a runtime to attest, which
    the veto above now makes rare.

    THIS RUNS ON DEMAND (``lop install prune``), AFTER EVERY SUCCESSFUL PROMOTION
    (:func:`reclaim_after_promotion`, the PyPI, snapshot and mesh tails, unless
    ``update.auto_prune`` is off) and, as ``dry_run``, from capacity measurement.
    One function for all three, so the automatic pass can never be looser than the
    command an operator runs by hand. Deletion is what keeps the
    layout from being a leak — each generation is a whole venv — so removals are
    returned rather than only logged, because the caller reports them: a silent
    136 MB delete is not something this tool gets to do. The KEEPS are returned too, with their
    reasons, for the same argument in the other direction (design review D3).

    ``.lop-source``-less generations are skipped unless they are older than
    :data:`_PARTIAL_TTL_S`, which is the only shape a ``kill -9`` mid-install
    leaves behind (every ordinary failure removes its own tree, and a finished
    generation always carries a marker). That rule is also what makes a prune
    safe to run while an install is in flight: the tree being built has no
    marker yet, so it is skipped even though nothing references it.

    THE MARGIN COUNTS MARKER-CARRYING GENERATIONS ONLY. An in-flight tree used to
    hold one of the ``keep`` places while itself being skipped by the age rule,
    so the margin protected one fewer finished generation than it promises,
    exactly while an install was running (QA round 2, Q3).

    AN UNREADABLE RECORD KEEPS THE TREE IT MIGHT NAME, and this is the one rule here
    that trades disk for certainty rather than the other way round (review round 1,
    MINOR 4; QA round 1, Q2/Q3). ``referenced`` may arrive as a
    :class:`ReferencedTrees` whose read was INCOMPLETE — an entry that would not
    parse, a namespace that could not be listed — and an incomplete read proves
    nothing by omission: the record it could not read may name any candidate, so
    every candidate is kept instead of one of them being deleted on the strength of
    a read that did not finish. The unsafe direction is not the default because it
    is not recoverable: a tree deleted while a runtime imports from it kills that
    runtime mid-turn, and the runtime's own record cannot be written afterwards —
    which is the incident this whole change set exists to end. A plain iterable of
    roots carries no such fact and is complete by construction, which is what a
    caller that resolved its own tree list is saying.

    AND AN INCOMPLETE READ IS REPORTED RATHER THAN ONLY OBEYED. The read being
    incomplete is the reason nothing is removed here, so it is carried out on the
    plan (:attr:`PrunePlan.references_complete`, with the reason it did not finish
    in :attr:`PrunePlan.references_gaps`) and printed by :func:`prune_notice_lines`
    — a prune that keeps everything must not look, on the upgrade path, like a
    prune that had nothing to do. Both readers that can discover the condition
    already log it with the file and the namespace; this is the same fact on the
    surface the operator is actually looking at.
    """
    generations = generations_dir()
    if not generations.is_dir():
        return PrunePlan(removed=(), decisions=())
    moment = time.time() if now is None else now
    references_complete = True
    references_gaps: tuple[str, ...] = ()
    if isinstance(referenced, ReferencedTrees):
        references_complete = referenced.complete
        references_gaps = referenced.gaps
        referenced = referenced.roots
    wanted: set[Path] = set()
    current = current_generation()
    if current is None and is_link(pointer_path()):
        # A pointer that EXISTS and does not resolve: a flip being renamed, or a
        # link left dangling by a deleted generation. Either way this function
        # cannot tell which tree is live, and the answer to "I cannot tell" is
        # to delete nothing. The marker-age rule below is written the same way,
        # for the same reason: doubt keeps trees.
        logger.warning(
            "install pointer %s does not resolve; keeping every generation", pointer_path()
        )
        everything = sorted(
            (path for path in generations.iterdir() if path.is_dir() and not is_link(path)),
            key=lambda path: (path.stat().st_mtime, path.name),
        )
        return PrunePlan(
            removed=(),
            decisions=tuple(
                PruneDecision(path, False, "the pointer does not resolve, so nothing is removed")
                for path in everything
            ),
            references_complete=references_complete,
            references_gaps=references_gaps,
        )
    if current is not None:
        wanted.add(_real(current))
    # THE STAGING SWEEP IS A MUTATION, so a dry run must not perform it: the
    # caller asked what WOULD be reclaimed, and removing an aged staging link /
    # alias here would be a real tree change on a decision-only path. The normal
    # path is unchanged.
    if not dry_run:
        _sweep_staging_links(moment)
    named_by_a_record: set[Path] = set()
    for root in referenced:
        try:
            # A record names the venv (``<gen>/tools/local-operator``), and the
            # generation it belongs to is two levels up.
            named_by_a_record.add(_real(Path(root).parent.parent))
        except OSError:  # pragma: no cover — an unresolvable reference keeps nothing extra
            continue
    wanted |= named_by_a_record
    # THE TREE THIS PROCESS IS RUNNING FROM IS NEVER A CANDIDATE (see
    # _running_generation): the updater imports from the generation it is
    # REPLACING, and this prune runs after the flip, so mid-flow that tree is
    # named by no pointer and no record. Order cannot carry this protection —
    # the running generation can be the oldest name in the store — so it is
    # the identity of the path, added here where every reference is assembled.
    running = _running_generation()
    if running is not None:
        wanted.add(running)
    entries = sorted(
        # ``is_dir()`` follows symlinks, so it admits a link to a directory; the
        # layout never writes one there (``_reserve_generation`` uses ``mkdir``),
        # and ``_remove_tree`` refuses a symlink by design — but a link is not one
        # of our generations, so it is not a pruning candidate at all (review
        # round 4, R4-1: this is the shape that handed one to the remover).
        (path for path in generations.iterdir() if path.is_dir() and not is_link(path)),
        # SORTED BY NAME, NEVER BY mtime (2026-10-10, QA round 1 on #2173's
        # install flow): the name is ``<stamp>-<token>``, timestamp first, so
        # name order IS creation order — and unlike the directory mtime it
        # cannot be moved by anything that merely touches the tree. Under mtime
        # order, one ``rm`` inside a stale generation moved that directory's
        # mtime to now, the touched tree jumped AHEAD of the one the updater
        # was running from, and the running tree became the victim. mtime
        # remains the right read where the question is AGE, not order — the
        # in-flight rule below — and that direction is fail-closed.
        key=lambda path: path.name,
    )

    def _marker(path: Path) -> bool:
        return (path / "tools" / DISTRIBUTION_NAME / ".lop-source").is_file()

    survivors = [path for path in entries if _real(path) not in wanted]
    # The margin is over SURVIVORS THAT CARRY A MARKER: an in-flight tree is
    # skipped by the age rule below, so letting it hold a place would shrink the
    # margin for finished builds whenever an install was running (QA Q3).
    carrying = [path for path in survivors if _marker(path)]
    margin = max(0, len(carrying) - max(0, keep))
    # Resolved for the same reason ``wanted`` is: a set of unresolved paths
    # would never match, and pruning would silently keep every generation
    # forever (found by its own test, not by inspection).
    removable = {_real(path) for path in carrying[:margin]}

    removed: list[Path] = []
    decisions: list[PruneDecision] = []
    # Keep paths pay no additional scan. Each removal candidate gets a fresh
    # census: a boot record can appear after the caller's initial snapshot or
    # after an earlier candidate. That newly observed holder is a veto, never
    # merely a reason to record the harm before deleting its generation.
    for path in entries:
        resolved = _real(path)
        if install_transaction.attempt_protected(path):
            decisions.append(PruneDecision(path, False, "a live or unconfirmed install attempt"))
            continue
        if current is not None and resolved == _real(current):
            decisions.append(PruneDecision(path, False, "the pointer's target"))
            continue
        if running is not None and resolved == running:
            decisions.append(PruneDecision(path, False, "the tree this process is running from"))
            continue
        if resolved in named_by_a_record:
            decisions.append(PruneDecision(path, False, _RECORD_NAMES_REASON))
            continue
        removal_reason = "superseded, unreferenced"
        if not _marker(path):
            removal_reason = (
                f"no .lop-source: crash debris, older than {retention_label(_PARTIAL_TTL_S)}"
            )
            try:
                in_flight = moment - path.stat().st_mtime < _PARTIAL_TTL_S
            except OSError:  # pragma: no cover — vanished under us, nothing to do
                continue
            if in_flight:
                decisions.append(PruneDecision(path, False, "no .lop-source: an install in flight"))
                continue
        elif resolved not in removable:
            decisions.append(PruneDecision(path, False, f"unreferenced, but within --keep {keep}"))
            continue
        if not references_complete:
            # AN UNREADABLE RECORD KEEPS THE TREE IT MIGHT NAME, which is the only
            # reason this check sits HERE rather than at the top of the function:
            # every keep above has a reason of its own and keeps its own wording,
            # and only a candidate that would otherwise be REMOVED needs the
            # unreadable read to speak for it (see the docstring). Nothing is
            # attested below either — with no removal there is no act to name.
            decisions.append(PruneDecision(path, False, _UNREADABLE_RECORD_REASON))
            continue
        index, fresh_roots, fresh_gaps = _record_index_with_status()
        if fresh_gaps:
            references_complete = False
            references_gaps = tuple(dict.fromkeys((*references_gaps, *fresh_gaps)))
            decisions.append(PruneDecision(path, False, _UNREADABLE_RECORD_REASON))
            continue
        if any(root == resolved or resolved in root.parents for root in fresh_roots):
            decisions.append(PruneDecision(path, False, _RECORD_NAMES_REASON))
            continue
        # DRY RUN STOPS HERE: the decision is made, the tree is not touched, and
        # no attestation is written — a marker for a tree that survives would be a
        # false attribution, the same argument the keep paths above make.
        if dry_run:
            removed.append(path)
            decisions.append(PruneDecision(path, True, removal_reason))
            continue
        # ATTEST BEFORE THE TREE GOES, for whatever the fresh census above still
        # leaves to attest. That set is now normally empty: any record that names
        # this tree vetoed it, and ``note_doomed_runtimes`` reads the same index
        # with the same match, so it is expected to find nothing; it stays as a
        # second line rather than being removed in a comment-only change. It sits
        # HERE rather than at the top because a kept candidate is not a doom, and a
        # marker for a tree that survives would be a false attribution. Records
        # published after the census above, before the removal below, are not
        # covered: that window is real and bounded, not closed.
        attested = note_doomed_runtimes(
            path,
            mechanism=MECHANISM_GENERATION_PRUNE,
            actor=actor,
            records=index,
        )
        if _remove_tree(path):
            removed.append(path)
            decisions.append(PruneDecision(path, True, removal_reason))
        else:
            # A removal candidate that survived the attempt is NOT a removal: it
            # is kept, and said so, rather than dropped from the answer.
            #
            # AND THE ATTESTATION GOES WITH IT (review round 1, MINOR 2). The line
            # above says the tree KEPT; a marker still on disk would say it was
            # pruned — and the marker is keyed to the live RUN, so it covers every
            # later death of that same process: an unrelated crash an hour later
            # would be narrated by this act. Which artifact is wrong is not a close
            # call when the command's own report is the one the operator read.
            withdraw_involuntary_stops(attested, mechanism=MECHANISM_GENERATION_PRUNE)
            decisions.append(PruneDecision(path, False, _REMOVAL_FAILED_REASON))
    return PrunePlan(
        removed=tuple(removed),
        decisions=tuple(decisions),
        references_complete=references_complete,
        references_gaps=references_gaps,
    )


def install_prune_command(*, keep: int = DEFAULT_KEEP_GENERATIONS) -> int:
    """``lop install prune``: apply the retention policy, and say what it decided."""
    if not generations_dir().is_dir():
        print("no install generations on this machine — nothing to prune")
        return 0
    try:
        plan = prune_generations(
            keep=keep, referenced=referenced_install_roots(), actor=ACTOR_PRUNE
        )
    except UpdateError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    for line in prune_lines(plan):
        print(line)
    return 0


#: One label width for the whole ``lop install`` group (the CLI's house column
#: for blocks like this is 22, so labels are padded to 21 and the value starts at
#: 22; ``status`` was ragged within itself and ``prune`` matched nothing else —
#: design review D6).
_PRUNE_LABEL_WIDTH = 21


def _field(label: str, value: str) -> str:
    """``label`` in the group's column, ``value`` after it.

    A label as long as the column itself keeps its single separating space rather
    than running into its value, which is what the first cut of this did; nothing
    in the ``install`` group is that long now (design review round 2, D16 shortened
    ``a new lop would load:`` to ``next lop would load:`` so it fits).
    """
    if len(label) < _PRUNE_LABEL_WIDTH:
        return f"{label:<{_PRUNE_LABEL_WIDTH}}{value}"
    return f"{label} {value}"


def prune_lines(plan: PrunePlan) -> list[str]:
    """The lines a prune prints — one shape for every caller that renders them.

    SHARED RATHER THAN WRITTEN TWICE: the two front ends used to print the same
    event as two different sentences with two different identifiers — a bare
    ``pruned superseded generation <name>`` from the snapshot path and a
    timestamped ``INFO`` record naming an absolute path from the upgrade path,
    where it also landed ABOVE the lines that explained what had happened
    (design review D4).

    THE KEEPS ARE PRINTED TOO, with their reasons (D3). This is the one command
    whose entire job is a retention decision: naming only the removals left
    ``nothing to remove`` with three meanings, and made the one tree a live
    session was still running from invisible.
    """
    lines: list[str] = []
    if not plan.removed:
        # NO PARENTHETICAL. Round 1's text for this case was a short single line
        # that REPLACED the block; the implementation kept the block and added a
        # summary, which for four reasons became a 146-character run-on restating
        # the rows beneath it in a grammar they do not use (design review round 2,
        # D13). The rows answer "why" already.
        #
        # AND A FAILED REMOVAL IS NOT "NOTHING TO REMOVE" (Q2). Both reach
        # ``plan.removed == ()``, and the header claimed the benign one: it printed
        # ``nothing to remove`` while every row beneath it said the candidate could
        # not be removed and was still there — the summary contradicting the rows, on
        # the one command whose whole job is to report a retention decision.
        #
        # ``failed`` is the whole of the difference, and it is exact rather than
        # indicative: a candidate is either removed or reported as failed, so an
        # empty ``removed`` with no failure means nothing was ever attempted. Review
        # round 1 (R1-3) measured the third shape this must not over-claim: removals
        # attempted, decided, and a kept row beside them carrying its own unrelated
        # reason. The number is the row count, as it has always been — every row
        # states its own fate, and the header is not asked to summarise a
        # per-generation decision it cannot see.
        failed = any(decision.reason == _REMOVAL_FAILED_REASON for decision in plan.decisions)
        summary = f"{len(plan.decisions)}, " + (
            "none could be removed" if failed else "nothing to remove"
        )
        lines.append(_field("generations:", summary))
    else:
        lines.append(_field("generations:", str(len(plan.decisions))))
    for decision in plan.decisions:
        if decision.reason == "the pointer's target":
            label = "current:"
        else:
            label = "removed:" if decision.removed else "kept:"
        lines.append(_field(label, f"{decision.path.name}  ({decision.reason})"))
    return lines


def prune_notice_lines(plan: PrunePlan) -> list[str]:
    """What an UPGRADE prints about a prune: one line per removal, and no more.

    Separate from :func:`prune_lines` because the two audiences are different: an
    upgrade is reporting a side effect it had to perform, while ``lop install
    prune`` is answering a question about the retention decision, which needs the
    keeps and their reasons (design review D3/D4).

    ONE EXCEPTION, AND IT IS THE ONE THIS FUNCTION EXISTS FOR (review round 2,
    MAJOR 1): when the record read did not finish, this path removed nothing and
    printed nothing — forever, on every later ``lop update``, with the condition
    only visible to someone reading the debug log. "Nothing was reclaimed because
    a record could not be read" is not a removal, but it is exactly what an
    operator needs to be told by the path that is supposed to reclaim disk, so the
    incomplete read gets a line even though no generation does.

    THE LINE SAYS WHAT THE READ FOUND, not the worst case it could have been
    (review round 3, MINOR 3 and NIT 2). The reasons travel on the plan
    (:attr:`PrunePlan.references_gaps`) naming the namespace they come from, because
    the two shapes are different facts: a record that is there and will not parse is
    the operator's to clear, while a namespace that changed under the read is
    ordinary churn — a session starting or exiting between the listings — which
    clears itself, and calling that one "a record could not be read" is how a
    warning on a healthy machine teaches an operator to ignore it.
    """
    lines: list[str] = []
    if not plan.references_complete:
        why = "; ".join(plan.references_gaps) or (
            "a session or serve record could not be read, so every generation is kept "
            "until it is dealt with"
        )
        lines.append(f"no generations reclaimed: {why}")
    for decision in plan.decisions:
        if not decision.removed:
            continue
        if decision.reason == "superseded, unreferenced":
            lines.append(f"pruned superseded generation {decision.path.name}")
        else:
            # NOT "superseded": a marker-less tree never completed an install, and
            # calling crash debris a superseded build is the one claim in this
            # sentence an operator could act on wrongly (design review round 2,
            # D14). The wording is the prune command's own reason string.
            lines.append(f"pruned unfinished generation {decision.path.name} ({decision.reason})")
    return lines


def _print_prune_notice(plan: PrunePlan) -> None:
    """Print :func:`prune_notice_lines` — the CLI tails' ``on_prune`` reporter."""
    for line in prune_notice_lines(plan):
        print(line)


def install_migrate_command() -> int:
    """``lop install migrate``: adopt the generation layout for this machine.

    Idempotent by outcome rather than by check: a second run clones the tree the
    running ``lop`` imported from, which is now the first generation's own venv —
    a faithful copy of a copy, which is wasteful but harmless. The caller-facing
    guard is :func:`_is_generation_install`: once this process IS a generation,
    there is nothing to migrate, and saying so is better than growing a
    generation per invocation.

    REFUSES A SOURCE CHECKOUT, and that guard is load-bearing rather than
    tidy: the migration COPIES ``sys.prefix`` into the layout and flips the
    machine's pointer at the copy, so a developer running it from ``repo/.venv``
    would point the whole machine's ``lop`` at a copy of a worktree venv — the
    same accident :func:`_repair_refusal` exists to prevent for the supervised
    daemons, where a worktree venv repointed the operator's four live plists at
    itself. Only a durable installed tree has something worth adopting.
    """
    if not generation_layout_supported():
        # FIRST, before the idempotency check: the answer to "may this machine
        # adopt the layout" is the platform, and it does not become yes because
        # the tree happens to be installed.
        print(generation_layout_refusal(), file=sys.stderr)
        return 1
    if _is_generation_install():
        print(f"already using the generation layout: {process_install_root()}")
        # Printed WITH its target, like every other pointer line in the product:
        # the one question this block invites is which generation the machine is
        # on, and the answer was a second command away (design review D9).
        print(f"pointer: {pointer_path()} -> {current_generation() or '(unresolved)'}")
        return 0
    kind = install_kind()
    # EVERY REFUSAL ON THIS SURFACE GOES TO STDERR, which is what its siblings on
    # ``lop update`` already do and what round 1's remediation wrongly claimed of
    # this command: on stdout, `lop install migrate | tee log` files a refusal as
    # output and anything grepping stdout for success reads a failure as one
    # (design review round 2, D12). The success block below stays on stdout.
    if kind == InstallKind.EDITABLE:
        print(
            "refusing to migrate: this interpreter is a source checkout's venv, not an "
            "installed distribution, so the tree it imports from is one it is still "
            "being edited in. run `lop install migrate` from an installed `lop`.",
            file=sys.stderr,
        )
        return 1
    if kind == InstallKind.UNKNOWN:
        print(
            "refusing to migrate: this interpreter has no install this command can "
            "identify (no dist-info, no venv of its own), so there is no tree to copy",
            file=sys.stderr,
        )
        return 1
    from local_operator.i18n.keys import cli_update_daemons as _k
    from local_operator.i18n.text import tr

    _t = tr("cli.update_daemons")
    # BEFORE THE COPY, NOT AFTER IT: every generation after this one is built by
    # uv (``install_into_generation``), and a pipx or pip install is the machine
    # that may not have it. Copying 136 MB and flipping the pointer first would
    # leave ``lop update`` unable to run from the very tree this command made.
    if kind in (InstallKind.PIPX, InstallKind.PIP) and shutil.which("uv") is None:
        print(_t(_k.migrate_needs_uv()), file=sys.stderr)
        return 1
    try:
        generation = clone_into_generation()
    except UpdateError as exc:
        print(f"could not migrate: {exc}", file=sys.stderr)
        return 1
    print(f"copied {Path(sys.prefix)} into {generation}")
    print(f"pointer {pointer_path()} -> {generation}")
    print(f"the previous install is untouched at {Path(sys.prefix)}")
    if kind in (InstallKind.PIPX, InstallKind.PIP):
        # THE ONE HABIT THIS COMMAND BREAKS: the old installer still works, but it
        # now upgrades the untouched legacy tree, not the ``lop`` on PATH.
        installer = "`pipx upgrade`" if kind is InstallKind.PIPX else "`pip install -U`"
        print(_t(_k.migrate_next_update(installer=installer)))
        print(_t(_k.migrate_next_services()))
    return 0


@dataclass(frozen=True)
class SnapshotSource:
    """Where a ``--from-snapshot`` build came from, and how to name it.

    ``path`` is a directory uv can install from. ``commit``/``ref``/``version``
    are what the ``.lop-source`` marker records; all three may be empty (a
    hand-passed directory that is not a git repository and has no readable
    ``pyproject.toml``), which the marker answers with the bare
    :data:`SNAPSHOT_SOURCE_TOKEN`. ``temporary`` marks a directory THIS module
    extracted and must therefore remove.
    """

    path: Path
    commit: str = ""
    ref: str = ""
    version: str = ""
    temporary: bool = False

    @property
    def label(self) -> str:
        """How this build is named to a person: the ref, else the commit, else the path."""
        return self.ref or self.commit or str(self.path)

    @property
    def install_label(self) -> str:
        """What ``--from-snapshot`` says it is INSTALLING (design review D8).

        ``label`` alone is the branch name for the directory shape, and a branch
        name is a claim about the source rather than about the bytes: a directory
        is installed AS IT STANDS — uncommitted work included — while a ref is
        archived from ``HEAD``, so the two are different builds of one version.
        Naming the branch in both cases told the operator nothing about which of
        the two they were about to get.
        """
        if not self.temporary:
            return str(self.path)
        return f"{self.label} @ {self.commit[:7]}" if self.commit else self.label

    @property
    def install_shape(self) -> str:
        """The other half of that sentence: which SHAPE of source this is."""
        if not self.temporary:
            return "working tree as it stands"
        return "archived from the repository"


def _git(repo: Path, *args: str) -> str:
    """One ``git`` query against ``repo``; ``""`` on any failure.

    Total by design: every caller is recording provenance for a label, and a
    missing git binary or a directory that is not a repository must cost a
    blank field rather than the install.
    """
    import subprocess

    try:
        completed = subprocess.run(
            ["git", "-C", str(repo), *args],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return ""
    if completed.returncode != 0:
        return ""
    return completed.stdout.strip()


def _project_version(root: Path) -> str:
    """The ``version`` in ``root``'s ``pyproject.toml``, or ``""``.

    Not only marker decoration any more: ``_snapshot_command`` passes this value
    as the ``version=`` of :func:`install_into_generation`, where it arms the
    refusal guard that checks the built tree's own dist-info against it
    (2026-09-26) — and it still labels the marker. The generation's REAL version
    is read from the installed distribution metadata (``disk_build``), which uv
    writes from the same tree a moment later.
    """
    try:
        import tomllib

        with (root / "pyproject.toml").open("rb") as handle:
            return str(tomllib.load(handle)["project"]["version"])
    except Exception:  # noqa: BLE001 — provenance for a label may never raise
        return ""


def resolve_snapshot(value: str) -> SnapshotSource:
    """Resolve ``--from-snapshot``'s argument to a directory uv can install.

    Two accepted shapes, and the distinction is what the caller has to hand:

    * **a directory** — installed as it stands. This is the shape a caller that
      prepares its own tree (a bundle build, a patch set, a CI artifact) needs,
      and the reason this command does not insist on a git ref;
    * **a git ref** — archived out of the repository the command runs in. The
      caller keeps its working tree (including uncommitted work) out of the
      build by construction, and the commit is recorded, so two builds of one
      unchanged version stay distinguishable — which is the whole job of the
      ref half of the marker.

    Raises :class:`UpdateError` with something a person can act on: a ref that
    does not resolve, a repository that is not there, or an archive with no
    ``pyproject.toml`` in it are all "this is not a tree I can install" rather
    than a traceback.
    """
    candidate = Path(value).expanduser()
    if candidate.is_dir():
        resolved = candidate.resolve()
        commit = _git(resolved, "rev-parse", "HEAD")
        return SnapshotSource(
            path=resolved,
            commit=commit,
            ref=_git(resolved, "rev-parse", "--abbrev-ref", "HEAD") if commit else "",
            version=_project_version(resolved),
        )
    repo = Path.cwd()
    commit = _git(repo, "rev-parse", "--verify", f"{value}^{{commit}}")
    if not commit:
        raise UpdateError(
            f"{value!r} is neither a directory nor a git ref in {repo} "
            "— pass a path to a source tree, or a ref of the repository you are in"
        )
    import io
    import tarfile

    archive = _git_bytes(repo, "archive", "--format=tar", commit)
    if archive is None:
        raise UpdateError(f"could not archive {value!r} from {repo}")
    target = Path(tempfile.mkdtemp(prefix="lop-snapshot-"))
    try:
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            # ``filter="data"`` refuses absolute paths and links on extraction.
            # The bytes come from our own ``git archive``, so this is about the
            # documented default changing under us in 3.14 rather than about a
            # hostile tarball — a future interpreter rejects them by default and
            # the explicit filter keeps the behaviour identical either way.
            tar.extractall(target, filter="data")
    except (OSError, tarfile.TarError) as exc:
        _remove_tree(target)
        raise UpdateError(f"could not unpack {value!r}: {exc}") from exc
    if not (target / "pyproject.toml").is_file():
        _remove_tree(target)
        raise UpdateError(f"the archive of {value!r} has no pyproject.toml")
    return SnapshotSource(
        path=target,
        commit=commit,
        ref=value,
        version=_project_version(target),
        temporary=True,
    )


def _git_bytes(repo: Path, *args: str) -> bytes | None:
    """``git``'s binary stdout, or ``None`` when it could not be read."""
    import subprocess

    try:
        completed = subprocess.run(
            ["git", "-C", str(repo), *args], check=False, capture_output=True
        )
    except OSError:
        return None
    return completed.stdout if completed.returncode == 0 else None


#: The plain release-tag form the release owner cuts (``gh release create
#: vX.Y.Z``). Every other tag is deliberately NOT release evidence — a beta
#: (``v0.4.0b1``), a salvage or scratch tag, or a future shape all fall through
#: to the source build, which is the conservative branch (see
#: :func:`classify_snapshot_install`).
_RELEASE_TAG_PATTERN = re.compile(r"^v(\d+\.\d+\.\d+)$")

#: Fallback rationale tokens for the ``--from-snapshot`` route classifier.
#: Short and stable because each is ALSO the ``.lop-source`` note: an auditor
#: who finds a source build where a release was expected can read WHY from the
#: marker alone, without the day's terminal output.
FALLBACK_UNRELEASED = "unreleased-ref"
FALLBACK_PLATFORM = "non-macos-host"
FALLBACK_WHEEL = "wheel-unavailable"


@dataclass(frozen=True)
class SnapshotRoute:
    """Where ``--from-snapshot`` should install from, and if not the wheel, why.

    ``install_from_wheel`` is the narrow YES: install ``version`` from PyPI
    through the PyPI path (:func:`install_into_generation` with ``source=None``),
    which brings the freshly signed ``lop-keyagent.app`` inside the wheel itself.
    Every other case is the source build the command always took, with ``reason``
    and ``detail`` recording why the published wheel was not used so the caller
    can print it and the marker can keep it. A source candidate carries over a
    verified ``lop-keyagent.app`` from an existing generation where one is
    available (see ``_ensure_source_keyagent``).

    The defaults ARE the conservative answer: a route built without evidence is
    a source build that claims nothing.
    """

    install_from_wheel: bool = False
    version: str = ""
    #: The wheel filename PyPI serves, so the announcement names the artifact a
    #: reader can independently check.
    artifact: str = ""
    #: One of the ``FALLBACK_*`` tokens, or ``""`` for a route that was never a
    #: wheel candidate (a directory snapshot).
    reason: str = ""
    #: A clause completing "building from source — ..." in the notice — the
    #: specific fact that stopped the wheel route, NAMING the ref (design
    #: review D4) so a branch never degrades to a bare commit SHA.
    detail: str = ""


def _snapshot_ref_at(snapshot: SnapshotSource) -> str:
    """``main @ c63efc1fe9e6`` — the ref the caller named, and where it resolved.

    Both halves earn their place in a warning: a branch moves, and a bare SHA
    cannot be read against the ref list. When the caller passed the commit
    itself (a raw SHA), the pair collapses to that one string rather than
    repeating it.
    """
    label = snapshot.label
    if not label or snapshot.commit.startswith(label):
        return label or snapshot.commit[:12]
    return f"{label} @ {snapshot.commit[:12]}"


def _wheel_unavailable_detail(snapshot: SnapshotSource, complaint: str) -> str:
    """One sentence for a wheel-unavailable fallback: ref first, complaint last.

    The version is stated ONCE — as part of the ref when the ref's own name
    carries it (``v0.62.39 @ 50111337…``), otherwise as a parenthetical for the
    branch that merely points at the release's commit — so the line cannot
    repeat itself the way "release X … version X" did (design review D7).
    """
    claim = _snapshot_ref_at(snapshot)
    if snapshot.version not in snapshot.label:
        claim = f"{claim} (release {snapshot.version})"
    return f"{claim} is release-tagged, but {complaint}"


def classify_snapshot_install(
    snapshot: SnapshotSource,
    *,
    repo: Path | None = None,
) -> SnapshotRoute:
    """Decide whether a resolved snapshot can install a PUBLISHED wheel instead.

    THE PROBLEM THIS SOLVES, stated once: ``--from-snapshot`` builds the tree it
    was handed, and a generation built from a git ref does not contain its own
    ``lop-keyagent.app`` — the signed bundle is only produced by the release
    pipeline inside the macOS universal2 wheel. A ref that IS a published release
    with a live PyPI wheel can install that wheel directly. Everything else keeps
    the source build, which since ``_ensure_source_keyagent`` carries over a
    verified bundle from an existing local generation (and refuses on hosts with
    a usable ``secure-enclave`` anchor if none can be carried, rather than
    promoting a generation whose Touch ID signing is dead).

    THE WHEEL-ROUTE RULE is still positive proof on every axis: only a ref that
    is exactly a published release whose signed wheel PyPI actually serves takes
    the wheel route, because that route promises the wheel's OWN freshly signed
    bundle, not a carried one:

    1. the snapshot must be the ARCHIVED-REF shape (``temporary``): a directory
       is installed AS IT STANDS by contract, so its HEAD matching a tag
       vouches for bytes that were not the ones installed;
    2. the host must be macOS — the key agent is a Developer-ID-signed app for
       the data-protection keychain and exists nowhere else, so off macOS the
       wheel buys nothing this route exists for;
    3. the resolved commit must carry a plain ``vX.Y.Z`` release tag whose
       version equals the tree's own ``pyproject`` version — a commit merely
       reachable from a release (``main`` the day after) is not one;
    4. PyPI must actually serve that version with a non-yanked macOS universal2
       wheel. The repo can know a tag PyPI never got — v0.62.39's signing job
       died and the release never reached the index — so both sources have to
       agree before this route is taken.

    Every check answers NO when it cannot be made (no git, no tags fetched,
    PyPI unreachable): an unreleased commit mis-tagged as released would ship
    someone else's bytes behind a promise of presence, and this function may
    not gamble on the difference.
    """
    if not snapshot.temporary:
        # Not a fallback: a prepared directory is installed as it stands, which
        # is that shape's whole contract, so no reason is recorded.
        return SnapshotRoute()
    if not _HOST_IS_MACOS:
        return SnapshotRoute(reason=FALLBACK_PLATFORM, detail="this host is not macOS")
    if not snapshot.commit or not snapshot.version:
        # resolve_snapshot's ref branch always records both; anything else is a
        # hand-built SnapshotSource or an unreadable pyproject — no evidence,
        # so no wheel.
        return SnapshotRoute(
            reason=FALLBACK_UNRELEASED,
            detail="the snapshot carries no commit or version to check against a release",
        )
    tags = _release_versions_at(repo if repo is not None else Path.cwd(), snapshot.commit)
    if tags != {snapshot.version}:
        # The detail NAMES the ref and LISTS what was found: "a tag at the
        # commit names a different version" and "no tag at all" are different
        # conditions the reader has to be able to tell apart, and a bare
        # 12-char SHA is not the name anyone typed (design review D4).
        ref_at = _snapshot_ref_at(snapshot)
        if tags:
            found = ", ".join(sorted(tags))
            detail = f"{ref_at} is tagged {found}, not version {snapshot.version}"
        else:
            detail = f"no release tag points at {ref_at}"
        return SnapshotRoute(reason=FALLBACK_UNRELEASED, detail=detail)
    document, complaint = _pypi_release_document(snapshot.version)
    if document is None:
        return SnapshotRoute(
            reason=FALLBACK_WHEEL,
            version=snapshot.version,
            detail=_wheel_unavailable_detail(snapshot, complaint),
        )
    artifact = _macos_universal2_wheel(document, snapshot.version)
    if not artifact:
        complaint = (
            "its macOS universal2 wheel is yanked on PyPI"
            if _macos_universal2_wheel_is_yanked(document, snapshot.version)
            else "PyPI serves no macOS universal2 wheel for it"
        )
        return SnapshotRoute(
            reason=FALLBACK_WHEEL,
            version=snapshot.version,
            detail=_wheel_unavailable_detail(snapshot, complaint),
        )
    return SnapshotRoute(install_from_wheel=True, version=snapshot.version, artifact=artifact)


def _release_versions_at(repo: Path, commit: str) -> set[str]:
    """Every plain release version whose tag points EXACTLY at ``commit``.

    ``git tag --points-at``, never ``git describe``: describe answers
    ``v0.65.1-12-gabc1234`` for an unreleased commit twelve steps past a
    release, which is precisely the mis-tag this classifier exists to refuse.
    Total like every other ``_git`` caller: a repository without the tag
    fetched answers the empty set, and the empty set is "not released" for
    routing purposes — fail toward source, and the marker says why.
    """
    listed = _git(repo, "tag", "--points-at", commit)
    versions: set[str] = set()
    for line in listed.splitlines():
        match = _RELEASE_TAG_PATTERN.fullmatch(line.strip())
        if match is not None:
            versions.add(match.group(1))
    return versions


def _pypi_release_document(
    version: str, *, client: Any | None = None
) -> tuple[dict[str, Any] | None, str]:
    """PyPI's per-version document, as ``(document, why-not)``.

    Exactly one of the pair is non-empty. The complaint is the clause the
    caller splices into the fallback notice after ``but``, so it says WHAT
    could not be confirmed — "not published", "unreachable" and "the answer
    did not match" are different facts about different parties, and a reader
    has to be able to tell them apart (design review D7/D8).

    httpx is imported here rather than at module scope for the same reason
    :func:`_fetch_pypi_version` imports it there: the updater sits on ``lop``'s
    startup path and must not pay for the HTTP stack unless a ref-snapshot is
    actually being classified.
    """
    import httpx

    url = PYPI_VERSION_JSON_URL.format(version=version)
    try:
        if client is None:
            response = httpx.get(url, timeout=_FETCH_TIMEOUT_S)
        else:
            response = client.get(url, timeout=_FETCH_TIMEOUT_S)
        if response.status_code == 404:
            return None, "PyPI does not serve it"
        response.raise_for_status()
        document = response.json()
    except Exception:  # noqa: BLE001 — any failure is "not confirmed"
        return None, "PyPI could not be reached to check it"
    info = document.get("info") if isinstance(document, dict) else None
    if not isinstance(info, dict) or info.get("version") != version:
        return None, "PyPI's answer did not match the release"
    return document, ""


def _is_macos_universal2_wheel(entry: dict[str, Any], version: str) -> bool:
    """Whether one PyPI file entry is a macOS universal2 wheel of ``version``.

    One predicate, two readers (:func:`_macos_universal2_wheel` and
    :func:`_macos_universal2_wheel_is_yanked`), because the NAME rule is the
    whole definition of "the artifact the key agent can ride in" and a second
    copy of it is how the two answers drift.
    """
    if entry.get("packagetype") != "bdist_wheel":
        return False
    name = str(entry.get("filename") or "")
    return (
        name.startswith(f"local_operator-{version}-") and "macosx" in name and "universal2" in name
    )


def _macos_universal2_wheel(document: dict[str, Any], version: str) -> str:
    """The version's macOS universal2 wheel filename, or ``""``.

    The ONE artifact the key agent can ride in, by construction:
    ``packaging/macos/make_macos_wheel.py`` retags the pure wheel to
    ``macosx_11_0_universal2`` and injects the signed bundle, and the release
    pipeline verifies the injected helper is present, executable and universal2
    before it publishes (publish.yml's ``keyagent-macos`` job). A yanked file
    is not evidence: the promise this route makes is presence, and PyPI keeps
    serving a yanked release.
    """
    info = document.get("info")
    if isinstance(info, dict) and info.get("yanked"):
        return ""
    files = document.get("urls")
    if not isinstance(files, list):
        return ""
    for entry in files:
        if not isinstance(entry, dict) or entry.get("yanked"):
            continue
        if _is_macos_universal2_wheel(entry, version):
            return str(entry.get("filename") or "")
    return ""


def _macos_universal2_wheel_is_yanked(document: dict[str, Any], version: str) -> bool:
    """Whether a matching macOS universal2 wheel exists but is withdrawn.

    Consulted only when :func:`_macos_universal2_wheel` found no LIVE wheel, so
    "one exists and it is yanked" is reported as that rather than as "there is
    none": yanking is how a broken release is retired, and the fallback detail
    exists so a reader can tell the two apart and follow up differently.
    """
    info = document.get("info")
    if isinstance(info, dict) and info.get("yanked"):
        return True
    files = document.get("urls")
    if not isinstance(files, list):
        return False
    return any(
        isinstance(entry, dict)
        and bool(entry.get("yanked"))
        and _is_macos_universal2_wheel(entry, version)
        for entry in files
    )


def snapshot_route_lines(snapshot: SnapshotSource, route: SnapshotRoute) -> tuple[str, ...]:
    """The lines ``--from-snapshot`` prints for this route, in order.

    ONE owner for both directions, so the wheel announcement and the fallback
    marker cannot drift apart. The wheel lines promise the wheel's own key agent
    only where the confirmation above proved that exact artefact can be delivered
    — the macOS universal2 wheel, on macOS. A source fallback names the route and
    the reason and never promises presence is guaranteed: source builds omit a
    bundle of their own, so only a verified carried copy from an existing
    generation preserves it (and without one, Secure Enclave hosts refuse the
    promotion). The platform case does not talk about a missing thing to repair:
    off macOS the key agent is not a capability this platform has.

    Channel discipline is deliberate, and visible at the call site: the wheel
    lines are ordinary progress under the command's own prefix (stdout), while
    every fallback line leads with ``warning:`` and belongs on stderr — this is
    warning output, and it must not read like the routine ``lop-update:``
    progress printed beside it.
    """
    if route.install_from_wheel:
        return (
            f"lop-update: {snapshot.label} matches published release {route.version}; "
            "installing the published macOS wheel instead of building this tree",
            f"lop-update: wheel: {route.artifact} — carries the macOS key agent "
            "(lop-keyagent.app)",
        )
    if not route.reason:
        return ()
    if route.reason == FALLBACK_PLATFORM:
        head = (
            "warning: building from source — this host is not macOS; the "
            "key agent (lop-keyagent.app) exists only on macOS"
        )
    else:
        head = f"warning: building from source — {route.detail}"
    if route.reason == FALLBACK_PLATFORM:
        tail = "warning: the macOS key agent is not available on this platform"
    else:
        tail = (
            "warning: this source build has no key agent of its own; a verified "
            "lop-keyagent.app is carried from an existing generation, or Secure "
            "Enclave hosts refuse the install if none is available"
        )
    return (head, tail)


#: The ``.lop-source`` note a DELIBERATE downgrade records (the
#: ``--allow-downgrade`` override). A note token rather than a format change:
#: the marker's annotation slot is the one place an auditor later reads WHY a
#: generation exists, and a rollback that was asked for must be distinguishable
#: there from the silent one this gate refuses. Sits beside the ``FALLBACK_*``
#: tokens as the second writer of that slot.
DOWNGRADE_NOTE = "downgrade-allowed"


@dataclass(frozen=True)
class SnapshotDowngrade:
    """Whether a ``--from-snapshot`` target would move the install BACKWARDS.

    ``installed`` is the version of the install a flip would REPLACE, read
    through the pointer (:func:`disk_build` — "the build a fresh ``lop`` would
    load") rather than from this process: the flip is fleet-wide, ``current``
    is what every new session and every daemon restart loads, and a command
    that happened to run from another generation must not be able to roll the
    pointer's install back past its own. ``target`` is the snapshot's own
    version (the tree's ``pyproject.toml``, for both the ref and directory
    shapes). Both sides must PARSE before this can answer yes.

    ``allowed`` records that the caller passed the deliberate override; the
    caller still refuses when it is False, and when it is True it warns loudly
    and the marker records :data:`DOWNGRADE_NOTE`.
    """

    installed: str = ""
    target: str = ""
    allowed: bool = False

    @property
    def is_downgrade(self) -> bool:
        """Both sides were readable, and the target is strictly older."""
        return bool(self.installed and self.target)


def classify_snapshot_downgrade(
    snapshot: SnapshotSource, *, allow_downgrade: bool = False
) -> SnapshotDowngrade:
    """Classify ``snapshot`` against the install the pointer names.

    THE INCIDENT THIS EXISTS FOR (2026-10-10): ``lop-update v0.68.23`` under a
    0.68.24 install built generation ``20261010T153510Z-0.68.23``, flipped
    ``current`` onto it, and moved the serve process and every daemon down. No
    version-order check sat anywhere on the snapshot path: the one version
    guard in the install (:func:`install_into_generation` step 2) is an
    EQUALITY check, and :func:`is_behind` was wired only into the PyPI path's
    :func:`check_latest`, which by construction only ever installs NEWER
    versions — so an explicit older tag, the innocent-looking explicit-tag
    install this command documents as supported, went straight through.

    UNPARSEABLE SIDES DO NOT REFUSE, borrowing :func:`is_behind`'s rule: this
    module can only order the ``X.Y.Z`` spelling it ships, and a refusal it
    cannot defend must not block an install the caller asked for. The same
    goes for an unreadable install side (``disk_build`` answers None for an
    editable checkout, an absent pointer, or a tree carrying no distribution):
    no evidence of an ordering, no refusal.

    ``allow_downgrade`` is recorded in ``allowed`` rather than short-circuiting
    the comparison, so the caller can still warn loudly and the marker can
    still record the deliberate rollback.
    """
    target = parse_version(snapshot.version)
    if target is None:
        return SnapshotDowngrade()
    stamp = disk_build()
    installed = stamp.version if stamp is not None else ""
    parsed = parse_version(installed)
    if parsed is None or target >= parsed:
        return SnapshotDowngrade()
    return SnapshotDowngrade(installed=installed, target=snapshot.version, allowed=allow_downgrade)


def snapshot_downgrade_lines(downgrade: SnapshotDowngrade, *, value: str) -> tuple[str, ...]:
    """The refusal for a strictly older snapshot, or the deliberate warning.

    ONE owner for both sentences, the same discipline as
    :func:`snapshot_route_lines` for the wheel announcement and its fallback:
    the refusal names the installed version, the target version and the exact
    override command, and the warning names both versions plus what the marker
    will say, so the two cannot drift apart. Both belong on stderr — a refusal,
    and a warning about a state no reader should mistake for a normal upgrade.

    ``value`` is the ``--from-snapshot`` argument VERBATIM, because the remedy
    line must be a command the caller can re-run as-is from the repository the
    ref resolves in; a resolved label (a short SHA, say) would not resolve the
    same way for a branch or a directory.
    """
    if not downgrade.is_downgrade:
        return ()
    if downgrade.allowed:
        return (
            "warning: downgrading on purpose — "
            f"current install {downgrade.installed}, snapshot {downgrade.target}; "
            "the install marker will record downgrade-allowed",
        )
    return (
        "refusing to install an older build — "
        f"{downgrade.target} is older than this machine's current install "
        f"({downgrade.installed}); nothing was installed.",
        "  To downgrade deliberately, re-run from the repository: "
        f"`lop update --from-snapshot {value} --allow-downgrade`",
    )


def _human_bytes(total: int) -> str:
    """``136 MB``, for a number a person reads in a status block."""
    for unit, step in (("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10)):
        if total >= step:
            return f"{total / step:.0f} {unit}"
    return f"{total} B"


def _tree_size(root: Path) -> int:
    """Bytes under ``root``, best-effort.

    A ``stat`` walk rather than shelling out to ``du``: this runs inside
    ``lop install status``, and the number is the one that drives the decision the
    command is asked about — each generation is a whole venv that ``prune`` exists
    to reclaim (design review D10). Unreadable entries are skipped rather than
    raised: a status command must not fail on a tree it cannot fully read.
    """
    total = 0
    for directory, _dirs, files in os.walk(root, onerror=lambda _error: None):
        for name in files:
            try:
                total += os.lstat(os.path.join(directory, name)).st_size
            except OSError:  # pragma: no cover — vanished mid-walk
                continue
    return total


def install_status_command() -> int:
    """``lop install status``: the layout, and what a new ``lop`` would load.

    The one surface that separates "the build this process loaded" from "the
    build the pointer names". Every label in the product describes the former;
    on a mixed-generation machine they disagree, and this is where that is
    legible without reading symlinks by hand.

    THE EMPTY STATE EXPLAINS ITSELF (design review D7): ``(unresolved)``,
    ``(unknown)`` and a header with nothing under it read as three separate
    failures rather than as the one fact they are — this machine has not adopted
    the layout — and the command that fixes it was not named.
    """
    observation = install_transaction.status(stable_root())
    print(_field("stable root:", observation["root"]))
    owners = observation["os_owners"]
    lock_state = (
        "unknown (OS inspection unavailable)"
        if owners is None
        else ("held by OS pid " + ", ".join(str(pid) for pid in owners) if owners else "not held")
    )
    print(_field("install transaction:", lock_state))
    metadata = observation["metadata"]
    if metadata:
        identity = observation["metadata_alive"]
        label = (
            "live identity"
            if identity is True
            else "stale identity" if identity is False else "unconfirmed identity"
        )
        print(
            _field(
                "last lock record:",
                f"pid {metadata.get('pid', '?')}, {label}, "
                f"{metadata.get('operation', 'unknown operation')} "
                "(metadata, not lock ownership)",
            )
        )
        print(
            _field(
                "recorded birth:",
                f"{metadata.get('birth_scheme') or 'unknown'}:"
                f"{metadata.get('birth_token') or 'unknown'}",
            )
        )
    pointer = pointer_path()
    generation = current_generation()
    if generation is None:
        # TWO STATES, not one (review round 6, R6-2): "no layout at all" and "a
        # pointer that resolves to nothing" printed identically — including while
        # the very next line listed the generations that DO exist. Both are
        # reachable (a hand-deleted pointer; the migration's undo used to produce
        # the dangling one), and the surface whose whole job is to make the pointer
        # legible is the one place that must not blur them. The layout question is
        # answered by the LAYOUT, not by the pointer: the D7 sentence is for a
        # machine that has none.
        if is_link(pointer):
            print(_field("pointer:", f"{pointer} -> (unresolved)"))
        elif generations_dir().is_dir() and any(generations_dir().iterdir()):
            print(_field("pointer:", f"{pointer} -> (absent)"))
        else:
            print(_field("pointer:", "(no generation layout on this machine)"))
    else:
        print(_field("pointer:", f"{pointer} -> {generation}"))
    print(_field("this process:", process_install_root()))
    root = current_install_root()
    fresh = _stamp_at(root) if root is not None else None
    if fresh is None:
        # WHICH KIND OF UNKNOWN (D18). With no pointer to resolve, the old sentence
        # is the fact. With the pointer resolving to a tree the LAYOUT cannot read an
        # install out of, it is false: the rows a few lines below mark that same tree
        # ``<- current``, so the reader is told both that the pointer names nothing and
        # that it names that tree, with no way to tell which line is lying.
        #
        # AND IT NAMES THE INSTALL ROOT, which is what is missing: a generation whose
        # ``tools/local-operator`` was never completed has a tree, a ``.lop-source``
        # and a row of its own, and what it has not got is an install for ``lop`` to
        # load — said about the root so the line cannot be read as "this tree is empty".
        detail = (
            "nothing resolves behind the pointer"
            if generation is None
            else f"no install root under {generation.name}"
        )
        print(_field("next lop would load:", f"(unknown — {detail})"))
    else:
        print(_field("next lop would load:", fresh.label()))
    generations = (
        sorted(path for path in generations_dir().iterdir() if path.is_dir())
        if generations_dir().is_dir()
        else []
    )
    if not generations:
        print(_field("generations:", "none"))
        print("run `lop install migrate` from an installed `lop` to adopt the layout")
        return 0
    total = sum(_tree_size(path) for path in generations)
    print(f"generations ({len(generations)}, {_human_bytes(total)}):")
    for path in generations:
        marker = "  <- current" if generation is not None and path.name == generation.name else ""
        print(f"  {path.name}{marker}")
        attempt = install_transaction.read_record(path / install_transaction.ATTEMPT_NAME)
        if attempt:
            alive = install_transaction.attempt_alive(attempt)
            identity = "live" if alive is True else "dead" if alive is False else "unconfirmed"
            print(
                f"    candidate {attempt.get('mode', '?')} {attempt.get('target', '?')}: "
                f"writer pid {attempt.get('pid', '?')} ({identity} identity, not lock ownership)"
            )
            print(
                f"    writer birth: {attempt.get('birth_scheme') or 'unknown'}:"
                f"{attempt.get('birth_token') or 'unknown'}"
            )
    for held in referenced_install_roots():
        # Indented under the list deliberately: the label column above is for
        # this command's own fields, and a record-named tree is a property of one
        # of the generations rather than a fifth field (design review D6).
        #
        # Named by GENERATION ID, the vocabulary of the lines above it (design
        # review round 2, D17). A record names the venv (``<gen>/tools/
        # local-operator``), so the id is two levels up; the absolute path stays the
        # fallback for a record whose root is not under this layout.
        root = Path(held)
        nested = root.parent.parent
        named = nested.name if nested.parent == generations_dir() else str(held)
        print(f"  held by a live session: {named}")
    return 0


def _running_in_generation_layout() -> bool:
    """Return True when this interpreter's ``sys.prefix`` lives inside the generation layout."""
    prefix = Path(sys.prefix)
    if generation_containing(prefix) is not None:
        return True
    try:
        resolved = prefix.resolve()
    except OSError:
        resolved = prefix
    if generation_containing(resolved) is not None:
        return True
    pointer = pointer_path()
    return prefix == pointer or pointer in prefix.parents


def _target_install_root_for_check() -> tuple[Path | None, str | None]:
    """Return ``(install_root, problem)`` for ``lop install check`` / ``repair``.

    Only resolves the generation ``current`` pointer when this process itself
    runs from the generation layout (or when the ``LOP_INSTALL_ROOT`` test
    override is explicitly set). Non-generation installs (``pip``, ``pipx``,
    unmigrated ``uv tool`` venvs, editable ``.venv``) always check their own
    ``sys.prefix`` so an unrelated ``~/.local/share/lop/current`` cannot mask
    or hijack their health check or repair.
    """
    override = os.environ.get("LOP_INSTALL_ROOT", "")
    if override:
        return Path(override), None
    if not _running_in_generation_layout():
        return Path(sys.prefix), None
    root = current_install_root()
    if root is not None:
        return root, None
    pointer = pointer_path()
    has_generations = generations_dir().is_dir() and any(generations_dir().iterdir())
    if is_link(pointer):
        return None, f"current pointer {pointer} is dangling"
    if has_generations:
        return None, f"current pointer {pointer} is missing"
    return Path(sys.prefix), None


def _server_health_line(report: Any) -> str:
    """Extract a concise ``server /health:`` value from an ``InstallHealthReport``."""
    for item in getattr(report, "checks", ()) or ():
        text = str(item)
        if text.startswith("server /health:"):
            return text.split(":", 1)[1].strip()
    runtime_error = str(getattr(report, "runtime_error", "") or "").strip()
    if runtime_error:
        return f"failed ({runtime_error})"
    return "skipped"


def _print_health_report(report: Any) -> None:
    """Render an ``InstallHealthReport`` in the ``lop install`` field layout."""
    print(_field("status:", "healthy" if report.ok else "unhealthy"))
    print(_field("install root:", str(report.install_root)))
    print(_field("version:", report.version or "(unknown)"))
    dep_issues = tuple(report.dependency_issues)
    if dep_issues:
        print(_field("dependencies:", f"{len(dep_issues)} issue(s)"))
        for issue in dep_issues:
            print(f"  - {issue}")
    else:
        print(_field("dependencies:", "ok"))
    print(_field("server /health:", _server_health_line(report)))
    if report.runtime_error:
        print(_field("runtime error:", report.runtime_error))


def install_check_command() -> int:
    """``lop install check``: verify dependency consistency and server ``/health``."""
    from local_operator import install_health

    target_root, pointer_problem = _target_install_root_for_check()
    if target_root is None:
        print(_field("status:", "unhealthy"))
        print(_field("pointer:", pointer_problem or "unresolved"))
        print("run `lop install rollback` or `lop install repair` to restore a working runtime")
        return 1
    report = install_health.verify_install_root(target_root)
    _print_health_report(report)
    if report.ok:
        return 0
    if (
        _running_in_generation_layout() or os.environ.get("LOP_INSTALL_ROOT")
    ) and generations_dir().is_dir():
        print("run `lop install repair` or `lop install rollback` to restore a working runtime")
    else:
        print("run `lop install repair` to reinstall dependencies cleanly")
    return 1


def _validate_rollback_target_name(name: str) -> Path:
    """Validate an explicit generation name; refuse traversal or unfinished attempts."""
    if (
        not name
        or name in (".", "..")
        or "/" in name
        or "\\" in name
        or (os.altsep and os.altsep in name)
        or Path(name).name != name
    ):
        raise UpdateError(
            f"invalid generation name {name!r}: must be a directory name directly under "
            f"{generations_dir()}"
        )
    gen_dir = generations_dir().resolve()
    candidate = generations_dir() / name
    if is_link(candidate):
        raise UpdateError(f"refusing symlink generation {name!r}")
    if not candidate.is_dir():
        raise UpdateError(f"generation {name!r} does not exist under {generations_dir()}")
    if candidate.resolve().parent != gen_dir:
        raise UpdateError(f"generation {name!r} escapes {generations_dir()}")
    if (candidate / install_transaction.ATTEMPT_NAME).exists():
        raise UpdateError(
            f"generation {name!r} is an unfinished install attempt and cannot be rolled back to"
        )
    return candidate


def _select_healthy_rollback_generation(explicit: str | None = None) -> tuple[Path, Any]:
    """Find a verified-healthy rollback target generation, or raise ``UpdateError``."""
    from local_operator import install_health

    current = current_generation()
    current_resolved = current.resolve() if current is not None else None
    if explicit is not None:
        candidate = _validate_rollback_target_name(explicit)
        if current_resolved is not None and candidate.resolve() == current_resolved:
            raise UpdateError(f"generation {candidate.name} is already current")
        install_root = _generation_install_root(candidate)
        report = install_health.verify_install_root(install_root)
        if not report.ok:
            raise UpdateError(
                f"refusing rollback to unhealthy generation {candidate.name}: "
                f"{_format_health_failure(report)}"
            )
        return candidate, report

    if not generations_dir().is_dir():
        raise UpdateError("no install generations on this machine")
    candidates = sorted(
        (entry for entry in generations_dir().iterdir() if entry.is_dir() and not is_link(entry)),
        key=lambda path: path.name,
        reverse=True,
    )
    skipped_unfinished = 0
    skipped_unhealthy = 0
    for candidate in candidates:
        if current_resolved is not None and candidate.resolve() == current_resolved:
            continue
        if (candidate / install_transaction.ATTEMPT_NAME).exists():
            skipped_unfinished += 1
            continue
        install_root = _generation_install_root(candidate)
        if not install_root.is_dir():
            skipped_unhealthy += 1
            continue
        report = install_health.verify_install_root(install_root)
        if report.ok:
            return candidate, report
        skipped_unhealthy += 1

    reasons: list[str] = []
    if skipped_unhealthy:
        reasons.append(f"{skipped_unhealthy} unhealthy")
    if skipped_unfinished:
        reasons.append(f"{skipped_unfinished} unfinished")
    suffix = f" (skipped {', '.join(reasons)})" if reasons else ""
    raise UpdateError(f"no healthy previous generation found to roll back to{suffix}")


def _rollback_to_healthy_generation(
    *,
    explicit: str | None = None,
    operation: str = "rollback generation",
) -> tuple[Path | None, str, Path, Any]:
    """Atomically switch ``current`` to a verified-healthy generation under lock.

    Probes candidate generations OUTSIDE ``install.lock`` so slow subprocess
    health checks (each with its own stall window and ceiling) cannot starve other install
    transactions, then acquires the lock and re-verifies structural validity
    and baseline ``current`` before flipping. Never deletes any generation.
    Returns ``(old_generation, old_version, target_generation,
    target_health_report)``.
    """
    baseline_current = current_generation()
    baseline_resolved = baseline_current.resolve() if baseline_current is not None else None
    target, report = _select_healthy_rollback_generation(explicit=explicit)

    with install_transaction.transaction(stable_root(), operation=operation):
        old = current_generation()
        old_resolved = old.resolve() if old is not None else None
        if old_resolved != baseline_resolved:
            raise UpdateError(
                "current generation changed while probing rollback candidates; "
                "retry `lop install rollback`"
            )
        gen_dir = generations_dir().resolve()
        if is_link(target) or not target.is_dir():
            raise UpdateError(
                f"rollback target {target.name} is no longer available; "
                "retry `lop install rollback`"
            )
        if target.resolve().parent != gen_dir:
            raise UpdateError(f"generation {target.name!r} escapes {generations_dir()}")
        if (target / install_transaction.ATTEMPT_NAME).exists():
            raise UpdateError(
                f"rollback target {target.name} is an unfinished install attempt; "
                "retry `lop install rollback`"
            )
        if not _generation_install_root(target).is_dir():
            raise UpdateError(
                f"rollback target {target.name} install tree disappeared concurrently; "
                "retry `lop install rollback`"
            )
        if old_resolved is not None and target.resolve() == old_resolved:
            raise UpdateError(f"generation {target.name} is already current")

        old_version = generation_version(old)
        try:
            flip_pointer(target)
        except OSError as exc:
            raise UpdateError(f"could not point current at {target.name}: {exc}") from exc
        _written, not_written = write_stable_launchers(target)
        if not_written:
            logger.warning(
                "could not write %s; that launcher still names the previous layout",
                ", ".join(str(path) for path in not_written),
            )
        ensure_daemon_image(target)
        return old, old_version, target, report


def _rollback_windows_uv_tool(*, generation: str | None, services: bool) -> int:
    """``lop install rollback`` for a Windows uv-tool install.

    There is no generation layout off POSIX: the previous version is the tree the last
    accepted update moved aside, and rolling back is putting that tree back under the
    same lock an update takes, then letting :func:`windows_install.restore_previous`
    verify it before the record is dropped.
    """
    from local_operator import windows_install

    if generation is not None:
        print(
            "this Windows install has no generations to choose from — `lop install rollback` "
            "restores the version the last update replaced, in place",
            file=sys.stderr,
        )
        return 1
    root = Path(sys.prefix)
    try:
        with install_transaction.transaction(stable_root(), operation="rollback install"):
            _admit_install()
            previous = installed_version() or "unknown"
            restored = windows_install.restore_previous(root, stable_root=stable_root())
    except (UpdateError, install_transaction.InstallTransactionError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if restored is None:
        print(
            "no previous version to restore on this machine — `lop install rollback` needs "
            "an accepted `lop update` that kept one",
            file=sys.stderr,
        )
        return 1
    print(_field("status:", "rolled back"))
    print(_field("previous:", previous))
    print(_field("restored:", restored))
    if services:
        _run_services_tail(services=True)
    return 0


def install_rollback_command(*, generation: str | None = None, services: bool = True) -> int:
    """``lop install rollback [GENERATION]``: switch ``current`` to a healthy generation.

    On a Windows uv-tool install there are no generations: the same command restores
    the tree the last accepted `lop update` replaced, in place.
    """
    if procstate.is_windows() and install_kind() is InstallKind.UV_TOOL:
        return _rollback_windows_uv_tool(generation=generation, services=services)
    if not generation_layout_supported():
        print(generation_layout_refusal(), file=sys.stderr)
        return 1
    if not generations_dir().is_dir():
        print(
            "no install generations on this machine — rollback requires the generation layout",
            file=sys.stderr,
        )
        return 1
    try:
        old, old_version, target, report = _rollback_to_healthy_generation(
            explicit=generation,
            operation="rollback generation",
        )
    except (UpdateError, install_transaction.InstallTransactionError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    restored_version = report.version or generation_version(target) or "unknown"
    previous_label = f"{old.name} ({old_version or 'unknown'})" if old is not None else "(none)"
    print(_field("status:", "rolled back"))
    print(_field("previous:", previous_label))
    print(_field("restored:", f"{target.name} ({restored_version})"))
    print(_field("pointer:", f"{pointer_path()} -> {target}"))
    if services:
        _run_services_tail(services=True)
    return 0


def _repair_target_version() -> str:
    """Choose the PyPI version to rebuild cleanly for ``lop install repair``."""
    current = (
        (generation_version(current_generation()) or installed_version())
        if _running_in_generation_layout()
        else installed_version()
    )
    try:
        latest = _fetch_pypi_version()
    except Exception:  # noqa: BLE001 — offline/flaky PyPI falls back cleanly
        latest = None
    if latest and current:
        return latest if is_behind(current, latest) else current
    return latest or current


def install_repair_command(*, force: bool = False, services: bool = True) -> int:
    """``lop install repair``: rebuild a broken install or roll back to a healthy one."""
    from local_operator import install_health

    detected = install_kind()
    if detected is InstallKind.EDITABLE:
        print(
            "this interpreter is an editable repo checkout (.venv), not an installed "
            "distribution; rebuild it with:\n"
            '  uv pip install -e ".[all,dev]" --python .venv/bin/python',
            file=sys.stderr,
        )
        return 1
    if detected is InstallKind.UNKNOWN:
        print(unknown_refusal(), file=sys.stderr)
        return 1

    target_root, _pointer_problem = _target_install_root_for_check()
    if not force and target_root is not None:
        report = install_health.verify_install_root(target_root)
        if report.ok:
            _print_health_report(report)
            print("install is already healthy (pass --force to rebuild anyway)")
            return 0

    if detected is InstallKind.UV_TOOL and generation_layout_supported():
        target_version = _repair_target_version()
        try:
            promoted = install_into_generation(
                None,
                version=target_version,
                target_mode="exact" if target_version else "latest",
                fresh=True,
            )
        except UpdateError as rebuild_exc:
            print(f"fresh generation rebuild failed: {rebuild_exc}", file=sys.stderr)
            try:
                old, old_version, restored, report = _rollback_to_healthy_generation(
                    explicit=None,
                    operation="repair fallback rollback",
                )
            except UpdateError as rollback_exc:
                print(
                    f"automatic rollback also unavailable: {rollback_exc}",
                    file=sys.stderr,
                )
                return 1
            restored_version = report.version or generation_version(restored) or "unknown"
            previous_label = (
                f"{old.name} ({old_version or 'unknown'})" if old is not None else "(none)"
            )
            print(_field("status:", "rolled back (fresh rebuild failed)"))
            print(_field("previous:", previous_label))
            print(_field("restored:", f"{restored.name} ({restored_version})"))
            print(_field("pointer:", f"{pointer_path()} -> {restored}"))
            if services:
                _run_services_tail(services=True)
            return 0

        repaired_version = generation_version(promoted) or target_version or "unknown"
        print(_field("status:", "repaired"))
        print(_field("generation:", f"{promoted.name} ({repaired_version})"))
        print(_field("pointer:", f"{pointer_path()} -> {promoted}"))
        if services:
            _run_services_tail(services=True)
        return 0

    # In-place repair for pip, pipx, and non-generation uv-tool installs.
    # Mirror perform_upgrade's in-place safety contract: retain the install
    # transaction across the entire mutation, refuse busy fleets via
    # _admit_install(), stage doomed-runtime attestations before rewriting
    # site-packages, and withdraw them if repair fails.
    root = Path(sys.prefix)
    try:
        with install_transaction.transaction(stable_root(), operation="in-place repair"):
            _admit_install()
            attested = note_doomed_runtimes(
                root,
                mechanism=MECHANISM_IN_PLACE_INSTALL,
                actor=ACTOR_REPAIR,
            )
            try:
                report = _repair_in_place_tree(detected, root, target="")
            except BaseException:
                withdraw_involuntary_stops(attested, mechanism=MECHANISM_IN_PLACE_INSTALL)
                raise
    except (UpdateError, install_transaction.InstallTransactionError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(_field("status:", "repaired"))
    print(_field("install root:", str(root)))
    print(_field("version:", report.version or installed_version() or "(unknown)"))
    if services:
        _run_services_tail(services=True, installed=True)
    return 0


def _repair_in_place_tree(
    detected: InstallKind,
    root: Path,
    *,
    target: str,
    executable: str | None = None,
) -> Any:
    """Run eager no-cache rescue repair (plus pip ``--force-reinstall`` fallback) and verify."""
    _refuse_unsafe_windows_installer(detected)
    if detected is InstallKind.UV_TOOL and procstate.is_windows():
        replace_running_windows_install(root, version=target)
        return _verify_in_place_install(root)
    rescue_argv, rescue_image = rescue_installer_invocation(
        detected,
        executable=executable,
        version=target if detected is InstallKind.UV_TOOL else "",
    )
    code = _run_installer(rescue_argv, executable=rescue_image)
    report = _verify_in_place_install(root) if code == 0 else None
    if code == 0 and report is not None and report.ok:
        return report

    if detected is InstallKind.PIP:
        logger.warning(
            "pip eager repair did not produce a healthy install; retrying once with "
            "--force-reinstall --no-cache-dir"
        )
        force_argv, force_image = rescue_installer_invocation(
            InstallKind.PIP,
            executable=executable,
            version="",
            force_reinstall=True,
        )
        code = _run_installer(force_argv, executable=force_image)
        report = _verify_in_place_install(root) if code == 0 else None
        if code == 0 and report is not None and report.ok:
            return report

    if code != 0:
        raise UpdateError(f"installer exited {code}; run `lop install repair` to retry")
    assert report is not None
    raise UpdateError(
        f"install health verification failed after repair ({_format_health_failure(report)})"
    )


def installer_invocation(
    kind: InstallKind,
    *,
    executable: str | None = None,
    version: str = "",
) -> tuple[list[str], str | None]:
    """``(argv, executable)`` for the installer of ``kind``.

    Returned as a PAIR because the two are not independent: ``executable`` is
    the image to run the argv with, or ``None`` when argv[0] already is the
    image. A caller that took the argv alone and passed no ``executable=`` would
    have POSIX ``execve`` the argv[0] string, and for the pip path that string is
    a label with spaces in it.

    UV, PIPX (and any future git/pipx-shaped installer) keep their own argv[0]
    and get ``None``: they are third-party binaries, they are named already, and
    replacing their argv[0] would both mislabel the row and lose the binary the
    user's PATH resolves.

    The PIP path is OURS, and it is the EDR profile the operator has already
    been bitten by: an interpreter named ``python3.x`` performing a network
    install from a process the user did not start. Its argv[0] is therefore the
    role label and its image is the interpreter — the same pairing
    ``secrets/client.py`` uses for the broker. ``executable=`` is honoured for
    the argv-only case the pip kind had before, so a caller pinning an
    interpreter still pins it.

    ``version`` is the version the caller RESOLVED and announced (a fresh PyPI
    check, or a snapshot's own ``pyproject.toml``); it reaches only the uv kind
    today, as the ``==`` pin in the branch below, and is empty-able on purpose:
    a caller with no resolved version keeps the invocation it always had.
    """
    if kind is InstallKind.UV_TOOL:
        # Re-install with --force rather than `uv tool upgrade`:
        # `uv tool upgrade` fails when installed from a temporary git snapshot
        # (the build directory no longer exists) or when installed with an exact
        # version pin (`specifier = "==..."` in uv-receipt.toml causes "Nothing to upgrade").
        # `uv tool install --force local-operator` always fetches and replaces with
        # the latest PyPI distribution regardless of previous installation receipt.
        #
        # AND PIN THE RESOLVED VERSION, WITH --refresh-package (2026-09-26).
        # Unpinned, "latest" is resolved by uv from ITS cache of the simple
        # index — a different read from the fresh PyPI JSON check that named the
        # version being announced. PyPI serves that index with ``Cache-Control:
        # max-age=600, public``, so for up to ten minutes after a release the
        # two reads can disagree: measured that day, the check fetched 0.63.3
        # 2.5 minutes after publication, ``uv tool install --force
        # local-operator`` resolved 0.63.2 from its cached index, and the update
        # printed "installed 0.63.3" with exit 0 over a 0.63.2 tree. The
        # ``local-operator==<version>`` pin makes uv install EXACTLY the version
        # the check resolved, or fail loudly; ``--refresh-package
        # local-operator`` revalidates that one package's cached index metadata
        # so the pin resolves against the live index instead of a stale copy.
        # No version to pin — keep the unpinned invitation.
        if version:
            return [
                "uv",
                "tool",
                "install",
                "--force",
                "--refresh-package",
                "local-operator",
                f"local-operator=={version}",
            ], None
        return ["uv", "tool", "install", "--force", "local-operator"], None
    if kind is InstallKind.PIPX:
        if version:
            return ["pipx", "install", "--force", f"{DISTRIBUTION_NAME}=={version}"], None
        return ["pipx", "upgrade", "local-operator"], None
    if kind is InstallKind.PIP:
        from local_operator import procname

        argv0, image = procname.spawn_identity(procname.LABEL_INSTALL)
        spec = f"{DISTRIBUTION_NAME}=={version}" if version else DISTRIBUTION_NAME
        return [argv0, "-m", "pip", "install", "-U", spec], executable or image
    raise UpdateError(f"no installer for {kind.value}")


def rescue_installer_invocation(
    kind: InstallKind,
    *,
    executable: str | None = None,
    version: str = "",
    force_reinstall: bool = False,
) -> tuple[list[str], str | None]:
    """``(argv, executable)`` for a full-refresh rescue/repair pass.

    Deliberately separate from :func:`installer_invocation` so normal cached
    upgrades stay fast and existing argv contract tests remain untouched, while
    failing or unhealthy installs can force fresh transitive dependency
    resolution (bypassing ``pip``'s ``only-if-needed`` upgrade strategy and
    ``uv``'s stale resolver cache).
    """
    if kind is InstallKind.UV_TOOL:
        spec = f"{DISTRIBUTION_NAME}=={version}" if version else DISTRIBUTION_NAME
        return [
            "uv",
            "tool",
            "install",
            "--force",
            "--reinstall",
            "--refresh",
            "--no-cache",
            spec,
        ], None
    if kind is InstallKind.PIPX:
        if version:
            return ["pipx", "install", "--force", f"{DISTRIBUTION_NAME}=={version}"], None
        return ["pipx", "reinstall", DISTRIBUTION_NAME], None
    if kind is InstallKind.PIP:
        from local_operator import procname

        argv0, image = procname.spawn_identity(procname.LABEL_INSTALL)
        spec = f"{DISTRIBUTION_NAME}=={version}" if version else DISTRIBUTION_NAME
        argv = [
            argv0,
            "-m",
            "pip",
            "install",
            "--upgrade",
            "--upgrade-strategy",
            "eager",
            "--no-cache-dir",
        ]
        if force_reinstall:
            argv.append("--force-reinstall")
        argv.append(spec)
        return argv, executable or image
    raise UpdateError(f"no rescue installer for {kind.value}")


def installer_argv(
    kind: InstallKind,
    *,
    executable: str | None = None,
    version: str = "",
) -> list[str]:
    """The installer's argv alone, for callers that only print or compare it.

    Spawning callers use :func:`installer_invocation`: printing an argv is a
    legitimate use of the list on its own, running one is not, because the pip
    path's argv[0] is a label and needs the interpreter beside it.

    ``version`` is forwarded to :func:`installer_invocation`; the uv kind turns
    a resolved version into the 2026-09-26 ``==`` pin.
    """
    return installer_invocation(kind, executable=executable, version=version)[0]


def installer_label(kind: InstallKind) -> str:
    if kind is InstallKind.UV_TOOL:
        return "uv tool"
    if kind is InstallKind.PIPX:
        return "pipx"
    if kind is InstallKind.PIP:
        return "pip"
    return kind.value


def editable_refusal() -> str:
    return (
        "this interpreter is the repo .venv, not an installed distribution. "
        "update the global runtime with lop-update after the change is merged."
    )


def tui_editable_refusal() -> str:
    """Same refusal as :func:`editable_refusal`, worded for the person in the TUI.

    The CLI line names ``.venv`` and ``lop-update`` because that is the
    contributor path. ``/update`` is typed by someone sitting in the app;
    they need to know this is the checkout, not the installed ``lop``.
    """
    return "this is the repo checkout, not the installed lop — run lop-update after merge"


def tui_installer_failure(kind: InstallKind) -> str:
    """User-facing next step after a non-zero installer, keyed by install kind."""
    if kind is InstallKind.PIPX:
        hint = "pipx upgrade local-operator"
    elif kind is InstallKind.PIP:
        hint = "python -m pip install -U local-operator"
    else:
        hint = "uv tool install --force local-operator"
    return f"upgrade failed; try `{hint}` in a shell"


def unknown_refusal(
    *,
    prefix: str | None = None,
    executable: str | None = None,
) -> str:
    return (
        "cannot tell how this install was launched\n"
        f"  sys.prefix: {prefix or sys.prefix}\n"
        f"  sys.executable: {executable or sys.executable}\n"
        "supported upgrades:\n"
        "  uv tool install --force local-operator\n"
        "  pipx upgrade local-operator\n"
        "  python -m pip install -U local-operator"
    )


def git_snapshot_notice() -> str:
    return "this runtime was built from git; " "lop update will replace it with the PyPI wheel"


def _refuse_unsafe_windows_installer(kind: InstallKind) -> None:
    """pip and pipx cannot replace a running lop on Windows and have no way back.

    Measured on windows-latest: pip stopped at the open ``lop.exe`` partway through and
    left no importable package behind. The uv route is the one with a rollback.
    """
    if not procstate.is_windows() or kind is InstallKind.UV_TOOL:
        return
    command = "pipx upgrade local-operator"
    if kind is InstallKind.PIP:
        command = f'& "{sys.executable}" -m pip install -U local-operator'
    raise UpdateError(
        f"on Windows lop cannot update a {kind.value} install while it is running, so "
        "nothing was changed. Close every lop window and background service, then run "
        f"this in PowerShell:\n  {command}"
    )


def replace_running_windows_install(root: Path, *, version: str, quiet: bool = False) -> None:
    """The in-place uv-tool install on Windows; raises unless ``root`` ends up working.

    A plain ``uv tool install --force`` cannot replace the environment it was started
    from there and breaks it trying: see :mod:`local_operator.windows_install`. Every
    in-place uv route has to come through here on Windows, so the lock and the busy
    check are taken here too and not left to each of them.

    ``quiet`` is for callers that own the screen or have none: uv's words are kept back
    and end up in the error instead.
    """
    from local_operator import windows_install

    said: list[str] = []

    def check(environment: Path) -> str:
        report = _verify_in_place_install(environment)
        return "" if report.ok else _format_health_failure(report)

    def install(argv: list[str], env: dict[str, str]) -> int:
        return install_transaction.run_installer(
            argv, env=env, on_output=said.append if quiet else None, candidate=False
        )

    try:
        with install_transaction.transaction(stable_root(), operation="replace running install"):
            _admit_install()
            windows_install.replace_running_install(
                root,
                version=version,
                stable_root=stable_root(),
                attempts=[
                    installer_invocation(InstallKind.UV_TOOL, version=version)[0],
                    rescue_installer_invocation(InstallKind.UV_TOOL, version=version)[0],
                ],
                install=install,
                check=check,
                admit=_admit_install,
            )
    except UpdateError as exc:
        tail = " ".join("".join(said[-1:]).split())[-600:]
        if not tail:
            raise
        raise UpdateError(f"{exc}\nInstaller output: {tail}") from exc


def _run_installer(argv: list[str], *, executable: str | None = None) -> int:
    # stderr/stdout pass through: the installer is what the user is watching.
    # ``executable`` is what makes a labelled argv[0] runnable at all — without
    # it POSIX would try to exec the label itself (see ``installer_invocation``).
    return install_transaction.run_installer(argv, executable=executable)


def _note_capacity_after_promotion(promoted: Path) -> None:
    """Record capacity pressure on the promoted candidate's own operation, or nothing.

    A RECORD, not a deletion, run by :func:`reclaim_after_promotion` AFTER the
    automatic prune, so it reports only pressure the prune could not relieve: it
    measures count and free space, and crossing a threshold writes
    the durable ``handoff.capacity`` sub-map (``note_capacity``) so a controller
    that can consult the fleet has the request. The candidate's own operation is the
    right record — ``operation_for_generation`` ties recovery to THIS candidate, not
    to a latest timestamp a concurrent newer operation could own.

    Silent when the candidate has no operation (an in-place platform that never
    started one) and silent when there is no pressure: a note that fired on every
    ordinary install would be noise, and only the crossing is actionable.
    """
    from local_operator import capacity_recovery, install_transaction

    measurement = capacity_recovery.measure_capacity(root=stable_root())
    if not measurement.over:
        return
    operation = install_transaction.operation_for_generation(Path(promoted))
    if operation is None:
        return
    install_transaction.note_capacity(
        stable_root(),
        operation.identifier,
        state="requested",
        threshold=measurement.threshold,
        cohort=(),
    )


#: The registry keys :func:`auto_prune_policy` reads (``settings_io`` rows
#: ``update.auto_prune`` / ``update.keep_generations``, section ``updates``).
#: Spelled once so the reader and the tests cannot drift from the registry path.
AUTO_PRUNE_PATH: tuple[str, str] = ("update", "auto_prune")
KEEP_GENERATIONS_PATH: tuple[str, str] = ("update", "keep_generations")


@dataclass(frozen=True)
class AutoPrunePolicy:
    """What the two ``update.*`` retention settings say, read fresh from config."""

    enabled: bool
    keep: int


def auto_prune_policy(config_root: Path | None = None) -> AutoPrunePolicy | None:
    """``update.auto_prune`` and ``update.keep_generations``, or ``None`` if unreadable.

    READ LIVE, per update, straight off ``config.yml`` (:func:`read_config_values`,
    the no-side-effect reader) — an update is a fresh decision, and the registry
    section says edits apply to the next update.

    EVERY DOUBT LEANS TOWARD KEEPING TREES, because only one direction of a wrong
    answer here is recoverable:

    * an unreadable/torn ``config.yml`` returns ``None`` and the caller prunes
      nothing this time — the operator may have switched this off, and a read
      that did not finish cannot say they did not;
    * a non-boolean ``auto_prune`` (a hand-edited ``"no"``) reads as OFF, not as
      the default, with a warning naming the value: the registry refuses such a
      value on write, so only a hand edit produces it, and a hand edit of this key
      is someone trying to stop it;
    * an ``update`` block that is not a mapping, or a ``keep_generations`` that is
      not a non-negative integer (a float, a string, a negative, a ``bool`` —
      ``True`` is an ``int``), returns ``None`` with a warning: the prune is
      SKIPPED, never run at the default 2. Falling back would delete with a margin
      the operator did not choose — someone who typed ``keep_generations: "10"``
      meant to keep more, not fewer (review round 1, R1).
    """
    from local_operator.config import read_config_values
    from local_operator.paths import config_dir

    values = read_config_values(config_dir() if config_root is None else config_root)
    if values is None:
        return None
    block = values.get(AUTO_PRUNE_PATH[0])
    if block is None:
        section: Mapping[str, Any] = {}
    elif isinstance(block, Mapping):
        section = block
    else:
        logger.warning(
            "config.yml 'update' is %s, not a mapping; skipping the automatic prune",
            type(block).__name__,
        )
        return None
    # An explicit ``null`` is UNSET (a reset or a bare ``key:`` line), not a bad
    # value: it reads the default exactly as a missing key does.
    raw_enabled = section.get(AUTO_PRUNE_PATH[1])
    if raw_enabled is None:
        raw_enabled = DEFAULT_AUTO_PRUNE_GENERATIONS
    if not isinstance(raw_enabled, bool):
        # N2: said out loud, because "off" is not what the value looks like it says.
        logger.warning("update.auto_prune is %r, not true/false; treating it as off", raw_enabled)
    enabled = raw_enabled if isinstance(raw_enabled, bool) else False
    raw_keep = section.get(KEEP_GENERATIONS_PATH[1])
    if raw_keep is None:
        raw_keep = DEFAULT_KEEP_GENERATIONS
    if not isinstance(raw_keep, int) or isinstance(raw_keep, bool) or raw_keep < 0:
        logger.warning(
            "update.keep_generations is %r, not a non-negative integer; "
            "skipping the automatic prune",
            raw_keep,
        )
        return None
    return AutoPrunePolicy(enabled=enabled, keep=raw_keep)


def auto_prune_after_promotion(
    promoted: Path | None, *, previous: Path | None = None
) -> PrunePlan | None:
    """Apply ``lop install prune``'s retention policy after a promotion; ``None`` if skipped.

    WHY THIS EXISTS (operator decision, 2026-11-16). Automatic collection had been
    frozen at every promotion tail (a589a3f27) on the argument that a record census
    is not a lifetime-pin proof, and :mod:`local_operator.capacity_recovery` was
    meant to be the other half. Its controller never got a production caller: the
    tail only RECORDED a ``handoff.capacity`` request nobody consumed, and node2
    reached 113 generations (~8.6 GB, reclaimed by one manual ``lop install prune
    --keep 2``). The operator chose: prune automatically, with the same policy as
    the command.

    THE SAME PATH, NOT A SECOND ONE. This calls :func:`prune_generations` exactly
    as :func:`install_prune_command` does (same ``referenced_install_roots()``
    census, ``keep`` from ``update.keep_generations``), so every protection is
    shared rather than re-implemented:

    * the pointer's target (the build just promoted) and the tree THIS process
      runs from (:func:`_running_generation` — the updater still imports from the
      generation it replaced) are never candidates;
    * any generation a live, persisted, reaped-sidecar or boot record names is
      kept, and each removal candidate gets a FRESH census that vetoes it;
    * an incomplete census keeps every candidate, an unresolvable pointer keeps
      everything, and an unmarked tree younger than the partial TTL is kept as an
      install in flight;
    * ``keep`` newest unreferenced generations survive as the margin for a
      runtime with no record yet;
    * ``previous`` — the build ``current`` named BEFORE this run's flip, captured
      by the caller — is kept too, whatever ``keep`` says (review round 1, R2).
      Anything launched just before the flip started from it and may not have
      published a record yet; the running-tree rule covers only THIS process,
      and a mesh relay or desktop updater can run from an older tree than the
      one the pointer named. It is added to the census as one more named root,
      so the protection is ``prune_generations``' own record rule, not a new one.

    THE LIFETIME-PIN CAVEAT IS NOT CLOSED, IT IS BOUNDED: a process no supported
    namespace describes is not protected by the census, which is why the keep
    margin exists and why anything the census cannot prove dead is retained. That
    residual is accepted by the operator decision above, against the certainty of
    disk exhaustion with no collection at all.

    NOTHING IS KILLED OR MOVED. The capacity controller's cohort-move half
    (:func:`capacity_recovery.run_capacity_recovery`) stays out of this path; a
    generation still in use is simply kept.

    SKIPPED, returning ``None``: no promoted path; ``update.auto_prune`` off; a
    config that could not be read; no generations directory; or a pointer that no
    longer names ``promoted`` (a concurrent actor flipped it — that actor's own
    tail decides, and pruning on a pointer this run does not own is the guess the
    rest of this module refuses to make). Exceptions propagate; the caller
    (:func:`reclaim_after_promotion`) is what keeps them from failing an update.
    """
    if promoted is None:
        return None
    policy = auto_prune_policy()
    if policy is None:
        # The reader already warned with the specific reason (unreadable file,
        # non-mapping block or invalid keep); this line names the consequence.
        logger.warning("keeping every install generation this time")
        return None
    if not policy.enabled:
        return None
    if not generations_dir().is_dir():
        return None
    current = current_generation()
    if current is None or _real(current) != _real(Path(promoted)):
        logger.info("install pointer no longer names %s; skipping the automatic prune", promoted)
        return None
    census = referenced_install_roots()
    if previous is not None:
        census = _with_named_generation(census, Path(previous))
    return prune_generations(keep=policy.keep, referenced=census, actor=ACTOR_UPGRADE)


def _with_named_generation(
    census: Iterable[str | Path] | ReferencedTrees, generation: Path
) -> ReferencedTrees:
    """``census`` plus ``generation``'s venv as one more named root.

    The venv (``<gen>/tools/<dist>``) is the shape a record carries and the shape
    ``prune_generations`` normalises two levels up, so the added root is kept by
    the existing record rule. ``complete``/``gaps`` are carried over unchanged —
    adding a protection must never turn an incomplete read into a complete one.
    """
    extra = generation / "tools" / DISTRIBUTION_NAME
    if isinstance(census, ReferencedTrees):
        return ReferencedTrees(
            roots=(*census.roots, extra), complete=census.complete, gaps=census.gaps
        )
    return ReferencedTrees(roots=(*(Path(root) for root in census), extra))


def previous_generation_for_reclaim() -> Path | None:
    """The generation ``current`` names now, read BEFORE a flip; ``None`` on doubt.

    Callers capture this before installing and hand it to
    :func:`reclaim_after_promotion` so the build being replaced survives the
    post-promotion prune (R2). A read that fails returns ``None``: the prune
    then relies on its other protections, and a failed READ must not fail an
    update that has not started yet. No ``try`` here: :func:`current_generation`
    already answers ``None`` for an unreadable pointer (it catches the
    ``OSError`` from ``os.readlink``, and ``is_dir`` does not raise), so a
    handler around it could never run (review round 2, R2-N1).
    """
    return current_generation()


def reclaim_after_promotion(
    promoted: Path | None,
    *,
    previous: Path | None = None,
    on_prune: Callable[["PrunePlan"], None] | None = None,
) -> PrunePlan | None:
    """The one post-promotion disk step every update tail runs; never raises.

    Two halves, in this order: the automatic prune
    (:func:`auto_prune_after_promotion`), then the capacity note
    (:func:`_note_capacity_after_promotion`) measured AFTER it, so a request is
    recorded only for pressure the prune could not relieve (everything left is
    referenced or inside the keep margin).

    BEST-EFFORT BY CONTRACT: the build is already current when this runs, so a
    failure here (a busy install lock, an unreadable tree, a reporter that
    raised) is logged and the update still succeeds. ``on_prune`` receives the
    plan so the front end prints removals on its own surface
    (:func:`prune_notice_lines`); it is not called when the pass was skipped.
    ``previous`` is the pre-flip ``current`` (:func:`previous_generation_for_reclaim`),
    kept by the prune whatever the keep margin says.
    """
    plan: PrunePlan | None = None
    try:
        plan = auto_prune_after_promotion(promoted, previous=previous)
    except Exception:  # noqa: BLE001 — a reclaim never fails an install
        logger.warning(
            "automatic generation prune failed; the update itself succeeded", exc_info=True
        )
    if plan is not None and on_prune is not None:
        try:
            on_prune(plan)
        except Exception:  # noqa: BLE001 — reporting a prune never fails an install
            logger.warning("could not report the automatic prune", exc_info=True)
    if promoted is not None:
        try:
            _note_capacity_after_promotion(promoted)
        except Exception:  # noqa: BLE001 — a capacity note never fails an install
            logger.warning("could not record capacity pressure", exc_info=True)
    return plan


def upgrade_runs_in_generation(kind: InstallKind) -> bool:
    """Will :func:`perform_upgrade` land this install in a NEW generation?

    The one answer to "can this upgrade interrupt a running session?", stated
    once so the router and the copy that reassures about it cannot disagree.
    True only for a uv-tool install on a platform that can host the generation
    layout: the build lands in a tree no running runtime imports from and the
    handover is a pointer flip. Every other kind that upgrades at all (pip,
    pipx, uv-tool off POSIX) rewrites site-packages IN PLACE under the running
    fleet, so a front end must not tell the reader their sessions are safe
    there (review M1 on the update-notice change, 2026-11-03).
    """
    return kind is InstallKind.UV_TOOL and generation_layout_supported()


def perform_upgrade(
    *,
    target: str,
    kind: InstallKind | None = None,
    run: Callable[[list[str]], int] | None = None,
    prefix: str | Path | None = None,
    executable: str | None = None,
    source: str | Path | None = None,
    commit: str = "",
    ref: str = "",
    on_prune: Callable[["PrunePlan"], None] | None = None,
    on_promoted: Callable[[Path], None] | None = None,
    team_signing_prompt: bool = False,
    quiet: bool = False,
    reclaim: bool = True,
    publication: PublicationEvidence | None = None,
    target_mode: Literal["latest", "exact"] = "latest",
    note: str = "",
) -> str:
    """Run the detected installer. Returns ``target`` (this process cannot re-read it).

    The new wheel is not imported into this interpreter; callers print
    ``target`` rather than asking :func:`installed_version` again.

    THE uv-tool LAYOUT INSTALLS INTO A NEW GENERATION. That branch routes through
    :func:`install_into_generation`, which is what makes an upgrade safe to run
    while ~24 runtimes are importing from the install: the tree they hold is not
    the tree that changes, and the handover is a pointer flip
    (:func:`flip_pointer`). Both front ends share this function — ``lop update``
    and the TUI's ``/update`` — so both get the generation path from one place.

    pip and pipx KEEP TODAY'S BEHAVIOUR, deliberately and with a documented
    consequence: neither has a directory layout this module can make atomic, so
    they still rewrite site-packages in place under the running fleet. There is
    no generation story for them to route through, and inventing one here would
    be a second installer's worth of work in a change that exists to stop a
    known, measured failure. ``lop-update`` and the wheel path are the ones the
    host actually uses.

    ``run`` IS THE OBSERVER SEAM AND IT DOUBLES AS A SAFETY FENCE. A caller that
    substituted the installer has not produced a tree to point at, and flipping
    the host's ``current`` onto a directory an injected runner never filled would
    break every session on the machine — so the injected-runner shape keeps the
    old SHAPE (argv observed — for uv it carries the resolved-version pin and
    ``--refresh-package`` — exit status honoured, marker at ``prefix``) and
    never touches the pointer.

    Ordering is deliberate and load-bearing: the marker is written only after
    the installer has exited 0 and — on the generation path — the built tree's
    own metadata agrees with the announced version (see
    :func:`install_into_generation` step 2), because its mtime is the signal a
    runtime uses to decide the install has settled.
    """
    detected = kind if kind is not None else install_kind(prefix=prefix, executable=executable)
    if detected is InstallKind.EDITABLE:
        raise UpdateError(editable_refusal())
    if detected is InstallKind.UNKNOWN:
        raise UpdateError(
            unknown_refusal(prefix=str(prefix) if prefix else None, executable=executable)
        )
    if detected is InstallKind.UV_TOOL and run is None and not generation_layout_supported():
        # LOUD, not silent, and the fall-through below is the point: this machine
        # takes the in-place ``uv tool install --force`` it has always taken
        # instead of a generation layout it cannot finish. The in-place upgrade
        # rewrites the tree the running fleet imports from — the hazard the
        # generation layout was built to remove — but that is what this platform
        # has today, and a refusal here would leave `lop update` unusable where
        # the update itself works. The alternative is a launcher that needs no
        # symlink; until that exists this is a documented degradation rather
        # than a half-adopted layout (see :func:`generation_layout_supported`).
        # Not on screen: the update is about to run, and nothing here needs doing.
        logger.debug("not using the generation layout on this platform")
    if run is None and upgrade_runs_in_generation(detected):
        # ``target`` is the PyPI version just installed, and this path is always
        # a PyPI wheel unless the caller passed ``source`` (a git snapshot):
        # ``commit``/``ref`` describe that case, and leaving them empty is what
        # makes the marker say ``pypi <version>``.
        # Read BEFORE the flip: the build being replaced survives the prune (R2).
        previous = previous_generation_for_reclaim()
        install_kwargs: dict[str, Any] = {
            "version": target,
            "commit": commit,
            "ref": ref,
            "target_mode": target_mode,
            "team_signing_prompt": team_signing_prompt,
        }
        if note:
            install_kwargs["note"] = note
        if publication is not None:
            install_kwargs["publication"] = publication
        promoted = install_into_generation(source, **install_kwargs)
        if on_promoted is not None:
            on_promoted(promoted)
        # AUTOMATIC COLLECTION, THROUGH THE COMMAND'S OWN POLICY (2026-11-16).
        # This tail used to retain every previous tree (a589a3f27: a census is
        # not a lifetime-pin proof) and only RECORD capacity pressure for a
        # controller that never got a caller, so nothing reclaimed disk and a
        # fleet node reached 113 generations. Now it runs the same guarded
        # ``prune_generations`` as ``lop install prune``: current, the tree this
        # process runs from, every record-named root and the ``keep`` newest
        # unreferenced generations survive, and an incomplete census keeps
        # everything. ``update.auto_prune: false`` turns it off. The capacity
        # note still runs, after the prune, for pressure the prune could not
        # relieve. Best-effort: the build is already current, so nothing here
        # may fail the upgrade (see ``reclaim_after_promotion``).
        #
        # Callers that immediately roll over services (``_update_command_body``)
        # pass ``reclaim=False`` and run ``reclaim_after_promotion`` AFTER the
        # services stage so deleting a ~370 MB old generation never delays
        # ``lop serve`` handoff. Direct callers (such as TUI ``/update``) keep
        # ``reclaim=True``.
        if reclaim:
            reclaim_after_promotion(promoted, previous=previous, on_prune=on_prune)
        return target
    pin_version = target if (detected is InstallKind.UV_TOOL or target_mode == "exact") else ""
    argv, image = installer_invocation(
        detected,
        executable=executable,
        # uv takes the pin here too (2026-09-26, the stale-index incident): a
        # platform without the generation layout must not be the one place
        # where uv installs a different version than the fresh check resolved.
        # On exact-target updates (`--target-version`), pip and pipx also pin
        # `==<target>` so an explicit version request never substitutes latest.
        version=pin_version,
    )
    if run is not None:
        # The injected runner sees the argv alone: it is a seam for tests and for
        # callers that observe the installer, not a way to spawn anything.
        #
        # IT IS ALSO WHY NOTHING IS ATTESTED ON THIS BRANCH: an injected runner
        # does not rewrite any tree, so a marker written here would describe an act
        # that did not happen — the one shape of evidence worse than no evidence.
        code = run(argv)
    else:
        # Mutable legacy installers cannot prepare beside current; retain the
        # transaction across their whole write and refuse busy admission first.
        _refuse_unsafe_windows_installer(detected)
        with install_transaction.transaction(stable_root(), operation="legacy in-place upgrade"):
            _admit_install()
            # THE IN-PLACE INSTALL IS THE ONE HAZARD THIS FUNCTION STILL COMMITS, and
            # now it says so before it does it. pip and pipx have no generation layout
            # to install into, so the site-packages tree under the running fleet is
            # rewritten where it stands (see this function's docstring): the runtimes
            # importing from it die mid-turn and cannot record anything themselves,
            # which is why a measured install over a busy fleet took every session on
            # the machine down with no exit record (AGENTS.md, "Installing over a live
            # fleet", 2026-09-15 19:23). The attestation is staged immediately before
            # the installer runs, for the same reason the control ladder stages its own
            # marker before a signal: after the fact, the party that could say what
            # happened is the party that was killed.
            attested = note_doomed_runtimes(
                Path(prefix) if prefix is not None else Path(sys.prefix),
                mechanism=MECHANISM_IN_PLACE_INSTALL,
                actor=ACTOR_UPGRADE,
            )
            # AN ATTESTATION FOR AN ACT THAT DID NOT COMPLETE IS A FALSE NAME, and this
            # marker outlives the attempt: it is keyed to the live RUN, so it would
            # narrate any later death of these runtimes as this install's doing (review
            # round 1, MINOR 2). Both failure shapes withdraw, because in both the
            # caller reports a failed upgrade and the evidence has to agree with the
            # report the operator read; the residual gap this leaves — an aborted
            # install can still have rewritten part of the tree — is stated in
            # ``withdraw_involuntary_stops``.
            try:
                root = Path(prefix) if prefix is not None else Path(sys.prefix)
                if detected is InstallKind.UV_TOOL and procstate.is_windows():
                    replace_running_windows_install(root, version=target, quiet=quiet)
                    code, health_report = 0, None  # it raised if either was bad
                else:
                    code = _run_installer(argv, executable=image)
                    health_report = _verify_in_place_install(root) if code == 0 else None
                if code != 0 or (health_report is not None and not health_report.ok):
                    logger.warning(
                        "in-place upgrade failed or produced an unhealthy install; "
                        "retrying once with rescue invocation"
                    )
                    rescue_argv, rescue_image = rescue_installer_invocation(
                        detected,
                        executable=executable,
                        version=pin_version,
                    )
                    code = _run_installer(rescue_argv, executable=rescue_image)
                    health_report = _verify_in_place_install(root) if code == 0 else None
                    if detected is InstallKind.PIP and (
                        code != 0 or (health_report is not None and not health_report.ok)
                    ):
                        logger.warning(
                            "pip eager rescue did not resolve dependency issues; retrying "
                            "once with --force-reinstall --no-cache-dir"
                        )
                        force_argv, force_image = rescue_installer_invocation(
                            InstallKind.PIP,
                            executable=executable,
                            version=pin_version,
                            force_reinstall=True,
                        )
                        code = _run_installer(force_argv, executable=force_image)
                        health_report = _verify_in_place_install(root) if code == 0 else None
            except BaseException:
                withdraw_involuntary_stops(attested, mechanism=MECHANISM_IN_PLACE_INSTALL)
                raise
            if code != 0 or (health_report is not None and not health_report.ok):
                withdraw_involuntary_stops(attested, mechanism=MECHANISM_IN_PLACE_INSTALL)
                if code == 0 and health_report is not None and not health_report.ok:
                    raise UpdateError(
                        "upgrade finished but install health verification failed "
                        f"({_format_health_failure(health_report)}); "
                        "run `lop install repair` to recover"
                    )
            if code == 0 and target_mode == "exact":
                # Fail closed on exact-version requests: only verify after a
                # successful installer exit so a non-zero exit keeps its own
                # `installer exited <code>` error and single stop-withdrawal.
                found = _distribution_at(root)
                found_version = (
                    found.version if found is not None else "no local-operator distribution"
                )
                if found_version != target:
                    withdraw_involuntary_stops(attested, mechanism=MECHANISM_IN_PLACE_INSTALL)
                    raise UpdateError(
                        f"installer installed {found_version}, not the requested {target}; "
                        "run `lop install repair` to recover"
                    )
    if code != 0:
        raise UpdateError(f"installer exited {code}")

    # Only the uv-tool layout has a ``.lop-source`` root to record into, and
    # it is the layout ``lop-update`` shares. pipx and pip installs never had
    # a marker and gain nothing from one: they compare on version alone.
    #
    # Reached through the ``run`` seam and on Windows, which has no generations.
    # Elsewhere the real uv-tool upgrade was handled above, and there the marker is
    # written into the new generation before it becomes visible
    # (``install_into_generation`` step 2) rather than into a tree already in use.
    if detected is InstallKind.UV_TOOL:
        root = Path(prefix) if prefix is not None else Path(sys.prefix)
        marker_ok = (
            write_source_marker(root, version=target, note=note)
            if note
            else write_source_marker(root, version=target)
        )
        if not marker_ok:
            # Deliberately not fatal: the upgrade itself SUCCEEDED, and a
            # failed marker only costs accuracy in the labels. But without a
            # line here the host silently reverts to the pre-fix behaviour —
            # a marker naming the displaced build — with nothing to find
            # afterwards, so log it rather than discarding the result
            # (review round 1, R1-4).
            logger.warning(
                "Upgraded to %s but could not record it in %s/.lop-source; "
                "version labels will keep naming the previous build.",
                target,
                root,
            )
    return target


def _mobile_plist_path() -> Path:
    """Well-known LaunchAgent path. Isolated so tests can patch it.

    Same one-liner as ``install.plist_path`` / ``install.LABEL``
    (``com.local-operator.mobile.plist``). Duplicated on purpose:
    ``local_operator.mobile.install`` imports ``daemon`` (Starlette),
    and folding that into the updater would pull the web stack into
    every ``lop update`` and every TUI ``/update`` worker.
    """
    return Path.home() / "Library" / "LaunchAgents" / "com.local-operator.mobile.plist"


def _mobile_healthz_answers() -> bool:
    """True only when something already answers on the default port.

    Used solely to warn about an unsupervised ``lop mobile serve``. Do
    not SIGTERM that process: it is not ours to bounce.

    THE PROBE IS MACHINE-WIDE, NOT HOME-SCOPED, and that is deliberate rather
    than an oversight: the process it warns about is one a person started by hand
    in a terminal (``lop mobile serve``), which has no plist and no relationship
    to ``Path.home()`` — so narrowing it to "this HOME has a plist" would silence
    exactly the case the warning exists for. The consequence is recorded here
    because a QA run with an isolated ``HOME`` still sees it: this function can
    answer 200 for the operator's REAL daemon (QA round 2, Q4).
    ``_mobile_refresh``'s verdict for that answer is ``unsupervised``, which takes
    no action by design. A future change that ACTED on this answer would reach a
    daemon outside the caller's HOME, and would have to solve that first.
    """
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(_MOBILE_HEALTHZ, timeout=1.0) as response:
            return 200 <= int(response.status) < 300
    except (OSError, urllib.error.URLError, ValueError):
        return False


def _bounded_timeout(own_bound: float, deadline: float | None) -> float:
    """The subprocess bound a STAGE-DRIVEN refresh may use.

    ``deadline`` is a monotonic timestamp, or ``None`` for every caller that is
    not the concurrent stage — and ``None`` returns ``own_bound`` untouched, so
    a standalone caller's bound (the 60 s plist child, the 30 s mobile half)
    is exactly what it always was. The stage only ever SHORTENS the bound to
    what is left of the shared budget (:data:`_STAGE_DEADLINE_S`), which keeps
    the kill and its sentence on the unit's own, tested path — the bound-fires
    branch — rather than inventing a second way for a child to die.
    """
    if deadline is None:
        return own_bound
    remaining = deadline - time.monotonic()
    return max(min(own_bound, remaining), _MIN_STAGE_BOUND_S)


def _is_inside_app_bundle(executable: str | Path | None) -> bool:
    """True when ``executable`` lives inside a read-only macOS ``.app`` bundle.

    Bundled ``.app`` trees are code-signed / read-only, so children running
    from one must keep ``PYTHONPYCACHEPREFIX`` and ``PYTHONDONTWRITEBYTECODE``.
    Generation interpreters under ``~/.local/share/lop/generations/<id>`` are
    NOT inside a ``.app`` bundle and ship ~2,050 pre-compiled ``.pyc`` files
    that CPython ignores whenever ``PYTHONPYCACHEPREFIX`` is inherited from the
    desktop app.
    """
    if not executable:
        return False
    try:
        parts = Path(executable).resolve().parts
    except OSError:
        parts = Path(executable).parts
    return any(part.endswith(".app") for part in parts)


def _child_target_path(
    executable: str | Path | None = None, argv: Sequence[str] | None = None
) -> str | Path | None:
    """Resolve the child executable path: explicit ``executable``, else ``argv[0]``."""
    if executable:
        return executable
    if argv:
        return argv[0]
    return None


def _strip_bytecode_overrides(
    env: dict[str, str],
    *,
    executable: str | Path | None = None,
    argv: Sequence[str] | None = None,
) -> dict[str, str]:
    """Drop bytecode-redirect env vars for non-``.app`` generation children.

    Uses ``executable`` first (rung-1 branded spawns), then ``argv[0]`` (rung-2
    unbranded spawns where ``executable`` is ``None`` and ``argv[0]`` is the
    generation interpreter path), falling back to ``sys.executable`` only when
    neither is supplied. That way a ``.app`` parent launching a rung-2
    generation child still strips ``PYTHONPYCACHEPREFIX`` and
    ``PYTHONDONTWRITEBYTECODE``.
    """
    target = _child_target_path(executable, argv) or sys.executable
    if not _is_inside_app_bundle(target):
        env.pop("PYTHONPYCACHEPREFIX", None)
        env.pop("PYTHONDONTWRITEBYTECODE", None)
    return env


def _refresh_child_env(
    timeout: float,
    *,
    executable: str | Path | None = None,
    argv: Sequence[str] | None = None,
) -> dict[str, str]:
    """The refresh child's environment: this process's, plus its hand-off time.

    The child hands off :data:`_REFRESH_HANDOFF_MARGIN_S` before ``timeout`` (the
    bound this parent will kill it at), so a slow restart is reported "still
    restarting" by the child rather than killed mid-flight by this parent. Never
    earlier than now: a stage already out of budget asks for an immediate hand-off.

    Strips ``PYTHONPYCACHEPREFIX`` and ``PYTHONDONTWRITEBYTECODE`` whenever the
    child executable is not inside a read-only ``.app`` bundle so generation
    children immediately load their pre-compiled ``.pyc`` files instead of
    re-parsing Python from source under load.
    """
    handoff_at = time.time() + max(timeout - _REFRESH_HANDOFF_MARGIN_S, 0.0)
    env = {**os.environ, _REFRESH_HANDOFF_ENV: f"{handoff_at:.3f}"}
    # NEVER the worker role: a hand-run `lop update --refresh-daemons` bounces
    # mobile from INSIDE its services worker, and a nested child that inherited
    # the marker would run in-process and be killed at this parent's bound — the
    # very bug the hand-off fixes (PR #4004 review R1-5 / QA Q2). The nested child
    # is a refresh child in its own right and hands off under its own watchdog.
    env.pop(_REFRESH_ROLE_ENV, None)
    return _strip_bytecode_overrides(env, executable=executable, argv=argv)


def _refresh_runs_root() -> Path:
    """Where background refresh runs keep their logs and ``result.json``."""
    from local_operator.paths import config_dir

    return config_dir() / "update" / "refresh"


def _started_as_refresh_child() -> bool:
    """Whether THIS process was started as a refresh child (and so may hand off).

    Read from the interpreter's ORIGINAL argv rather than a parameter: the hand-off
    re-executes exactly that argv as the worker, so it must exist and name the
    refresh flag. A test calling ``update_command(refresh_daemons=True)`` runs
    under pytest's argv and therefore keeps the in-process body \u2014 it can never
    spawn a watchdog by accident.
    """
    orig = list(getattr(sys, "orig_argv", None) or sys.argv)
    return "--refresh-daemons" in orig or "--refresh-mobile" in orig


def _handoff_at() -> float:
    """The wall-clock instant this child must hand off by (see the env var)."""
    raw = os.environ.get(_REFRESH_HANDOFF_ENV, "")
    try:
        return float(raw)
    except ValueError:
        return time.time() + _REFRESH_HANDOFF_DEFAULT_S


def _run_stamp(at: float) -> str:
    """A run directory's start stamp: UTC to the microsecond, sortable as text.

    The run's ORDER is its name, never the directory's mtime: writing
    ``result.json`` bumps the mtime, so an older run finishing after a newer one
    started would read as the latest (PR #4004 review R1-3). UTC so a DST change
    cannot reorder runs; microseconds so two runs in one second still sort.
    """
    whole = time.strftime("%Y%m%dT%H%M%S", time.gmtime(at))
    return f"{whole}{int((at % 1) * 1_000_000):06d}Z"


def _refresh_runs(root: Path, unit: str) -> list[Path]:
    """``unit``'s run directories, oldest START first (see :func:`_run_stamp`)."""
    return sorted((p for p in root.glob(f"{unit}-*") if p.is_dir()), key=lambda p: p.name)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _pid_alive(pid: int) -> bool:
    """Whether the watchdog ``pid`` still runs; doubt answers True.

    The shared :func:`local_operator.procstate.pid_alive`, never a bare
    ``os.kill(pid, 0)``: on Windows that call is ``TerminateProcess`` — it would
    KILL the watchdog it was asking about (PR #4004 CI, xplat
    ``static.posix_attributes``). Fails closed like the probe it replaces: a
    pid owned by another account (EPERM) reads alive, and a reused pid is
    caught by the clock in :func:`_run_abandoned`, never read as dead on a guess.
    """
    from local_operator.procstate import pid_alive

    return pid_alive(pid)


def _run_abandoned(run: Path) -> bool:
    """Whether ``run`` has no record and never will: its watchdog is gone.

    ``spec.json`` is written BEFORE the watchdog is spawned (``started_at``,
    ``bound_s``) and rewritten with ``watchdog_pid`` after. Gone means the pid is
    no longer running, or the run is past its bound plus
    :data:`_REFRESH_ABANDON_GRACE_S` (a reused pid). ``result.json`` is checked
    LAST, so a watchdog that wrote its record and exited is never called gone.
    A directory with no spec at all (the spawn never happened) is abandoned once
    the grace has passed since it was made.
    """
    spec = _read_json(run / "spec.json")
    started, bound = spec.get("started_at"), spec.get("bound_s")
    now = time.time()
    if not isinstance(started, (int, float)) or not isinstance(bound, (int, float)):
        try:
            gone = now > run.stat().st_mtime + _REFRESH_ABANDON_GRACE_S
        except OSError:
            return False
    else:
        pid = spec.get("watchdog_pid")
        gone = (isinstance(pid, int) and not _pid_alive(pid)) or (
            now > started + bound + _REFRESH_ABANDON_GRACE_S
        )
    return gone and not (run / "result.json").exists()


def _prune_refresh_runs(root: Path, unit: str) -> None:
    """Drop all but the newest :data:`_REFRESH_RUNS_KEPT` ENDED runs of ``unit``.

    Ended = finished (``result.json``) or abandoned (:func:`_run_abandoned`). A
    run still going is never removed from under its watchdog.
    """
    try:
        ended = [
            p
            for p in _refresh_runs(root, unit)
            if (p / "result.json").is_file() or _run_abandoned(p)
        ]
        # Not ``ended[:-KEPT]``: that slice is EMPTY when KEPT is 0.
        for stale in ended[: max(len(ended) - _REFRESH_RUNS_KEPT, 0)]:
            _remove_refresh_run(root, unit, stale)
    except OSError:
        pass


#: A run directory's name as :func:`_hand_off_when_slow` creates it:
#: ``<unit>-<_run_stamp>-<tempfile.mkdtemp suffix>``. ``mkdtemp``'s suffix is
#: drawn from ``[a-z0-9_]`` (``tempfile._RandomNameSequence``), eight characters
#: today; the length is not pinned so a stdlib change cannot strand old runs.
_REFRESH_RUN_NAME_RE = re.compile(r"(?P<unit>[a-z]+)-\d{8}T\d{12}Z-[a-z0-9_]+")


def _remove_refresh_run(root: Path, unit: str, run: Path) -> bool:
    """``rmtree`` one ended run directory — only if it provably IS one.

    The one directory removal in the refresh hand-off, so it is confined here
    rather than trusted to its caller's glob (the session-deletion census,
    ``tests/unit/session/test_no_session_deletion.py``, keys on this function).
    Refused, returning False, unless ALL hold:

    * ``run`` is not a symlink — a planted ``services-…`` link to a session
      directory must never be followed (``shutil.rmtree`` also refuses a link at
      the top, but that refusal is an error swallowed by ``ignore_errors``, not
      a guarantee anyone reads);
    * its resolved parent IS the resolved runs root — a direct child, so no
      ``..`` or absolute path can climb out of it;
    * its name is a run name (:data:`_REFRESH_RUN_NAME_RE`) for THIS ``unit``.

    ``root`` is :func:`_refresh_runs_root` (``<config>/update/refresh``) in
    production; tests pass a scratch root. No caller-supplied path reaches here
    except through :func:`_refresh_runs`, a glob of that root.
    """
    try:
        if is_link(run) or not run.is_dir():
            return False
        if run.resolve().parent != root.resolve():
            return False
    except OSError:
        return False
    match = _REFRESH_RUN_NAME_RE.fullmatch(run.name)
    if match is None or match.group("unit") != unit:
        return False
    shutil.rmtree(run, ignore_errors=True)
    return True


def _complete_lines(text: str) -> str:
    """``text`` up to its last newline: a line still being written is not relayed."""
    end = text.rfind("\n")
    return text[: end + 1] if end >= 0 else ""


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _write_run_meta(run_dir: Path, meta: Mapping[str, Any]) -> None:
    """Write ``spec.json`` atomically: a reader never sees half a spec."""
    tmp = run_dir / "spec.json.tmp"
    tmp.write_text(json.dumps(dict(meta)), encoding="utf-8")
    os.replace(tmp, run_dir / "spec.json")


def _background_stopped_sentence(unit: str, out: str, bound_s: float) -> str:
    """The child's last stderr line when the watchdog had to stop its worker.

    Names the recovery the way the parent's own bound sentence does (the daemons
    the worker had announced but not finished, each with its command), because
    the parent only quotes this line — it cannot re-derive which daemon was
    mid-repair. Kept short: the parent clips the quoted line at 200 characters.
    """
    stopped = f"the {unit} refresh did not finish within {_bound_label(bound_s)} and was stopped"
    if unit == "mobile":
        # The parent's mobile sentence appends `run lop mobile restart` itself.
        return stopped
    commands = ", ".join(f"`{recovery}`" for _daemon, recovery in _in_flight_daemons(out))
    return f"{stopped}; run {commands or '`lop services restart`'} to bring it back"


def _start_watched_worker(
    *,
    unit: str,
    argv: Sequence[str],
    executable: str | None,
    bound_s: float,
    runs_root: Path,
    worker_env: Mapping[str, str] | None = None,
) -> Path:
    """Start ``argv`` as a detached worker under the stdlib watchdog; its run dir.

    Extracted from :func:`_hand_off_when_slow` (2026-11-17, fix B) so the serve
    move retry (:func:`schedule_serve_move_retry`) reuses the SAME bounded,
    recorded, ``lop services status``-visible worker rather than a parallel
    background mechanism. Raises only before the watchdog exists (run directory
    or spawn), exactly as the hand-off's fallback contract requires.
    """
    import subprocess

    runs_root.mkdir(parents=True, exist_ok=True)
    _prune_refresh_runs(runs_root, unit)
    started_at = time.time()
    run_dir = Path(tempfile.mkdtemp(prefix=f"{unit}-{_run_stamp(started_at)}-", dir=runs_root))
    # Written BEFORE the spawn, so a run whose watchdog never started or later
    # died can be told from one still going (:func:`_run_abandoned`); raising
    # here is still before the watchdog exists, so the caller's fallback holds.
    run_meta: dict[str, Any] = {"unit": unit, "started_at": started_at, "bound_s": bound_s}
    _write_run_meta(run_dir, run_meta)
    spec = {
        "unit": unit,
        "run_dir": str(run_dir),
        "argv": list(argv),
        "executable": executable,
        "bound_s": bound_s,
        # PYTHONUNBUFFERED: the worker's stdout is a FILE, which Python block-buffers;
        # an announcement still sitting in that buffer at hand-off time could not be
        # told apart from a daemon the worker never reached.
        "env": {**(worker_env or {}), _REFRESH_ROLE_ENV: "worker", "PYTHONUNBUFFERED": "1"},
    }
    watchdog_env = _strip_bytecode_overrides(dict(os.environ), executable=executable, argv=argv)
    watchdog = subprocess.Popen(
        [sys.executable, "-I", "-c", _REFRESH_WATCHDOG_SOURCE, json.dumps(spec)],
        stdin=subprocess.DEVNULL,
        # NEVER this process's stdout/stderr: the parent reads them to EOF, and a
        # watchdog holding them open would keep the parent waiting on it after this
        # child exits \u2014 the very wait the hand-off exists to end.
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=watchdog_env,
        # Its own session: a Ctrl-C or a group kill aimed at the update must not
        # take down a restart that is half done (a booted-out, never-bootstrapped
        # LaunchAgent is a STOPPED daemon).
        start_new_session=True,
        close_fds=True,
    )
    try:
        _write_run_meta(run_dir, {**run_meta, "watchdog_pid": watchdog.pid})
    except OSError:
        # Past the spawn nothing may raise (the fallback would run the body a
        # second time); without the pid the clock alone detects a dead watchdog.
        pass
    return run_dir


def _hand_off_when_slow(
    *,
    unit: str,
    argv: Sequence[str],
    executable: str,
    bound_s: float,
    handoff_at: float,
    runs_root: Path,
    worker_env: Mapping[str, str] | None = None,
    parent_knows_pending: bool = True,
) -> int:
    """Run ``argv`` as a watched background worker; relay it, or hand it off.

    See the block comment above :data:`_REFRESH_ROLE_ENV` for the why. Returns
    the worker's exit code when it finished before ``handoff_at`` (its stdout and
    stderr relayed unchanged, so the parent's line protocol is untouched), else
    ``0`` after printing the hand-off: one ``pending`` report and one "still
    restarting" line per daemon the worker had not finished.

    THE HAND-OFF STRIPS THE ``refreshing:`` ANNOUNCEMENTS of unfinished daemons.
    A parent reads an announced-but-unreported daemon as KILLED and words it
    ``failed`` \u2014 and the pre-upgrade parent that installs this release does not
    know the ``pending`` status, so it would do exactly that. Without the
    announcement that parent reports nothing for a SERVICE daemon, and prints the
    "still restarting" line this child wrote; a parent with this code reads the
    ``pending`` report.

    MOBILE IS DIFFERENT UNDER THAT OLD PARENT, and no child can fix it: the
    pre-upgrade ``refresh_mobile_after_upgrade`` knows only rc!=0 (``failed`` —
    the bug this fixes), an ``already`` report (equally untrue) and rc 0, which it
    words "mobile daemon restarted" and reports ``refreshed`` while the bounce is
    still running here. So on that one transition update the mobile line below
    says so itself (``parent_knows_pending`` False: no hand-off time was passed,
    which only a pre-hand-off parent omits), and the release notes disclose it
    (PR #4004 review R1-1, measured against the real v0.103.0 parent).

    Raises only BEFORE the watchdog exists (the run directory or the spawn), so
    the caller can fall back to the in-process body without running it twice.
    """
    run_dir = _start_watched_worker(
        unit=unit,
        argv=argv,
        executable=executable,
        bound_s=bound_s,
        runs_root=runs_root,
        worker_env=worker_env,
    )
    result_path = run_dir / "result.json"
    while not result_path.exists() and time.time() < handoff_at:
        time.sleep(_REFRESH_POLL_S)
    # The verdict BEFORE the logs (PR #4004 review R1-4): read the other way round,
    # a worker finishing in between left stale logs (an announcement without its
    # report) relayed as a FINISHED run, which the parent words ``failed``.
    finished = result_path.exists()
    out = _read_text(run_dir / "stdout.log")
    err = _read_text(run_dir / "stderr.log")
    if finished:
        record = _read_json(result_path)
        sys.stdout.write(out)
        sys.stderr.write(err)
        sys.stdout.flush()
        sys.stderr.flush()
        # No "warning:" prefix on these: the parent wraps the child's last stderr
        # line in its own warning sentence (PR #4004 QA Q3: it read "warning: …
        # warning: …"), and they carry the recovery the parent cannot know.
        if record.get("timed_out"):
            print(_background_stopped_sentence(unit, out, bound_s), file=sys.stderr)
            return 1
        rc = record.get("rc")
        if isinstance(rc, int) and rc < 0:
            # Killed by a signal from outside the watchdog: a failure, and a
            # negative status is not an exit code the parent can read as one.
            return 1
        if not isinstance(rc, int):
            print(
                f"the {unit} refresh could not run: {record.get('error') or 'no result'}",
                file=sys.stderr,
            )
            return 1
        return rc
    out = _complete_lines(out)
    in_flight = _in_flight_daemons(out)
    if unit == "mobile":
        # The mobile worker announces nothing (it is one daemon): unfinished means
        # it has not printed its own report yet.
        in_flight = () if _parse_daemon_reports(out) else (("mobile", "lop mobile restart"),)
    for line in out.splitlines():
        if not line.startswith(_PROGRESS_PREFIX):
            print(line)
    sys.stderr.write(_complete_lines(err))
    bound = _bound_label(bound_s)
    for daemon, _recovery in in_flight:
        print(_daemon_report_line(daemon, "pending"))
        if daemon == "mobile" and not parent_knows_pending:
            # See the docstring: the parent about to print "mobile daemon
            # restarted" predates the hand-off, so this line says it first.
            print(
                f"mobile: still restarting \u2014 finishing in the background (bounded at "
                f"{bound}); an older updater may report it as restarted before it has \u2014 "
                "run `lop services status` to see when it lands"
            )
            continue
        print(
            f"{daemon}: still restarting \u2014 finishing in the background (bounded at "
            f"{bound}); run `lop services status` to see when it lands"
        )
    if not in_flight and unit != "mobile":
        # Still before the first announcement (a slow interpreter start): no daemon
        # can be named, so the line names the unit rather than inventing one.
        print(
            "service daemons: still refreshing \u2014 finishing in the background "
            f"(bounded at {bound}); run `lop services status` to see when it lands"
        )
    sys.stdout.flush()
    sys.stderr.flush()
    return 0


def _run_refresh_child(body: Callable[[], int], *, unit: str, bound_s: float) -> int:
    """Run a refresh child's ``body`` \u2014 handed off to a watched worker when allowed.

    The worker (``_REFRESH_ROLE_ENV`` set) and any caller not started as a
    refresh child run ``body`` in-process, unchanged. When the hand-off cannot
    even start (no writable run directory, no spawn), ``body`` runs in-process:
    that is the previous behaviour, not a new failure.
    """
    if os.environ.get(_REFRESH_ROLE_ENV) == "worker" or not _started_as_refresh_child():
        return body()
    handoff_at = _handoff_at()
    try:
        runs_root = _refresh_runs_root()
        argv = list(getattr(sys, "orig_argv", None) or sys.argv)
        return _hand_off_when_slow(
            unit=unit,
            argv=argv,
            executable=sys.executable,
            bound_s=bound_s,
            handoff_at=handoff_at,
            runs_root=runs_root,
            # Every parent with the hand-off passes its time; only the
            # pre-hand-off build that installs this release does not.
            parent_knows_pending=_REFRESH_HANDOFF_ENV in os.environ,
        )
    except OSError:
        return body()


def _serve_since_moved() -> bool:
    """Is every live ``serve`` daemon PROVABLY on the current build now?

    WHY (review R1-4, 2026-11-17): a serve retry run is the only record this
    status reads, and a later manual ``lop services restart`` writes none (it
    passes no ``schedule_retry``). Without this a failed retry kept printing
    "FAILED … run `lop services restart`" after that very command had moved
    serve. Only a proven ``[]`` clears the row — ``None`` (no build stamp to
    compare against) keeps the failure visible, because "none stale" would then
    be a claim nobody read.
    """
    try:
        from local_operator import services

        return services.stale_serve_daemons() == []
    except Exception:  # noqa: BLE001 — a status row must not fail the command
        return False


def background_refresh_lines() -> list[str]:
    """``lop services status`` rows for each unit's LATEST background refresh.

    The one place a handed-off restart's outcome is reported after the update
    that started it has exited: finished and fine, still running, or failed (a
    non-zero exit, the background bound firing, or a watchdog that died without
    a record) \u2014 with the recovery for the failed ones.
    """
    root = _refresh_runs_root()
    lines: list[str] = []
    recovery = {
        "services": "lop services restart",
        "mobile": "lop mobile restart",
        # The serve move retry (fix B): same run-directory record, own unit.
        "serve": "lop services restart",
    }
    for unit in ("services", "mobile", "serve"):
        try:
            # Latest by START (the name), not mtime: see :func:`_run_stamp`.
            runs = _refresh_runs(root, unit)
        except OSError:
            continue
        if not runs:
            continue
        latest = runs[-1]
        result = latest / "result.json"
        if not result.exists():
            if _run_abandoned(latest):
                if unit == "serve" and _serve_since_moved():
                    continue
                started = _read_json(latest / "spec.json").get("started_at")
                when = time.strftime(
                    "%Y-%m-%d %H:%M",
                    time.localtime(started if isinstance(started, (int, float)) else 0),
                )
                lines.append(
                    f"background {unit} refresh: FAILED {when} \u2014 no record (its watchdog "
                    f"stopped before the restart finished); run `{recovery[unit]}` "
                    f"(log: {latest})"
                )
            elif unit == "serve":
                # A move can land INSIDE a retry attempt, and the worker writes
                # its result only after its next pre-check sleep (120 s observed,
                # up to 480 s). Until then status printed "serve … current" and
                # "pending" together (#4175 QA Q1). The same proven-``[]`` read
                # that clears a failed row clears this one; ``None`` keeps it.
                if _serve_since_moved():
                    continue
                # The operator's words for fix B's state: the update did not
                # give up, a bounded retry is still asking serve to move.
                lines.append(f"serve move: pending, retrying in the background ({latest})")
            else:
                lines.append(f"background {unit} refresh: still running ({latest})")
            continue
        record = _read_json(result)
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(record.get("finished_at") or 0))
        failed_daemons = [
            s.name
            for s in _parse_daemon_reports(_read_text(latest / "stdout.log"))
            if s.status == "failed"
        ]
        if record.get("rc") == 0 and not failed_daemons:
            lines.append(f"background {unit} refresh: finished {when}, ok")
            continue
        if unit == "serve" and _serve_since_moved():
            continue
        if record.get("timed_out"):
            why = f"did not finish within {_bound_label(float(record.get('bound_s') or 0))}"
        elif record.get("rc") is None:
            why = f"could not run ({record.get('error') or 'no result'})"
        elif failed_daemons:
            why = f"{', '.join(failed_daemons)} failed"
        else:
            # The worker's own last word, when it left one: a hand-run services
            # refresh that also bounced mobile fails on the mobile half with no
            # daemon report, and "exit 1" alone would not say which daemon.
            tail = [ln for ln in _read_text(latest / "stderr.log").splitlines() if ln.strip()]
            why = f"exit {record.get('rc')}" + (f" ({tail[-1].strip()[:200]})" if tail else "")
        lines.append(
            f"background {unit} refresh: FAILED {when} \u2014 {why}; run `{recovery[unit]}` "
            f"(log: {latest})"
        )
    return lines


#: The watchdog bound on the serve move retry worker. Derived, not measured:
#: the sum of ``services.SERVE_MOVE_RETRY_DELAYS_S`` (930 s) plus one
#: ``services.RELOAD_WAIT_S`` (45 s) per attempt (225 s) is 1155 s; 1500 s
#: leaves interpreter start and the scans their margin, and still makes the
#: worker a bounded process rather than a new long-lived one.
_SERVE_RETRY_BACKGROUND_BOUND_S = 1500.0


def schedule_serve_move_retry(
    *,
    rolling: bool = False,
    runs_root: Path | None = None,
    start: Callable[..., Path] | None = None,
    invocation: Callable[..., tuple[list[str], str | None] | None] | None = None,
) -> bool:
    """Start (or join) the bounded background serve move retry; True if one runs.

    FIX B (2026-11-17): a ``serve`` daemon that missed the update's 45 s move
    budget on a loaded machine used to stay on the old build until a person ran
    ``lop services restart``. This hands the miss to the update's existing
    watched worker (:func:`_start_watched_worker`) running
    ``services.retry_serve_move`` from the build the pointer names, so the retry
    logic is the NEW build's even though the update parent is the old one.

    AT MOST ONE AT A TIME: a retry already running (no result, not abandoned)
    is joined rather than doubled — two workers would only send duplicate,
    idempotent reload requests and double the status rows. False when no worker
    could be started (no interpreter, unwritable run directory), and the caller
    then keeps the old "try again by hand" sentence.
    """
    try:
        root = runs_root or _refresh_runs_root()
        if root.exists():
            runs = _refresh_runs(root, "serve")
            if runs and not (runs[-1] / "result.json").exists() and not _run_abandoned(runs[-1]):
                return True
        tail = ["--retry-serve-move", *(["--rolling"] if rolling else [])]
        from local_operator import procname

        found = (invocation or _post_upgrade_invocation)(
            procname.LABEL_SERVE_MOVE_RETRY, tail, module="local_operator.services"
        )
        if found is None:
            return False
        argv, executable = found
        (start or _start_watched_worker)(
            unit="serve",
            argv=argv,
            executable=executable,
            bound_s=_SERVE_RETRY_BACKGROUND_BOUND_S,
            runs_root=root,
        )
        return True
    except Exception:  # noqa: BLE001 — a missed schedule is reported by the caller
        logger.warning("could not start the serve move retry", exc_info=True)
        return False


def _target_supports_slim_update_entry() -> bool:
    """True only when the post-upgrade interpreter's ``update.py`` defines ``__main__``.

    Pre-Phase-13A generations have no ``if __name__ == "__main__":`` entry point
    in ``local_operator/update.py``: invoking them with
    ``-P -m local_operator.update --refresh-mobile`` silently exits 0 without
    doing anything, causing the parent to report ``MobileRefresh(kind="restarted")``
    or skip daemon refresh. Fail closed to ``local_operator.cli update ...``
    whenever the target build cannot be proven to expose the slim entry point.
    """
    interpreter = current_interpreter()
    if interpreter is None or str(interpreter) == sys.executable:
        return True
    roots: list[Path] = [interpreter.parent.parent]
    install_root = current_install_root()
    if install_root is not None and install_root not in roots:
        roots.append(install_root)
    for root in roots:
        site = _site_packages(root)
        if site is None:
            continue
        update_py = site / "local_operator" / "update.py"
        if not update_py.is_file():
            continue
        try:
            size = update_py.stat().st_size
            with update_py.open("rb") as handle:
                if size > 4096:
                    handle.seek(size - 4096)
                tail = handle.read().decode("utf-8", errors="replace")
        except OSError:
            return False
        return 'if __name__ == "__main__":' in tail and "_main(" in tail
    return False


def _mobile_restart_invocation() -> tuple[list[str], str | None] | None:
    """``(argv, executable)`` for the mobile unit's child, ``update --refresh-mobile``.

    THE MOBILE UNIT OWNS ITS OWN PLIST, and that is why this is not ``mobile
    restart`` any more (2026-09-30 design): the plist repair and the bounce must
    not split across actors. A bounce that lands before the rewrite restarts
    the previous definition, and the split was exactly what double-bounced this
    daemon on the measured run; one child rendering the plist and then bouncing
    is also what lets ONE bounded retry sit around the whole sequence — the
    child refreshes the daemon's own plist first, then bounces
    (:func:`mobile_refresh_command`).

    ``sys.executable -m local_operator.cli`` is the post-upgrade
    interpreter — the same interpreter the LaunchAgent's ProgramArguments
    already name, so its site-packages are the wheel the installer just
    wrote. There is deliberately NO PATH ``lop`` fallback: a PATH hit can
    be a *different* installation (another tool env, a brew shim) than
    the one just upgraded, and restarting that would serve the wrong
    build while reporting success. If this interpreter is gone after the
    upgrade, the refresh fails honestly and the copy names the recovery.

    ``SAFE_PATH_FLAG``, written literally rather than through
    ``python_argv`` (this argv's ``argv[0]`` is a label, and ``python_argv``
    builds an interpreter-first argv), because the sentence above is
    only true with it. :func:`refresh_mobile_after_upgrade` runs this argv with
    no ``cwd=``, so the child inherits the directory the update was started
    from — ``update.py``'s own ``lop update`` and the in-TUI ``/update`` worker
    both run with a user or session cwd. When that directory is a checkout of
    this project, ``-m`` puts it on ``sys.path`` ahead of site-packages and the
    bounce restarts the daemon through the CHECKOUT: pre-upgrade code, running
    under the post-upgrade interpreter, reporting success. See
    :mod:`local_operator.interpreter`.

    The argv[0] is the role label and the interpreter travels BESIDE it, as in
    :func:`installer_invocation`: this is a process the product spawns, and
    naming every such process is the point of the change this belongs to. A
    daemon bounce is also the kind of activity an EDR watches.

    WHICH interpreter travels is :func:`_post_upgrade_invocation`'s argument,
    and since the generation layout it is NOT necessarily ``sys.executable``.
    """
    from local_operator import procname

    # Dispatch via the slim ``local_operator.update`` module entrypoint only
    # when the target generation exposes ``__main__``; older builds fall back
    # to ``local_operator.cli update --refresh-mobile`` so downgrades/rollbacks
    # never silently exit 0 without bouncing mobile.
    if _target_supports_slim_update_entry():
        return _post_upgrade_invocation(
            procname.LABEL_MOBILE_RESTART,
            ["--refresh-mobile"],
            module="local_operator.update",
        )
    return _post_upgrade_invocation(
        procname.LABEL_MOBILE_RESTART,
        ["update", "--refresh-mobile"],
        module="local_operator.cli",
    )


def refresh_mobile_after_upgrade(*, deadline: float | None = None) -> MobileRefresh:
    """Bounce the supervised mobile daemon after a successful wheel install.

    Kept out of :func:`perform_upgrade` so existing installer tests cannot
    kickstart a real LaunchAgent. Never raises: the package upgrade already
    succeeded, and a failed bounce must not roll it back.

    ``update --refresh-mobile``, not ``install``: the wheel already ships
    ``mobile/web/dist``, cookies live in the Keychain, and ``install`` would
    regenerate a password. In-process ``service_action`` would run *this*
    (old) code and import Starlette into the TUI worker; the child runs the
    freshly installed wheel, renders this daemon's own plist from it, and
    THEN bounces — the plist rewrite and the bounce are one actor, and one
    bounded retry sits around the bounce inside the child.

    THE PLIST GUARD IS ASKED HERE, BEFORE THE SPAWN (round 1 review, finding 1):
    a caller the guard refuses gets a silent ``skipped``, because the child's own
    refusal would arrive as rc 0 and "nothing was touched" must not be mapped
    onto "restarted". The child keeps the guard for direct runs of the hidden
    flag.

    ``deadline`` is the concurrent stage's shared budget (see
    :func:`_bounded_timeout`); ``None`` — every other caller — keeps this
    half's own :data:`_MOBILE_RESTART_TIMEOUT_S`.
    """
    import subprocess

    try:
        if not _mobile_plist_path().exists():
            if _mobile_healthz_answers():
                return MobileRefresh(kind="unsupervised")
            return MobileRefresh(kind="skipped")
        refusal = _repair_refusal()
        if refusal is not None:
            # THE PARENT ASKS THE CHILD'S GUARD BEFORE SPAWNING (round 1 review,
            # finding 1). The child keeps the guard for direct runs of the hidden
            # flag, but a refusal THERE arrives as rc 0 — "nothing was touched" —
            # and this half used to map rc 0 onto ``restarted``: a bounce claimed
            # for a caller that was never allowed to make one (``lop services
            # restart`` or ``lop update --no-services`` from a checkout, both
            # reproduced by the reviewer). A refusal is now a SKIP: no spawn, no
            # bounce, and no line or status claiming either.
            return MobileRefresh(kind="skipped")
        invocation = _mobile_restart_invocation()
        if invocation is None:
            return MobileRefresh(
                kind="failed",
                error="this interpreter vanished after the upgrade",
            )
        argv, executable = invocation
        timeout = _bounded_timeout(_MOBILE_RESTART_TIMEOUT_S, deadline)
        completed = subprocess.run(
            argv,
            executable=executable,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            # The hand-off time rides in the env so a slow bounce is handed to the
            # child's background worker BEFORE this bound can kill it.
            env=_refresh_child_env(timeout, executable=executable, argv=argv),
        )
        if completed.returncode != 0:
            tail = (completed.stderr or completed.stdout or "").strip()
            detail = tail.splitlines()[-1][:200] if tail else f"exit {completed.returncode}"
            return MobileRefresh(kind="failed", error=detail)
        # The child owns the plist half now, so any sentence it produced about
        # a stale-LaunchAgent repair rides up through the summary here — the
        # line the plist child used to print for this daemon.
        # A child on a build new enough to answer D3's gate SKIPS the bounce when
        # the daemon is already current and says so with a machine line; rc 0 is
        # no longer proof of a bounce, and claiming one would add the "refresh the
        # phone UI" line for a phone that never lost its connection. An OLD child
        # still claims `restarted` for a skipped bounce — one release of a harmless
        # wrong sentence, disclosed in D3 rather than papered over.
        reports = _parse_daemon_reports(completed.stdout)
        if DaemonStatus("mobile", "already") in reports:
            return MobileRefresh(kind="already", lines=_result_lines(completed.stdout))
        if DaemonStatus("mobile", "pending") in reports:
            # Slow, not failed: the child handed the bounce to its background
            # worker, which finishes it under its own bound. Its "still
            # restarting" line rides up in ``lines``.
            return MobileRefresh(kind="restarting", lines=_result_lines(completed.stdout))
        return MobileRefresh(kind="restarted", lines=_result_lines(completed.stdout))
    except subprocess.TimeoutExpired:
        return MobileRefresh(kind="failed", error="timed out")
    except FileNotFoundError as exc:
        return MobileRefresh(kind="failed", error=str(exc))
    except Exception as exc:  # noqa: BLE001 — bounce must never fail the update
        return MobileRefresh(kind="failed", error=str(exc))


def _daemon_refresh_invocation() -> tuple[list[str], str | None] | None:
    """``(argv, executable)`` for the *new* distribution's daemon repair.

    Same argument as :func:`_mobile_restart_invocation`, and it matters more
    here: the repair RENDERS a plist, so running it in-process would render it
    with THIS process's already-imported (pre-upgrade) modules and write the
    previous build's plist shape — a no-op wearing the costume of a fix. The
    child is started from the wheel the installer just wrote, which is also why
    the installers are imported inside :func:`daemons_refresh_command` rather
    than here.

    No PATH ``lop`` fallback, for the reason recorded on the mobile argv: a PATH
    hit can be a different installation entirely.
    """
    from local_operator import procname

    if _target_supports_slim_update_entry():
        return _post_upgrade_invocation(
            procname.LABEL_DAEMONS_REFRESH,
            # ``--services-only``: this child's caller owns the mobile half. An upgrade
            # bounces that daemon itself concurrently (:func:`refresh_daemons_after_upgrade`),
            # so a child that bounced it too would restart the phone relay twice for one
            # upgrade. Dispatched via slim ``local_operator.update`` rather than full
            # ``local_operator.cli`` to skip building 50+ argparse subparsers.
            ["--refresh-daemons", "--services-only"],
            module="local_operator.update",
        )
    return _post_upgrade_invocation(
        procname.LABEL_DAEMONS_REFRESH,
        ["update", "--refresh-daemons", "--services-only"],
        module="local_operator.cli",
    )


def _post_upgrade_invocation(
    label: str, tail: list[str], *, module: str = "local_operator.cli"
) -> tuple[list[str], str | None] | None:
    """``(argv, executable)`` for a child that must run the build just installed.

    THE INTERPRETER MOVED WITH THE GENERATION LAYOUT, and this is where that has
    teeth. Both helpers above used to name ``sys.executable`` and were right to:
    the installer rewrote the tree this process runs from, so the running
    interpreter WAS the new wheel. The generation installer never touches this
    process's tree — it builds a generation and flips the pointer — which makes
    ``sys.executable`` precisely the SUPERSEDED build. A repair run from it would
    render the previous build's LaunchAgent shape and report success, which is
    the failure those docstrings already call "a no-op wearing the costume of a
    fix".

    So the child runs the interpreter the pointer resolves to, CONCRETELY
    (:func:`current_interpreter` — never the mutable ``current`` path, or the
    child would import through a symlink that a second upgrade can redirect
    mid-run). ``sys.executable`` stays the answer for a pip/pipx upgrade and for
    a machine that has not migrated: those installers still rewrite in place, so
    there the running interpreter genuinely is the new wheel.

    ``None`` — the caller reports "no interpreter to run it with" — only when
    neither a pointer nor a usable ``sys.executable`` exists.

    THE LABEL RIDES WITH THE IMAGE ON BOTH BRANCHES. The cross-tree branch names
    ``current_interpreter()``, so its image must be branded BESIDE THAT
    INTERPRETER — ``spawn_identity`` can only brand this process's venv, and
    pairing its link with the generation's interpreter is literally the row an
    EDR killed 1079 times on 2026-09-19 (a labelled ``argv[0]`` on a
    ``python3.x`` image). ``spawn_identity_for_interpreter`` returns the label
    and the link together, or rung 2 (the bare target path, no label at all).
    """
    from local_operator import procname

    interpreter = current_interpreter()
    if interpreter is None or str(interpreter) == sys.executable:
        if not (sys.executable and Path(sys.executable).exists()):
            return None
        argv0, image = procname.spawn_identity(label)
        return [argv0, SAFE_PATH_FLAG, "-m", module, *tail], image
    argv0, image = procname.spawn_identity_for_interpreter(label, str(interpreter))
    # ``module`` (fix B): the serve move retry runs ``local_operator.services``
    # rather than a hidden CLI verb; same interpreter and label rules.
    return [argv0, SAFE_PATH_FLAG, "-m", module, *tail], image


def _installed_daemon_plists() -> list[Path]:
    """The supervised daemons that are installed, as plist paths.

    A pure filesystem probe that decides whether the repair is worth a child
    process at all, and it is deliberately built from ``Path.home()``: with
    ``HOME`` redirected — a test, a sandbox — it finds nothing and the whole
    repair is inert before a single ``launchctl`` is reached. The installers
    have their own, stronger identity guard; this one only has to be cheap and
    safe, because it runs on every upgrade.
    """
    directory = Path.home() / "Library" / "LaunchAgents"
    found: list[Path] = []
    for label in _DAEMON_PLIST_LABELS:
        try:
            path = directory / f"{label}.plist"
            if path.exists():
                found.append(path)
        except OSError:  # noqa: PERF203 — a probe must not fail an upgrade
            continue
    return found


#: MIGRATION MATCHER, and the one place the retired personal prefix is still
#: spelled: per-episode owner jobs were labelled ``com.damian.lop-episode.<id>``
#: until the label moved into the product namespace
#: (``owned_process.JOB_LABEL_PREFIX``). Only plists under THIS prefix are swept,
#: and only when they also carry ``--owned-host`` (below) — every other
#: ``com.damian.*`` plist on the machine is the operator's own tooling and is
#: never read, let alone deleted.
_LEGACY_EPISODE_LABEL_PREFIX = "com.damian.lop-episode."

#: The owner-host flag ``scripts/run_episode.py`` puts in every episode job's
#: argv. A plist that matches the prefix but not this is not one we wrote.
_EPISODE_HOST_FLAG = "--owned-host"


def _sweep_legacy_episode_plists(*, runner: Callable[..., object] | None = None) -> list[Path]:
    """Delete leftover legacy episode plists that are provably ours and provably idle.

    WHY. ``owned_process`` writes one LaunchAgent per episode and retires it on
    close-out; a crashed episode left its plist behind, and each one is a
    Background Task Management item named "python3.12". The label namespace has
    moved, so nothing will ever retire the old ones. Runs from
    :func:`daemons_refresh_command`, i.e. on every ``lop update``.

    ALL of these must hold, or the plist is left untouched:

    - the file name is ``com.damian.lop-episode.<id>.plist`` and its ``Label`` is
      exactly that stem (a hand-written plist under the prefix is not ours);
    - ``ProgramArguments`` contains ``--owned-host``;
    - launchd's one observation (:func:`launchd.observe_job`) says ABSENT — not
      registered, or registered and stopped. LIVE is a running episode; UNKNOWN
      (timeout, refusal, a redirected ``HOME``) is never permission to delete;
    - a registered-but-stopped job is booted out first, and only a successful
      bootout lets the file go.

    Scanned under ``Path.home()``, like :func:`_installed_daemon_plists`, so a test
    or sandbox with a redirected home sees its own directory; ``observe_job``'s own
    real-home check keeps such a run from addressing the operator's launchd.
    Never raises; returns the plists it removed.
    """
    from local_operator.owned_process import launchctl_runner

    run = runner or launchctl_runner
    removed: list[Path] = []
    try:
        directory = Path.home() / "Library" / "LaunchAgents"
        candidates = sorted(directory.glob(f"{_LEGACY_EPISODE_LABEL_PREFIX}*.plist"))
    except OSError:
        return removed
    for path in candidates:
        try:
            label = path.name[: -len(".plist")]
            data = launchd.load(path)
            if data is None or data.get("Label") != label:
                continue
            argv = data.get("ProgramArguments")
            if not isinstance(argv, list) or _EPISODE_HOST_FLAG not in argv:
                continue
            observed = launchd.observe_job(label=label, path=path, run=run)
            if observed.state is not launchd.JobState.ABSENT:
                continue
            # ABSENT covers two launchd answers: rc 113 (nothing registered, so the
            # file is all that is left) and "registered but stopped", which must be
            # booted out first — a bootout of an unregistered label fails, so the
            # two cannot share one path.
            if observed.reason != "registration is absent" and not launchd.bootout_job(
                label=label, path=path, runner=run
            ):
                continue
            path.unlink()
            removed.append(path)
        except (
            Exception
        ):  # noqa: BLE001, PERF203 — one bad plist must not stop the sweep or an update
            logger.debug("legacy episode plist %s left in place", path, exc_info=True)
    return removed


def _linux_relay_unit_installed() -> bool:
    """The Linux half of the scan: is the relay's systemd user unit installed?

    Asked of the relay's own path reader (never a second spelling), and built
    the same cheap, safe way as :func:`_installed_daemon_plists`: with ``HOME``
    redirected it finds nothing and the whole repair stays inert. The Linux
    branch of :func:`refresh_service_daemons_after_upgrade` and the child's own
    step table both ask this question; ``refresh_unit_if_stale`` re-answers
    addressability and image identity for itself, so this only decides whether
    the arm exists at all on this host.
    """
    try:
        from local_operator.network import relay

        return sys.platform.startswith("linux") and relay.systemd_path().exists()
    except Exception:  # noqa: BLE001 — a probe must not fail an upgrade
        return False


def refresh_service_daemons_after_upgrade(*, deadline: float | None = None) -> DaemonRefresh:
    """Repair the supervised daemons ``lop-update`` used to leave behind.

    THE GAP THIS CLOSES: ``lop-update`` bounced mobile and touched nothing else,
    so the browser bridge, the tunnel and (until a session wrote a wake) the
    wakes supervisor kept running a plist written by whatever build installed
    them. On a machine installed before branding, that is a permanent
    ``python3.14`` row in Activity Monitor — the colleague's symptom.

    One child for all of them, because the child is the only place the NEW
    wheel's renderers exist, and because four children would pay four
    interpreter startups on every upgrade. Never raises: the upgrade already
    succeeded, so the worst outcome here is a warning.

    THE MOBILE DAEMON IS NOT IN THIS CHILD (2026-09-30 design). Its plist has
    exactly one owner — the mobile unit itself, which refreshes it and then
    bounces, so the rewrite and the bounce never split across actors — and a
    second writer here would race that owner's ``bootout``/``bootstrap`` pair.
    ``_refresh_steps`` therefore carries the other four; the mobile half is
    :func:`refresh_mobile_after_upgrade`'s child.

    THE NETWORK RELAY JOINED THIS CHILD FOR THE GENERATION-LAYOUT GAP (2026-10-04,
    F6), not the branding gap above: its plist is byte-identical across builds,
    so a relay serving a superseded build is invisible to a rewrite-only repair
    — its step asks the running process instead (``network/relay.py``'s
    ``refresh_plist_if_stale``), which is what moves a relay that ``lop update``
    would otherwise leave a generation behind.

    ``deadline`` is the concurrent stage's shared budget (see
    :func:`_bounded_timeout`); ``None`` — every other caller — keeps this
    child's own :data:`_DAEMON_REFRESH_TIMEOUT_S`.

    THE CHILD'S PER-DAEMON MACHINE LINES come back as ``statuses`` (parsed
    from its ``daemon_report:`` lines, plus a synthetic ``failed`` for a
    daemon it announced but never completed — the killed-child case), so the
    update report can carry per-daemon outcomes without re-reading the human
    sentences.

    A PLATFORM IT CANNOT ADDRESS IS REPORTED, NOT SILENT (audit A24). The scan
    is ``~/Library/LaunchAgents``, so on Linux and Windows it finds nothing and
    this used to return an empty :class:`DaemonRefresh` — which prints nothing
    at all, and therefore reads in the upgrade summary as "there was nothing to
    do". What is true on those hosts is the opposite of reassuring: a systemd
    unit or a scheduled task written by an older build is still running the
    previous interpreter, which is exactly the drift this step exists to
    repair.

    THE RELAY'S LINUX UNIT IS NOW THE FIRST EXCEPTION (2026-10-11, stale-relay
    memo): when it is installed, the Linux branch below spawns this same
    new-wheel child, whose ``_linux_refresh_steps`` table carries the relay's
    own refresh (``network/relay.refresh_unit_if_stale`` — the unit migration
    and the proven-move restart; the drill showed a node's install moved while
    its relay kept advertising the previous build). The other daemons' units
    remain A24's follow-up: a unit/Task-XML rewrite is not the plist rewrite
    this child performs, and each needs its own installer's identity guard — so
    on a host with no relay unit what ships is still the sentence that says the
    refresh did not happen.

    THE ANNOUNCEMENT IS MADE *AFTER* THE SCAN, not instead of it. The scan is
    the module's own question ("which of our agents are installed") and it is
    consulted on every platform: gating the CALL on the platform made the
    function's own contract untestable off macOS, and four of this module's
    tests patch the scan and assert what the child was invoked with. What is
    platform-specific is the CONCLUSION drawn when the scan comes back empty,
    and that is where the branch belongs.

    THE SENTENCE NAMES NO DAEMON. The upgrade summary is parsed by tests that
    pin each refresh step's own output, and the mobile step must stay
    distinguishable from this one; an enumeration here also goes stale the
    moment a fifth supervised daemon exists.
    """
    name = "service daemons"
    installed = _installed_daemon_plists()
    if not installed:
        if not _DAEMONS_ARE_LAUNCHD_AGENTS:
            if not (
                _linux_relay_unit_installed()
                or _linux_restart_units_installed()
                or _secret_broker_socket_present()
            ):
                return DaemonRefresh(
                    name,
                    lines=(
                        "service daemons: not refreshed — this step rewrites launchd "
                        f"agents, which only macOS has (this host is {PLATFORM_LABEL}); "
                        "re-run each supervised daemon's own installer to move its "
                        "unit or task onto this build",
                    ),
                )
            # THE LINUX ARM (2026-10-11, stale-relay memo): the relay unit is
            # installed, so this host HAS a daemon this child can move — fall
            # through to the same new-wheel child the macOS scan spawns, and
            # let the child's platform step table pick the rows
            # (``_linux_refresh_steps``). The A24 sentence above stays for
            # every host that still has nothing this child may refresh.
        elif not _secret_broker_socket_present():
            from local_operator.wakes.install import goal_recovery_needs_refresh

            # A pre-index goal can be the only obligation on this machine.
            # Let the new build decide whether to arm it, even on --no-services.
            if not goal_recovery_needs_refresh():
                return DaemonRefresh(name)
    import subprocess

    invocation = _daemon_refresh_invocation()
    if invocation is None:
        return DaemonRefresh(
            name,
            warnings=(
                "warning: this interpreter vanished after the upgrade, so the "
                "installed daemons were not refreshed; run lop browser restart, "
                "lop mobile restart and lop tunnel restart to pick it up",
            ),
            statuses=_completed_statuses(name, ()),
        )
    argv, executable = invocation
    timeout = _bounded_timeout(_DAEMON_REFRESH_TIMEOUT_S, deadline)
    try:
        completed = subprocess.run(
            argv,
            executable=executable,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            # See ``_refresh_child_env``: the child hands a slow restart off before
            # this bound fires, so the kill below is reserved for a wedged child.
            env=_refresh_child_env(timeout, executable=executable, argv=argv),
        )
    except subprocess.TimeoutExpired as exc:
        # The kill is the bound working as designed; what must not happen is that it
        # is reported as an anonymous timeout. The killed child's captured output is
        # read for every daemon it announced but never completed (the machine lines
        # are the completion markers), so the line can name what may now be STOPPED
        # and the command that brings it back.
        return DaemonRefresh(
            name,
            warnings=(_bound_fired_sentence(exc.stdout, exc.stderr, bound=timeout),),
            statuses=_completed_statuses(name, _child_daemon_statuses(exc.stdout, exc.stderr)),
        )
    except Exception as exc:  # noqa: BLE001 — a failed repair must not fail the update
        warning = f"warning: could not refresh installed daemons: {exc}"
        return DaemonRefresh(name, warnings=(warning,), statuses=_completed_statuses(name, ()))
    lines = _result_lines(completed.stdout)
    statuses = _child_daemon_statuses(completed.stdout, completed.stderr)
    if completed.returncode != 0:
        tail = "\n".join(_result_lines(completed.stderr or completed.stdout))
        detail = tail.splitlines()[-1][:200] if tail else f"exit {completed.returncode}"
        warning = f"warning: could not refresh installed daemons: {detail}"
        return DaemonRefresh(
            name, warnings=(warning,), statuses=_completed_statuses(name, statuses)
        )
    warnings = _result_lines(completed.stderr)
    return DaemonRefresh(name, lines=lines, warnings=warnings, statuses=statuses)


def _mobile_daemon_refresh(result: MobileRefresh) -> DaemonRefresh:
    """The mobile bounce as a summary entry, in the sentences it always used.

    Moved out of the CLI's own printer unchanged, so the U1/U2 copy below lives
    in one place whatever prints it. The machine half (``statuses``) carries
    the bounce's outcome for the update report: ``refreshed`` for a restart,
    ``failed`` for a failure, ``unsupervised`` for a daemon no LaunchAgent
    owns; a daemon that is not installed at all stays out of the report.
    """
    if result.kind == "restarted":
        return DaemonRefresh(
            "mobile",
            lines=(*result.lines, "mobile daemon restarted — refresh the phone UI"),
            statuses=(DaemonStatus("mobile", "refreshed"),),
        )
    if result.kind == "restarting":
        # Not a warning and not "refresh the phone UI" yet: the bounce is still
        # running in the background. The child's own "still restarting" line is
        # in ``result.lines``; ``lop services status`` reports how it ended.
        return DaemonRefresh(
            "mobile",
            lines=result.lines,
            statuses=(DaemonStatus("mobile", "pending"),),
        )
    if result.kind == "already":
        # D3: the daemon's argv already named the generation `current` points at,
        # so the child left it alone. No "refresh the phone UI" line — nothing on
        # the phone changed — and the status is the vocabulary's own word for
        # "left alone, and that is not a failure".
        return DaemonRefresh(
            "mobile",
            lines=result.lines,
            statuses=(DaemonStatus("mobile", "already"),),
        )
    if result.kind == "failed":
        # U1: name the recovery, not just the failure — the update itself
        # succeeded, so the only action left is the bounce the update could
        # not perform.
        return DaemonRefresh(
            "mobile",
            warnings=(
                f"warning: mobile daemon did not restart: {result.error}; "
                "run lop mobile restart",
            ),
            statuses=(DaemonStatus("mobile", "failed"),),
        )
    if result.kind == "unsupervised":
        # U2: no LaunchAgent owns this daemon, so `lop mobile restart` is not
        # the fix — that path is launchd-only. The operator of a foreground
        # serve must stop and relaunch the process they started.
        return DaemonRefresh(
            "mobile",
            warnings=(
                "warning: a mobile daemon is running unsupervised; stop and "
                "relaunch the foreground lop mobile serve process to pick up the new UI",
            ),
            statuses=(DaemonStatus("mobile", "unsupervised"),),
        )
    return DaemonRefresh("mobile")


def _bound_label(seconds: float) -> str:
    """A bound, in the one spelling its reader can use.

    Whole seconds for every real bound — a stage-shortened bound is a float
    difference (``29.9999``), and a sentence is not the place to show that
    arithmetic (round 1 review, finding 5) — while a sub-second bound (only
    reachable from tests and synthetic deadlines) keeps two decimals so it does
    not collapse to ``0s``. ``60.0`` renders ``60s``, byte-for-byte what these
    sentences printed before the label became a function.
    """
    if seconds < 1.0:
        trimmed = f"{seconds:.2f}".rstrip("0").rstrip(".")
        return f"{trimmed}s"
    return f"{seconds:.0f}s"


def _stage_overrun_sentence(late: Sequence[str]) -> str:
    """The one warning a stage that blew its budget adds — with the remedy."""
    bound = _bound_label(_STAGE_DEADLINE_S)
    names = f" — the {', '.join(late)} had not returned" if late else ""
    return (
        f"warning: the daemon refresh stage did not finish within {bound}{names}; "
        "run `lop services status` to see what is still moving"
    )


def refresh_daemons_after_upgrade() -> list[DaemonRefresh]:
    """Every supervised daemon this build knows, refreshed with the NEW wheel.

    ONE STAGE, TWO CONCURRENT UNITS (2026-09-30 design): the services child
    (browser bridge, tunnel, wakes and network relay plists) and the mobile unit
    (this daemon's own plist, then its bounce) run AT THE SAME TIME, joined once
    under the :data:`_STAGE_DEADLINE_S` budget. The serial order between the two
    units is gone; what is kept is the per-daemon order that made that order
    load-bearing — every daemon's plist is current before that daemon is
    bounced — because each plist now has exactly ONE actor: the mobile unit
    refreshes its own plist before bouncing it, and the services child owns the
    other four. No daemon's plist is ever touched by two processes.

    "First" in the old sense is now "printed first": the list comes back
    ``[services, mobile, ...]`` whatever order the units finished in, so the
    summary's shape is stable across runs.

    THE DEADLINE SHORTENS THE UNITS' OWN BOUNDS; it does not add a second way
    for a child to die. Each unit receives it and runs its subprocess with
    ``min(own bound, remaining)`` (see :func:`_bounded_timeout`), so an expiry
    lands on the same kill-and-report path the child's own bound uses — sooner.
    A stage that blew the budget adds ONE warning naming the remedy.

    Never raises. A daemon that did not restart is a warning on a successful
    upgrade, which is the same disposition mobile has always had. An unexpected
    raise from either unit (a contract violation) is still caught and worded,
    rather than eating the other unit's outcome.

    This is the entry point ``lop update`` prints from. The TUI composes the two
    halves itself (:func:`refresh_service_daemons_after_upgrade` and
    :func:`refresh_mobile_after_upgrade`) because it renders the mobile outcome
    as its own notice with a token, before relaunching; both halves keep their
    standalone bounds, so that composition is unchanged by this stage.
    """

    # IMMUTABLE-ONLY SUCCESS IS STILL SUCCESS (2026-10-14, central-path wiring).
    # A generation install USED to short-circuit here, returning every supervised
    # unit `pending`. The caution rested on a fear a bounce disturbs owned
    # wake/monitor/browser/mobile/mesh work; the fact that retires it is that
    # SESSION RUNTIMES DETACH THEMSELVES — they are spawned with
    # ``start_new_session=True`` (``setsid``) and SIGHUP ignored, so a bounce of
    # the SUPERVISOR does not terminate them and they keep serving from their
    # immutable roots. NOTE WHAT THIS DOES AND DOES NOT REST ON: it is the CHILD's
    # own detachment, NOT any launchd courtesy. The generated plists carry NO
    # ``AbandonProcessGroup`` (grep the renderers), so launchd's default reaps a
    # same-process-group descendant when the job is booted out — a child that did
    # NOT setsid would be killed by the ``bootout``+``bootstrap`` bounce
    # (``launchd.reload_job``) or the ``kickstart -k`` (``restart_if_build_moved``)
    # this enables. RESIDUAL: any supervised unit whose child is not detached (see
    # ``tunnels/service.py``) loses that child on a bounce; the tunnel is
    # deliberately not detached because its cloudflared connector is the unit's
    # OWN child (its gateway dies with it, so it must go down with it), so it is
    # EXCLUDED from this continuity claim rather than a counterexample to it. The
    # per-unit repairs below already ran on the mutable path; the only thing that
    # stopped them on a generation install was that branch, so the two paths now
    # share this ONE body.
    #
    # CONTINUITY PER UNIT — disposition NAMED, and the bounded half tested (the
    # per-unit reconnect/in-flight rigs are a QA residual where noted):
    # browser bridge — on a replaced wire the backend returns EXTENSION_DISCONNECTED
    # + REPLACED_PHASE, the extension RECONNECTS, and an in-flight command is
    # DROPPED for the model to retry (no replay; a non-idempotent retry can
    # duplicate — a residual);
    # tunnel — the tunnel unit MANAGES its connector: on restart the old cloudflared
    # is killed by the unit's own teardown (``tunnels/service.py``'s finally
    # terminates+KILLs with a 5s bound) and a new one dials with the SAME token, so
    # no orphan and no duplicate. Its connector is deliberately NOT detached.
    # wakes supervisor — wake MOMENTS are persisted, so a restart defers them
    # (they fire after it returns);
    # network relay — on an epoch change ``_rehandshake_network`` sends net_bye +
    # close("epoch_stale") and the client RE-DIALS on backoff; queued slow ops are
    # CANCELLED (``_slow_pool.shutdown(cancel_futures=True)``) and a running slow-op
    # effect is DROPPED (not persisted), so this is at-least-once — a client-side
    # duplicate on retry is possible, bounded by the caller, NOT exactly-once.
    # The relay's worker-cancel/re-dial cycle is an UNEXERCISED QA residual here
    # (its rig — N concurrent slow ops on one link — was not built to a bounded
    # standard in this slice); the browser bridge's replaced-phase retry copy IS
    # tested (tests/unit/browser_bridge/test_backend.py), which is the one
    # representative path this slice proves at the model-facing boundary.
    #
    # The relay's reload fence is NOT applied here, reported rather than faked:
    # ``RelayServer.begin_reload/reload_blocker`` are methods of the RUNNING relay
    # object, and the restart runs in this repair CHILD, a different process with no
    # signal or control op reaching that admission gate. An IPC fence is out of
    # this slice; the relay restart is unchanged from the mutable path
    # (at-least-once for a handshake in flight, recovered by re-dial), and the fence
    # stays available to any IN-PROCESS caller.
    deadline = time.monotonic() + _STAGE_DEADLINE_S
    results: dict[str, DaemonRefresh] = {}

    def _run(key: str, label: str, unit: Callable[[], DaemonRefresh]) -> None:
        try:
            results[key] = unit()
        except Exception as exc:  # noqa: BLE001 — see the docstring's no-raise contract
            results[key] = DaemonRefresh(
                label,
                warnings=(f"warning: the {label} refresh failed unexpectedly: {exc}",),
                # A STATUS-LESS ENTRY IS NOT AN ABSENT ONE (review round 1, B3):
                # without this, the other unit's statuses were the whole report
                # and a half-measured stage could read as complete.
                statuses=(DaemonStatus(label, "failed"),),
            )

    def _services() -> None:
        _run(
            "services",
            "service daemons",
            lambda: refresh_service_daemons_after_upgrade(deadline=deadline),
        )

    def _mobile() -> None:
        _run(
            "mobile",
            "mobile",
            lambda: _mobile_daemon_refresh(refresh_mobile_after_upgrade(deadline=deadline)),
        )

    units = {
        "services child": threading.Thread(target=_services, name="lop-daemon-refresh-services"),
        "mobile half": threading.Thread(target=_mobile, name="lop-daemon-refresh-mobile"),
    }
    for thread in units.values():
        thread.start()
    for thread in units.values():
        thread.join(max(deadline - time.monotonic(), 0.0))
    # A unit is self-bounded by the deadline it was handed, so an unfinished
    # thread here is one whose child kill is still landing; join it out so the
    # stage owns no live thread and every outcome is reported. The join is a
    # wait, not a guard — both units are no-raise by contract.
    stragglers = [label for label, thread in units.items() if thread.is_alive()]
    for thread in units.values():
        if thread.is_alive():
            thread.join()

    out = [
        results.get("services", DaemonRefresh("service daemons")),
        results.get("mobile", DaemonRefresh("mobile")),
    ]
    if stragglers or time.monotonic() > deadline:
        out.append(
            DaemonRefresh("daemon refresh stage", warnings=(_stage_overrun_sentence(stragglers),))
        )
    return out


def _print_daemon_refreshes(refreshes: Sequence[DaemonRefresh]) -> None:
    """Report each daemon's outcome in the upgrade summary."""
    for refresh in refreshes:
        for line in refresh.lines:
            print(line)
        for warning in refresh.warnings:
            print(warning, file=sys.stderr)


def _repair_refusal() -> str | None:
    """Why this process must not rewrite the installed daemons, or ``None``.

    TWO QUESTIONS, and the second is the invariant this guard exists for: a
    repair may change how a daemon is NAMED, never WHICH INSTALL it runs.

    1. **Is this an installation at all?** An editable or unknown install is
       refused outright — that is the incident this guard came from, where a
       worktree venv rewrote the operator's four live plists to point at
       itself.
    2. **Is it the SAME installation the plists already run?** A durable
       install — a uv tool, pipx — IS the interpreter ``lop`` runs from, so it
       may repair what it owns. Anything else (a hand-made venv with a PyPI
       install, a second tool env) is refused unless its prefix is the prefix
       the installed plists already record, so that such a venv cannot repoint
       the operator's daemons at itself and then be deleted.

    Prefix equality, not path equality, is the test: a stale plist recording
    ``<prefix>/bin/python3`` and the branded shape recording
    ``<prefix>/bin/Local Operator`` are the SAME install.

    The generation layout adds a THIRD recorded shape — the stable shim
    (``<stable>/bin/python3``, whose ``parent.parent`` is the stable root rather
    than a venv) — and it never reaches this comparison: only a generation
    install renders it, a generation install is a uv tool, and a uv tool answers
    ``None`` above for the reason question 2 is about (it IS the installation
    ``lop`` runs from).
    """
    kind = install_kind()
    if kind in (InstallKind.EDITABLE, InstallKind.UNKNOWN):
        return (
            "installed daemons are only refreshed by an installed "
            "distribution; this is a source checkout, so nothing was touched"
        )
    if kind in (InstallKind.UV_TOOL, InstallKind.PIPX):
        return None

    mine = Path(sys.prefix).resolve()
    others: list[str] = []
    for path in _installed_daemon_plists():
        recorded = launchd.recorded_install_prefix(launchd.load(path))
        if recorded is not None and recorded != mine:
            others.append(f"{path.name} runs {recorded}")
    if others:
        return (
            f"the installed daemons belong to another installation "
            f"({'; '.join(others)}), so this one ({mine}) left them alone; "
            "upgrade from that installation to repair them"
        )
    return None


def _refresh_steps() -> tuple[tuple[str, str, Callable[[], launchd.PlistRefresh]], ...]:
    """The supervised daemons THIS CHILD walks ON MACOS, in the order it starts them.

    This is the macOS half of the platform table (:func:`_platform_refresh_steps`);
    Linux answers with :func:`_linux_refresh_steps`. Every rule below describes the
    macOS walk unchanged.

    Each entry carries the daemon's name as its own repair sentence prints it, the
    command that restores it, and the repair itself. The two words exist for ONE
    reader — :func:`_bound_fired_sentence`, which has to describe a daemon the
    process it describes is dead (see :data:`_PROGRESS_PREFIX`) — and they live
    here, beside the child that announces them, because the parent cannot know
    which daemon a killed child had reached and must not enumerate what another
    daemon would make stale.

    THE NETWORK RELAY JOINED THIS TABLE WITH THE DRILL'S FIX (2026-10-04, F6):
    its plist does not change when a generation moves, so its step is the one
    that asks the RUNNING PROCESS the second staleness question and restarts a
    relay left a generation behind (``network/relay.refresh_plist_if_stale``).

    THE MOBILE DAEMON IS DELIBERATELY NOT HERE (2026-09-30 design). Its plist is
    owned END TO END by the mobile unit (:func:`refresh_mobile_after_upgrade` →
    ``update --refresh-mobile``), which refreshes that plist and then bounces the
    daemon — one actor, so a rewrite and a bounce cannot race, and "plist before
    bounce" holds for that daemon by construction. A second writer here would
    ``bootout``/``bootstrap`` the same job the mobile unit is working on, which is
    the split the design names as what double-bounced this daemon on the measured
    run.

    THE STEPS RUN CONCURRENTLY (see :func:`daemons_refresh_command`), so this
    tuple's order is the order the child STARTS them and prints their
    announcements — not a serial walk.

    THE RECOVERY COMMANDS ARE THE INSTALLERS' OWN SPELLINGS, not new ones:
    ``launchd.reload_failure`` is handed each of them at that daemon's repair site,
    and `tests/unit/test_daemon_plist_refresh.py` pins this table against the same
    strings it holds for the failure sentences, so a moved verb has to be a
    decision in both.

    The imports are function-local for the reason this module repeats everywhere it
    touches an installer: the daemon modules pull in heavier stacks, and this
    module is imported by the TUI. In THIS process the cost is the point — it is a
    short-lived child whose whole job is the repair — but the module-level import
    is still paid by every session that never refreshes anything.
    """
    from local_operator.browser_bridge import install as browser_install
    from local_operator.network import relay as relay_install
    from local_operator.team_bridge.connector import install as connector_install
    from local_operator.tunnels import install as tunnel_install
    from local_operator.vpn import install as vpn_install
    from local_operator.wakes import install as wakes_install

    return (
        ("browser bridge", "lop browser install", browser_install.refresh_plist_if_stale),
        ("tunnel", "lop tunnel install", tunnel_install.refresh_plist_if_stale),
        ("wakes supervisor", "lop wake install", wakes_install.refresh_plist_if_stale),
        ("network relay", "lop network install", relay_install.refresh_plist_if_stale),
        # THE BRIDGE CONNECTOR JOINED FOR THE SAME REASON THE RELAY DID: its plist
        # is byte-identical across generations (the stable shim), so only the
        # second question moves it — and an always-on connector left on an old
        # build HOLDS the account's machine-wide lock, which refuses every
        # supervised start behind it (measured: seven days, 2,826 refusals).
        (
            "bridge connector",
            "lop team-bridge receiver install",
            connector_install.refresh_plist_if_stale,
        ),
        (
            "vpn supervisor",
            "lop vpn install",
            vpn_install.refresh_plist_if_stale,
        ),
        _SECRET_BROKER_STEP,
    )


#: The Linux systemd user units this child moves by RESTART ONLY (2026-11-17,
#: update-parity fix A): ``(name, unit, recovery, keeps_children)``.
#:
#: THE MEASURED GAP. node2 updated to 0.106.7 and its report said
#: ``central_services_complete: true`` while ``ps`` showed the wakes supervisor
#: on 0.102.2 and the browser bridge on 0.105.3. Every per-daemon refresher
#: answers ``unsupported`` off launchd (``wakes/install.refresh_plist_if_stale``,
#: ``browser_bridge/install.refresh_plist_if_stale``), and this table used to
#: carry the relay alone, so nothing on Linux ever asked those processes which
#: generation they run. ``unsupported`` maps to ``already``, which is how the
#: report came out "complete".
#:
#: NO UNIT REWRITE HERE, deliberately: each unit names the stable shim
#: (``procname.supervised_image``), which resolves ``current`` at exec, so a
#: restart alone re-executes the new build — the same "second staleness
#: question" ``launchd.restart_if_build_moved`` answers on macOS with a
#: ``kickstart -k``. Rewriting a unit stays each installer's job (audit A24),
#: because each needs its own identity guard before it may touch the file.
#:
#: ``keeps_children`` marks a unit whose main process STARTS CONVERSATIONS that
#: live in its cgroup (the wakes supervisor's wake-spawned runtimes; the bridge
#: connector's engaged sessions). Restarting such a unit is safe only under
#: ``KillMode=process`` — under systemd's default ``control-group`` a restart
#: SIGTERMs every one of those sessions (the #3028 M2 finding that made the
#: wakes renderer pin ``kill_mode="process"``). The LOADED value is read from the
#: manager, never the file: a unit rewritten without a ``daemon-reload`` still
#: stops with its old KillMode. The tunnel is ``False`` because its cloudflared
#: connector is the unit's own child and is meant to go down with it (see the
#: CONTINUITY block in :func:`refresh_daemons_after_upgrade`); the browser bridge
#: starts no children.
#:
#: KILLMODE IS NECESSARY, NOT SUFFICIENT (review R1-1, 2026-11-17). It keeps
#: SYSTEMD's signal off the children, but a main process that forwards its own
#: stop reaches them anyway. The wakes supervisor does exactly that: its stop
#: handler calls ``owned_runtimes.sweep(any_owner=True)``
#: (``wakes/supervisor.py``, the ``if stop_requested:`` block after the loop),
#: which SIGTERMs every wake-started runtime in the store. So the wakes row is
#: also gated on :data:`_UNIT_CHILD_CENSUS` — restarted only when that census
#: proves zero such runtimes. The bridge connector needs no census: its stop
#: (``team_bridge/connector/__main__.py`` ``_supervise``, ~line 499) only sets
#: an ``asyncio.Event``, lets the in-flight iteration finish or cancels it, and
#: exits; nothing under ``team_bridge/connector/`` signals another process
#: except ``reap.py``, which targets only an OLDER connector holding the store
#: lock. The sessions it engages (``wake.py`` → ``launch.engage_runtime``) are
#: therefore left running under ``KillMode=process``.
#:
#: The relay is not here: its own ``refresh_unit_if_stale`` also rewrites its
#: unit and owns that installer's guards.
_WAKES_UNIT = "local-operator-wakes.service"

_LINUX_RESTART_UNITS: tuple[tuple[str, str, str, bool], ...] = (
    ("browser bridge", "local-operator-browser.service", "lop browser install", False),
    ("tunnel", "lop-tunnel.service", "lop tunnel install", False),
    ("wakes supervisor", _WAKES_UNIT, "lop wake install", True),
    (
        "bridge connector",
        "local-operator-bridge-connector.service",
        "lop team-bridge receiver install",
        True,
    ),
    (
        "vpn supervisor",
        "local-operator-vpn.service",
        "lop vpn install",
        False,
    ),
)


def _wake_owned_runtime_count() -> int | None:
    """Wake-started runtimes a wakes-supervisor stop would end; ``None`` if unknown.

    Every config root, not just this process's: the refresh child cannot read
    which root the installed unit serves, and over-counting only defers.
    """
    from local_operator.wakes import owned_runtimes

    return owned_runtimes.count_owned(None)


def wake_children_deferral(count: int | None) -> str:
    """The one sentence both the update report and ``lop services status`` print.

    Shared so the two surfaces cannot drift (review R1-3: status used to print
    a static recovery that did not say why the update left the daemon). The
    recovery names the next move, not an override: ``lop services restart``
    takes the same guard, so it moves the supervisor only once they have ended.
    """
    if count is None:
        return (
            "left running because the wake-started conversations could not be counted "
            "(a restart would stop them); it moves on the next `lop update` or `lop "
            "services restart` that can count them"
        )
    noun = "conversation" if count == 1 else "conversations"
    return (
        f"{count} wake-started {noun} running; moves when they end — the next "
        "`lop update` or `lop services restart` after that"
    )


def kill_mode_deferral(unit: str, kill_mode: str, recovery: str) -> str:
    """Why a unit that keeps children was left, when its LOADED KillMode forbids a restart.

    Shared by the update report and ``lop services status`` (#4175 QA Q2): a
    wakes unit still on ``KillMode=control-group`` does NOT move when its
    conversations end, it needs its unit rewritten first. Status used to give
    the census sentence ("moves when they end") for it, which contradicted the
    report and named a recovery that never arrives. ``""`` (the manager did
    not answer) reads as ``unknown``, the same refusal the restart takes.
    """
    return (
        f"restarting {unit} under KillMode={kill_mode or 'unknown'} would stop the "
        f"conversations it started — run `{recovery}` to rewrite the unit, then `lop "
        "services restart`"
    )


def wakes_unit_kill_mode() -> str | None:
    """The wakes unit's LOADED ``KillMode`` as the restart gate reads it, or ``None``.

    ``None`` means the KillMode gate does not apply: not Linux, no unit file,
    or a unit this home cannot address (a redirected ``HOME``). That is the
    same set of cases where :func:`_systemd_restart_if_build_moved` never
    reaches its KillMode check, so status and report take the same branch.
    ``""`` means the unit is ours but the manager gave no answer, which the
    gate refuses as ``unknown``. Never raises: a status row is a report.
    """
    try:
        from local_operator import supervisors

        if not sys.platform.startswith("linux"):
            return None
        if not supervisors.systemd_unit_path(_WAKES_UNIT).exists():
            return None
        if not supervisors.systemd_unit_is_addressable(_WAKES_UNIT):
            return None
        return _systemd_show(supervisors.systemctl_user, _WAKES_UNIT).get("KillMode", "")
    except Exception:  # noqa: BLE001 — a status row must not fail the command
        logger.debug("wakes unit KillMode read failed", exc_info=True)
        return None


#: Unit → census of the conversations its main process would stop on SIGTERM.
#: Only units whose stop handler forwards the signal belong here (see the
#: KILLMODE block above :data:`_LINUX_RESTART_UNITS`).
_UNIT_CHILD_CENSUS: dict[str, Callable[[], int | None]] = {
    _WAKES_UNIT: _wake_owned_runtime_count,
}


def _linux_restart_units_installed() -> bool:
    """Is any of :data:`_LINUX_RESTART_UNITS` installed for this (real) home?

    The same cheap file probe as :func:`_linux_relay_unit_installed`, so the
    parent's Linux branch spawns the new-wheel child when THESE daemons exist
    even on a host with no relay unit. A redirected ``HOME`` finds nothing.
    """
    try:
        from local_operator import supervisors

        return sys.platform.startswith("linux") and any(
            supervisors.systemd_unit_path(unit).exists() for _, unit, _, _ in _LINUX_RESTART_UNITS
        )
    except Exception:  # noqa: BLE001 — a probe must not fail an upgrade
        return False


def _systemd_show(systemctl: Callable[..., Any], unit: str) -> dict[str, str]:
    """``systemctl --user show -p MainPID -p KillMode <unit>`` as a dict.

    ``{}`` on any failure: an unreadable manager answer is "no proof", and every
    caller declines on missing proof rather than guessing a pid.
    """
    shown = systemctl("show", "-p", "MainPID", "-p", "KillMode", unit)
    if getattr(shown, "returncode", 1) != 0:
        return {}
    fields: dict[str, str] = {}
    for line in str(getattr(shown, "stdout", "") or "").splitlines():
        key, sep, value = line.partition("=")
        if sep:
            fields[key.strip()] = value.strip()
    return fields


def _main_pid(fields: Mapping[str, str]) -> int | None:
    """The unit's MainPID, or ``None`` for a stopped unit (systemd says ``0``)."""
    try:
        pid = int(fields.get("MainPID", "0"))
    except ValueError:
        return None
    return pid if pid > 0 else None


def systemd_install_build_line(
    *,
    name: str,
    unit: str,
    recovery: str,
    restart_when_unproven: bool,
    systemctl: Callable[..., Any] | None = None,
    stale_of: Callable[[int], Path | None] | None = None,
    verdict_of: Callable[[int], bool | None] | None = None,
) -> launchd.InstallBuildCheck:
    """The Linux installers' build check after ``enable --now``.

    THE SAME TRAP AS THE MACOS "ALREADY CURRENT" BRANCH (field finding,
    2026-11-18): ``systemctl --user enable --now`` does not restart a unit that
    is already running, and the unit file names the stable shim, so a re-install
    after an upgrade left the old build serving.

    Answers the SAME :class:`launchd.InstallBuildCheck` as the macOS
    :func:`launchd.check_running_build_on_install`, so both platforms share the
    keyed ``cli.daemon_build`` copy and the same failure handling (review R1-2:
    a ``failed`` outcome fails the install, it is not an ordinary step).

    PROOF FIRST, via #4175's :func:`_systemd_restart_if_build_moved` reused
    UNCHANGED (the update path's behaviour is not this PR's to alter): it
    restarts on proven staleness and answers ``current`` otherwise. THAT
    ``current`` CONFLATES "proven current" WITH "could not read" (its two-state
    reader maps unreadable to not-stale; review R1-1), which on a pip/uv
    in-place install left the old process running in silence. So a ``current``
    is re-asked here with the tri-state reader: ``False`` stays silent; anything
    else restarts when the daemon can take an unrequested bounce
    (``restart_when_unproven`` — mobile, mirroring macOS) and otherwise answers
    ``unconfirmed``, whose step names ``recovery``.

    The collaborators are injectable so tests never reach a live user manager.
    """
    from local_operator import supervisors

    run = systemctl or supervisors.systemctl_user
    staleness = stale_of or stale_generation_of_process
    verdict_reader = verdict_of or generation_staleness_of_process
    # The mover's proof, captured on the way through: its ``restarted`` detail
    # is the generation, but its ``unverified`` detail is a sentence, and the
    # keyed step needs the bare generation either way.
    proven: list[Path] = []

    def stale_capture(pid: int) -> Path | None:
        found = staleness(pid)
        if found is not None:
            proven.append(found)
        return found

    moved = _systemd_restart_if_build_moved(
        name=name,
        unit=unit,
        recovery=recovery,
        keeps_children=False,
        systemctl=run,
        stale_of=stale_capture,
    )
    if moved.kind in {"restarted", "unverified"}:
        # ``unverified`` = a NEW MainPID whose build could not be read: the same
        # confirmation (a new process behind the unit) macOS's ``restarted``
        # rests on, so it gets the same line.
        generation = proven[0].name if proven else moved.detail
        return launchd.InstallBuildCheck(kind="restarted", recovery=recovery, generation=generation)
    if moved.kind in {"failed", "stale"}:
        # ``stale`` (a deferral) cannot arise with ``keeps_children=False``; if
        # it ever does, a needed restart did not happen, which is a failure.
        return launchd.InstallBuildCheck(kind="failed", recovery=recovery)
    if moved.kind != "current":
        # not-installed / not-addressable: the unit this install just enabled
        # is not one this home can address; the enable step already spoke.
        return launchd.InstallBuildCheck(kind="current", recovery=recovery)
    try:
        pid = _main_pid(_systemd_show(run, unit))
        if pid is None:
            # A stopped unit right after ``enable --now`` has no running build
            # to be stale; whatever stopped it is the install's health check's.
            return launchd.InstallBuildCheck(kind="current", recovery=recovery)
        if verdict_reader(pid) is False:
            return launchd.InstallBuildCheck(kind="current", recovery=recovery)
        # None (unreadable) or a late True (the pointer moved between the
        # mover's read and this one) is UNPROVEN, as on macOS.
        if not restart_when_unproven:
            return launchd.InstallBuildCheck(kind="unconfirmed", recovery=recovery)
        restarted = run("restart", unit, timeout=120)
        if getattr(restarted, "returncode", 1) != 0:
            return launchd.InstallBuildCheck(kind="failed", recovery=recovery)
        after = _main_pid(_systemd_show(run, unit))
        if after is None or after == pid:
            # No NEW process: the restart did not happen, whatever the exit
            # code said (the mover's and ``launchd._await_new_pid``'s rule).
            return launchd.InstallBuildCheck(kind="failed", recovery=recovery)
        return launchd.InstallBuildCheck(kind="restarted-unconfirmed", recovery=recovery)
    except Exception:  # noqa: BLE001 — an install's build probe never raises
        if restart_when_unproven:
            return launchd.InstallBuildCheck(kind="failed", recovery=recovery)
        return launchd.InstallBuildCheck(kind="unconfirmed", recovery=recovery)


def _systemd_restart_if_build_moved(
    *,
    name: str,
    unit: str,
    recovery: str,
    keeps_children: bool,
    systemctl: Callable[..., Any] | None = None,
    stale_of: Callable[[int], Path | None] | None = None,
    unit_installed: Callable[[str], bool] | None = None,
    addressable: Callable[[str], bool] | None = None,
    child_census: Callable[[], int | None] | None = None,
    verify_of: Callable[[int], bool | None] | None = None,
) -> launchd.PlistRefresh:
    """Restart ``unit`` when its RUNNING process is on a superseded generation.

    The Linux twin of ``launchd.restart_if_build_moved`` and the same reading:
    the generation is taken from the live process's own argv
    (:func:`stale_generation_of_process` on systemd's ``MainPID``), never from
    the unit file, which names the stable shim and is byte-identical across
    builds. It acts only on PROOF of staleness; an unreadable answer declines.

    Outcomes, all no-raise:

    * no unit / not addressable from this home → ``not-installed`` /
      ``not-addressable`` (silent, like every other refresher);
    * stopped, or not provably stale → ``current`` — a stopped unit is its
      installer's to start, not this refresh's;
    * stale but ``keeps_children`` and the LOADED ``KillMode`` is not
      ``process`` → ``stale`` with the reason (the restart would stop the
      conversations it started; the rolling-no-kill contract forbids that);
    * stale, and ``child_census`` (a unit whose main process forwards its stop
      to the conversations it started) counts any, or cannot count →
      ``stale`` with :func:`wake_children_deferral`'s reason (review R1-1);
    * restarted and the new MainPID is PROVABLY current (``verify_of`` is the
      tri-state reader and must answer ``False``) → ``restarted``;
    * restarted onto a new MainPID whose build cannot be read → ``unverified``
      (reported pending, never counted as moved; review R1-2);
    * restart refused, or the new process is still on an old build →
      ``failed`` naming the recovery.

    The collaborators are injectable so the unit tests can stub systemd and the
    process inventory without reaching the developer's live user manager.
    """
    from local_operator import supervisors

    run = systemctl or supervisors.systemctl_user
    staleness = stale_of or stale_generation_of_process
    installed = unit_installed or (lambda u: supervisors.systemd_unit_path(u).exists())
    reachable = addressable or supervisors.systemd_unit_is_addressable
    try:
        if not installed(unit):
            return launchd.PlistRefresh(name=name, kind="not-installed")
        if not reachable(unit):
            return launchd.PlistRefresh(name=name, kind="not-addressable")
        fields = _systemd_show(run, unit)
        pid = _main_pid(fields)
        if pid is None:
            return launchd.PlistRefresh(name=name, kind="current")
        stale = staleness(pid)
        if stale is None:
            return launchd.PlistRefresh(name=name, kind="current")
        kill_mode = fields.get("KillMode", "")
        if keeps_children and kill_mode != "process":
            return launchd.PlistRefresh(
                name=name,
                kind="stale",
                detail=f"left on {stale.name}: {kill_mode_deferral(unit, kill_mode, recovery)}",
            )
        if child_census is not None:
            # Read-only and taken LAST, right before the restart, so the window in
            # which a wake can start a conversation the restart would end is as
            # short as this code can make it. Unknown (``None``) defers like a
            # positive count: the asymmetry is a stale daemon vs a killed turn.
            running = child_census()
            if running != 0:
                return launchd.PlistRefresh(
                    name=name,
                    kind="stale",
                    detail=f"left on {stale.name}: {wake_children_deferral(running)}",
                )
        restarted = run("restart", unit, timeout=120)
        if getattr(restarted, "returncode", 1) != 0:
            return launchd.PlistRefresh(
                name=name,
                kind="failed",
                detail=(
                    f"systemctl could not restart {unit}: "
                    f"{supervisors.translate_systemctl_error(getattr(restarted, 'stderr', ''))}"
                    f" — run `{recovery}`"
                ),
            )
        after = _main_pid(_systemd_show(run, unit))
        verdict = (verify_of or generation_staleness_of_process)(after) if after else True
        if after is None or after == pid or verdict is True:
            # A restart that brought no NEW process onto the current build is
            # not a move, whatever systemctl's exit code said.
            return launchd.PlistRefresh(
                name=name,
                kind="failed",
                detail=(
                    f"restarted {unit} but it is not running the new build "
                    f"(MainPID {after or 'none'}) — run `{recovery}`"
                ),
            )
        if verdict is None:
            # A NEW pid whose build cannot be read is not proof of a move (review
            # R1-2): the two-state reader maps "unreadable" to "not stale", which
            # would have counted it as restarted. The shim makes the new build
            # likely, but the report claims only what was read.
            return launchd.PlistRefresh(
                name=name,
                kind="unverified",
                detail=(
                    f"restarted {unit} (was on {stale.name}) but could not read which "
                    f"build MainPID {after} runs — check `lop services status`"
                ),
            )
        return launchd.PlistRefresh(name=name, kind="restarted", detail=stale.name)
    except Exception as exc:  # noqa: BLE001 — a refresher never raises
        return launchd.PlistRefresh(name=name, kind="failed", detail=f"{exc} — run `{recovery}`")


def _linux_refresh_steps() -> tuple[tuple[str, str, Callable[[], launchd.PlistRefresh]], ...]:
    """The Linux child's step table: the relay's unit plus every restart-only unit.

    The relay keeps its own refresher (it rewrites its unit too; 2026-10-11
    stale-relay memo). The daemons in :data:`_LINUX_RESTART_UNITS` joined on
    2026-11-17 (see that table for the measured gap); each step is gated on its
    unit FILE so a host without that daemon has no row for it, and
    :func:`_systemd_restart_if_build_moved` re-answers addressability itself.
    """
    from local_operator import supervisors

    steps: list[tuple[str, str, Callable[[], launchd.PlistRefresh]]] = []
    if _linux_relay_unit_installed():
        from local_operator.network import relay as relay_install

        steps.append(("network relay", "lop network install", relay_install.refresh_unit_if_stale))
    for name, unit, recovery, keeps_children in _LINUX_RESTART_UNITS:
        if not supervisors.systemd_unit_path(unit).exists():
            continue

        def step(
            name: str = name,
            unit: str = unit,
            recovery: str = recovery,
            keeps: bool = keeps_children,
        ) -> launchd.PlistRefresh:
            return _systemd_restart_if_build_moved(
                name=name,
                unit=unit,
                recovery=recovery,
                keeps_children=keeps,
                child_census=_UNIT_CHILD_CENSUS.get(unit),
            )

        steps.append((name, recovery, step))
    # Unconditional, like the macOS row: the broker is not a systemd unit (it is
    # spawned on demand), so there is no unit file to gate on, and the step
    # answers "current" by itself when no broker is running.
    steps.append(_SECRET_BROKER_STEP)
    return tuple(steps)


def _refresh_secret_broker() -> launchd.PlistRefresh:
    """Roll the secret broker onto this child's build, or say exactly why not.

    WHY THE BROKER JOINED THE REFRESH TABLES (2026-11-21). It used to be
    report-only on the theory that "it moves when it idles out" — false on any
    node with a long-lived serve runtime, because the broker never idles out
    while a session is registered (node2: 7+ days on 0.102.2). This child runs
    on the NEW generation's interpreter, so ``secrets.roll.roll_broker`` starts
    the successor from the new build; one step here covers the head and every
    mesh node, each rolling only its own broker (security R6).

    The vocabulary maps onto the existing outcome kinds so the report and
    ``_reconcile_with_processes`` need nothing new: ``rolled`` → ``restarted``
    (→ refreshed); ``already`` → ``current``; ``deferred`` → ``stale`` (→
    ``pending`` WITH the deferral reason, which reconcile keeps); ``failed`` →
    ``failed``; a rolled broker whose old process did not exit → ``unverified``.
    """
    try:
        from local_operator.secrets.roll import roll_broker

        result = roll_broker(None)
    except Exception as exc:  # noqa: BLE001 — a refresher never raises
        return launchd.PlistRefresh(name="secret broker", kind="failed", detail=str(exc))
    return _broker_roll_refresh(result)


def _secret_broker_socket_present() -> bool:
    """Is there a broker socket the refresh child's "secret broker" step could roll?

    The child is otherwise spawned only for installed plists/units, and a host
    with a long-lived session but no supervised daemon still has a broker that
    never idles out. A FILE check, deliberately, not a connection: this runs in
    the updating parent, and the child's roll asks the broker itself.
    """
    try:
        from local_operator.secrets.protocol import socket_path

        return socket_path(None).exists()
    except Exception:  # noqa: BLE001 — a gate input, never a failure
        return False


def _broker_roll_refresh(result: Any) -> launchd.PlistRefresh:
    """``RollResult`` → ``PlistRefresh`` (see :func:`_refresh_secret_broker`)."""
    name = "secret broker"
    if result.status == "rolled":
        if result.warning:
            return launchd.PlistRefresh(name=name, kind="unverified", detail=result.warning)
        return launchd.PlistRefresh(
            name=name, kind="restarted", detail=f"pid {result.old_pid}, now pid {result.new_pid}"
        )
    if result.status == "deferred":
        return launchd.PlistRefresh(name=name, kind="stale", detail=result.reason)
    if result.status == "failed":
        return launchd.PlistRefresh(
            name=name,
            kind="failed",
            detail=f"{result.reason}; the running broker was left in place",
        )
    return launchd.PlistRefresh(name=name, kind="current")


#: The one row both platform tables carry: (name, recovery, step). The name is
#: ``services._DAEMON_MODULES``'s, so a stale-process row and this step's status
#: reconcile by name.
#: The repair is looked up BY NAME at call time (the lambda) so a test can
#: replace ``_refresh_secret_broker`` without a live broker roll.
_SECRET_BROKER_STEP: tuple[str, str, Callable[[], launchd.PlistRefresh]] = (
    "secret broker",
    "lop secret broker restart",
    lambda: _refresh_secret_broker(),
)


def _platform_refresh_steps() -> tuple[tuple[str, str, Callable[[], launchd.PlistRefresh]], ...]:
    """THE PLATFORM STEP TABLE: which daemons THIS child walks on THIS host.

    The macOS table is :func:`_refresh_steps` unchanged; Linux answers with
    :func:`_linux_refresh_steps`. The shape (name, recovery, repair) is
    platform-invariant so ``daemons_refresh_command`` — its announcements, its
    machine lines, and the parent's kill attribution — stays one
    implementation.
    """
    if _DAEMONS_ARE_LAUNCHD_AGENTS:
        return _refresh_steps()
    return _linux_refresh_steps()


def _refresh_announcement(name: str, recovery: str) -> str:
    """The line that makes a killed child's position knowable (see the constant)."""
    return f"{_PROGRESS_PREFIX}{name}{_PROGRESS_SEPARATOR}{recovery}"


def _text(value: object) -> str:
    """``str`` from whatever the child's captured stream handed over.

    BYTES, measured rather than assumed: ``subprocess.run`` re-raises
    ``TimeoutExpired`` with the killed child's output even under ``text=True``, and
    that output arrives as bytes (CPython 3.14, macOS). One adapter here rather
    than a shape every reader has to remember — the same reason
    ``launchd._text`` exists on the other side of this call.
    """
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return value if isinstance(value, str) else ""


def _result_lines(value: object) -> tuple[str, ...]:
    """A stream's real output, with the machine lines dropped.

    A healthy upgrade must print exactly what it printed before announcements
    existed: the per-daemon ``refreshing:`` lines are how a KILLED child is
    attributed, and the ``daemon_report:`` lines are the completion markers and
    the report's per-daemon source — neither is a line the operator asked to read
    on every upgrade. Dropping our own markers is not swallowing a warning — the
    daemon's own ``warning:`` lines are untouched.
    """
    return tuple(
        line
        for line in _text(value).splitlines()
        if line.strip()
        and not line.startswith(_PROGRESS_PREFIX)
        and not line.startswith(_DAEMON_REPORT_PREFIX)
    )


def _in_flight_daemons(
    *streams: object,
) -> tuple[tuple[str, str], ...]:
    """``((name, recovery), ...)`` of every daemon announced but not completed.

    ONE DAEMON ON A SERIAL CHILD, SEVERAL NOW: the repairs run concurrently, so
    a kill can land with more than one in flight and the sentence must name all
    of them rather than the newest. An announcement precedes a daemon's repair
    and a ``daemon_report:`` line follows it (the completion marker), so the
    in-flight set is announced minus completed, in announcement order.

    Both streams are read because the marker is written to stdout and a wedged
    child may have been killed mid-write; a half-written marker is rejected
    rather than reported (a partial daemon name would be a sentence about the
    wrong thing).
    """
    announced: dict[str, str] = {}
    completed: set[str] = set()
    for stream in streams:
        for line in _text(stream).splitlines():
            if line.startswith(_PROGRESS_PREFIX):
                daemon, separator, recovery = line[len(_PROGRESS_PREFIX) :].partition(
                    _PROGRESS_SEPARATOR
                )
                if separator and daemon.strip() and recovery.strip():
                    announced.setdefault(daemon.strip(), recovery.strip())
            elif line.startswith(_DAEMON_REPORT_PREFIX):
                payload = _report_payload(line)
                name = payload.get("name") if payload is not None else None
                if isinstance(name, str) and name:
                    completed.add(name)
    return tuple(
        (daemon, recovery) for daemon, recovery in announced.items() if daemon not in completed
    )


def _bound_fired_sentence(*streams: object, bound: float | None = None) -> str:
    """The upgrade's line for a refresh the bound had to kill.

    Takes the killed child's captured STREAMS rather than the exception, the way
    :func:`_in_flight_daemons` does: this module imports ``subprocess`` inside the
    functions that use it, so an annotation naming the exception type would be a
    name this module does not carry (and flake8 says so). ``bound`` is the bound
    that actually fired — a stage-driven child runs under ``min(own bound,
    remaining stage budget)`` — and defaults to this child's own
    :data:`_DAEMON_REFRESH_TIMEOUT_S`, because a sentence claiming ``60s`` when
    the deadline fired at 30 would be wrong about the one number it exists to
    report.

    TWO SENTENCES — the single-daemon one is the historical shape and stays
    byte-for-byte, and the multi-daemon one is what concurrent repairs make
    possible. Neither may claim more than is known. A child that had announced a
    daemon was mid-repair when it died is the one worth naming: a ``bootout``
    that already landed is not undone by the kill, so THAT daemon may be down, and
    it may not (its own repair may have been the no-op kind) — which is the
    difference the sentence has to carry, because its reader is deciding whether
    to touch anything.

    The recovery command is the child's, carried in the announcement, so these
    sentences stay true when another daemon exists. All of them name a command
    rather than leaving the operator to find one: the whole point of the failure is
    that a daemon is STOPPED, and 0.61.4's own reload failure already names one.
    """
    effective = _DAEMON_REFRESH_TIMEOUT_S if bound is None else bound
    label = _bound_label(effective)
    in_flight = _in_flight_daemons(*streams)
    if not in_flight:
        return (
            f"warning: the daemon refresh did not finish within {label} and was stopped; "
            "a daemon whose LaunchAgent had to be rewritten may now be STOPPED — run "
            "each daemon's installer (`lop browser install`, `lop tunnel install`, "
            "`lop wake install`) to bring it back"
        )
    if len(in_flight) == 1:
        daemon, recovery = in_flight[0]
        return (
            f"warning: the daemon refresh did not finish within {label} and was stopped "
            f"while the {daemon} daemon was being repaired; if that daemon's LaunchAgent "
            f"had to be rewritten it is now STOPPED — run `{recovery}` to bring it back"
        )
    names = ", ".join(daemon for daemon, _recovery in in_flight)
    commands = ", ".join(f"`{recovery}`" for _daemon, recovery in in_flight)
    return (
        f"warning: the daemon refresh did not finish within {label} and was stopped while "
        f"the {names} daemons were being repaired; if any of their LaunchAgents had to "
        f"be rewritten those daemons may now be STOPPED — run {commands} to bring them back"
    )


#: How a plist repair's outcome words itself in the report's fixed vocabulary
#: (see :data:`DaemonStatusKind`). ``"already"`` is the bucket for "this stage
#: left it alone and that is not a failure" — already current, absent,
#: unaddressable from here, on a platform with no LaunchAgent, or deliberately
#: left stopped — because the vocabulary has no word for those distinctions and
#: a warning would cry wolf on a machine where nothing is wrong. A kind this
#: table does not know is left OUT of the report rather than forced into a word
#: that would be wrong.
_PLIST_STATUS: dict[str, DaemonStatusKind] = {
    "repaired": "refreshed",
    "restarted": "refreshed",
    "revived": "refreshed",
    "current": "already",
    "left-stopped": "already",
    "unsupported": "already",
    "not-addressable": "already",
    "not-installed": "already",
    "failed": "failed",
    # LEFT RUNNING ON AN OLD BUILD, ON PURPOSE (2026-11-17): the repair proved the
    # running process is a superseded generation but a rule forbade the move (a
    # unit that would stop the conversations it started). ``pending`` rather than
    # ``failed`` because nothing was attempted and nothing broke; the outcome's
    # detail rides out as the status's ``reason`` so the report says why.
    "stale": "pending",
    # RESTARTED, BUILD UNREAD (review R1-2): a new process exists but its
    # generation could not be read, so the move is not claimed. ``pending``, not
    # ``refreshed``; the detail rides out as the reason like ``stale``'s.
    "unverified": "pending",
}

# ``pending`` is accepted from a child since the slow-restart hand-off: a daemon
# the child reports pending was handed to its background worker, and must not be
# read as announced-but-killed (which :func:`_child_daemon_statuses` words
# ``failed``).
_STATUS_KINDS = frozenset({"refreshed", "already", "failed", "unsupervised", "pending"})


def _plist_status(kind: str) -> DaemonStatusKind | None:
    """The report status for one repair outcome, or ``None`` for unknown kinds."""
    return _PLIST_STATUS.get(kind)


def _daemon_report_line(name: str, status: str, reason: str = "") -> str:
    """The child's per-daemon machine line — completion marker and report source.

    ``status`` is normally one of :data:`DaemonStatusKind`; the raw outcome kind
    rides through for kinds the report vocabulary does not map (see
    :func:`_plist_status`), where the line's job is the COMPLETION MARKER and the
    status is deliberately declined by the parser rather than forced into a word
    that would be wrong.
    """
    # ``reason`` only when there is one, so a healthy run's lines stay
    # byte-identical to the shape every earlier parent parses.
    fields: dict[str, str] = {"name": name, "status": status}
    if reason:
        fields["reason"] = reason
    payload = json.dumps(fields, separators=(",", ":"))
    return f"{_DAEMON_REPORT_PREFIX}{payload}"


def _report_payload(line: str) -> dict[str, object] | None:
    """The dict behind a ``daemon_report:`` line, or ``None`` if malformed."""
    try:
        payload = json.loads(line[len(_DAEMON_REPORT_PREFIX) :])
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def _parse_daemon_reports(*streams: object) -> tuple[DaemonStatus, ...]:
    """Every ``daemon_report:`` line in the captured streams, as statuses.

    First spelling per daemon wins (one child prints one line per daemon per
    run); a malformed line or an unknown status is ignored rather than worded —
    the machine channel must not turn a mangled line into a daemon verdict.
    """
    found: dict[str, DaemonStatusKind] = {}
    reasons: dict[str, str] = {}
    for stream in streams:
        for line in _text(stream).splitlines():
            if not line.startswith(_DAEMON_REPORT_PREFIX):
                continue
            payload = _report_payload(line)
            if payload is None:
                continue
            name = payload.get("name")
            status = payload.get("status")
            if (
                isinstance(name, str)
                and name
                and isinstance(status, str)
                and status in _STATUS_KINDS
                and name not in found
            ):
                found[name] = status  # type: ignore[assignment]  # checked against _STATUS_KINDS
                reason = payload.get("reason")
                reasons[name] = reason if isinstance(reason, str) else ""
    return tuple(
        DaemonStatus(name, status, reasons.get(name, "")) for name, status in found.items()
    )


def _child_daemon_statuses(*streams: object) -> tuple[DaemonStatus, ...]:
    """A refresh child's per-daemon statuses: completed lines plus killed ones.

    A daemon the child ANNOUNCED but never completed gets a synthetic
    ``failed``: the kill may have left its LaunchAgent mid-rewrite, and the
    sentence naming the recovery rides the same entry's warnings.
    """
    completed = _parse_daemon_reports(*streams)
    done = {status.name for status in completed}
    killed = tuple(
        DaemonStatus(daemon, "failed")
        for daemon, _recovery in _in_flight_daemons(*streams)
        if daemon not in done
    )
    return completed + killed


def daemons_refresh_command() -> int:
    """``lop update --refresh-daemons``: the repair, run under the NEW wheel.

    Internal, and spawned by :func:`refresh_service_daemons_after_upgrade`
    rather than invoked by hand (it is reachable by hand for a machine whose
    upgrade predates this fix). Prints one line per daemon that CHANGED and one
    warning per daemon that could not be repaired; silent when everything is
    already current, because that is the normal state of a machine and this runs
    on every upgrade. It also ANNOUNCES each daemon before it repairs it: the
    parent drops that line from a healthy run's summary and reads the last one out
    of a killed child's output — see :data:`_PROGRESS_PREFIX` for why the child has
    to be the one to say it.

    The installer imports are function-local: ``mobile.install`` imports the
    Starlette daemon, and this module is imported by the TUI, so a module-level
    import would put the web stack in every session. In THIS process that cost
    is correct — it is a short-lived child whose entire job is the repair.

    RUNS ONLY FROM AN INSTALLED DISTRIBUTION, which is the same refusal
    ``perform_upgrade`` makes for the upgrade itself, applied at the point that
    WRITES. A source checkout must never rewrite an installed daemon: the
    ``Program`` these plists record is an INTERPRETER, so a repair from a
    worktree points the operator's daemons at that worktree's own venv —
    reproduced exactly that way during this change's development, from a
    worktree, against the live LaunchAgents (all four were restored afterwards).
    The visible entry points cannot reach this state (an editable install is
    refused before the refresh), but the hidden flag can, and the guard belongs
    where the writing happens rather than in the caller.
    """
    refusal = _repair_refusal()
    if refusal is not None:
        # A refusal is printed rather than silent: it is the difference between
        # "nothing needed repairing" and "this process is not allowed to".
        print(f"warning: {refusal}", file=sys.stderr)
        return 0
    # The parent is the PRE-upgrade build: on the first upgrade introducing a
    # signed launcher its installer can only plant the old shim. Reconcile from
    # this new-wheel child before any plist chooses its Program. The install
    # mutation lock serializes this with the independently owned mobile child.
    if _HOST_IS_MACOS:
        ensure_daemon_image()
    if sys.platform == "darwin":
        # Before the daemons, and independent of them: it touches only idle
        # legacy episode jobs (see the sweep for every guard).
        # A developer log line, not printed output: the update summary stays what
        # it was, and only a machine that had leftovers has anything to record.
        for removed in _sweep_legacy_episode_plists():
            logger.info("removed leftover episode job %s", removed.name)
    steps = _platform_refresh_steps()
    # ONE LOCK AROUND THE CHILD'S OUTPUT. The repairs run in threads, and an
    # interleaved announcement would read as two half lines — the parent parses
    # these lines back to attribute a killed child, and a mangled one names the
    # wrong daemon.
    lock = threading.Lock()

    def run_step(name: str, recovery: str, refresh: Callable[[], launchd.PlistRefresh]) -> None:
        # BEFORE the repair, and FLUSHED: this process can be killed at the parent's
        # bound with a bootout already issued, and this line is the only record of
        # which daemon that was (see `_PROGRESS_PREFIX`). Unflushed it would sit in
        # a pipe buffer that dies with us.
        with lock:
            print(_refresh_announcement(name, recovery), flush=True)
        try:
            # Every one of these is no-raise by contract; the guard is belt to
            # that suspenders, because in a THREAD an unexpected raise would
            # print a traceback and lose the daemon's machine line — one bad
            # daemon must not eat the other two's outcomes either way.
            outcome = refresh()
        except Exception as exc:  # noqa: BLE001 — see above
            outcome = launchd.PlistRefresh(name=name, kind="failed", detail=str(exc))
        line = outcome.summary()
        warning = outcome.warning()
        status = _plist_status(outcome.kind)
        with lock:
            if line:
                print(line)
            if warning:
                print(warning, file=sys.stderr)
            # The machine line is printed for EVERY step that completed — it is
            # the completion marker the parent's kill attribution reads, and the
            # report's per-daemon source. A kind the report vocabulary does not
            # know (a fifth ``PlistRefreshKind`` some future build adds) rides out
            # with its RAW spelling: the report DECLINES it (non-claiming; the
            # parser ignores unknown statuses), but the marker still proves the
            # repair FINISHED — printing nothing would leave the parent
            # synthesizing a false ``failed`` for a daemon that completed
            # (round 1 review, finding 4).
            print(
                _daemon_report_line(
                    name,
                    status or outcome.kind,
                    outcome.detail if outcome.kind in ("stale", "unverified") else "",
                ),
                flush=True,
            )

    threads = [
        threading.Thread(target=run_step, args=step, name=f"lop-daemon-repair-{index}")
        for index, step in enumerate(steps)
    ]
    for thread in threads:
        thread.start()
    # Joined with no timeout: each repair carries its own internal bounds
    # (launchctl timeouts, the reload helpers' deadlines), and this child's
    # whole-run bound is the PARENT's — the kill it can cause is exactly the
    # one the announcements above exist to attribute.
    for thread in threads:
        thread.join()
    return 0


def _run_daemon_repair(*, services_only: bool) -> int:
    """``lop update --refresh-daemons``: the repair, and the mobile half with it.

    TWO CALLERS WITH ONE DIFFERENCE, which is what the flag carries. An UPGRADE
    spawns the child that runs :func:`daemons_refresh_command` and then bounces the
    mobile daemon itself (:func:`refresh_daemons_after_upgrade`, and the TUI's own
    composition), so its child must not bounce it too — that is the double restart
    review round 1 (R4) removed, and the child is told with ``--services-only``. A
    HAND RUN has no caller to do it, so it does both halves, which is exactly what an
    upgrade does; without that, a stale mobile daemon is skipped here while the other
    three move (review round 2, MINOR-2).

    The mobile half is asked whether the daemon is already on the current build
    (D3, ``mobile_refresh_command``): a hand run reaches the same gate an upgrade
    does, so a repair on a current daemon reports it and does not bounce it.

    A REFUSED REPAIR BOUNCES NOTHING (``_repair_refusal``, evaluated here because the
    child reports a refusal as a printed warning and exit 0, which the caller cannot
    tell from "nothing needed repairing"). A repair that is not allowed to rewrite a
    plist must not restart the operator's daemon as a consolation.

    NO REPORTS ON THIS FLAG'S STDOUT, DELIBERATELY. This command is spawned by
    :func:`refresh_daemons_after_upgrade` with its stdout as a LINE PROTOCOL —
    ``refreshing:`` announcements and ``daemon_report:`` results — which the
    parent parses and re-emits as the update's summary; the parent also copies
    the child's last line into its one-line failure sentence. A machine report
    here would be a third protocol on that channel and could be spliced into a
    human sentence. The failure is not silent: every exit code is turned into a
    ``daemons[].status`` row by the parent, and an update that then continues
    reports it (``central_services_complete`` false, reason named). The report
    belongs to the update run, and that is where it is emitted.
    """
    code = daemons_refresh_command()
    if services_only or _repair_refusal() is not None:
        return code
    mobile = refresh_mobile_after_upgrade()
    _print_daemon_refreshes([_mobile_daemon_refresh(mobile)])
    # A FAILED mobile half fails the hand run. Only a hand run gets here (every
    # parent passes ``--services-only``, v0.103.0 included), and since the
    # hand-off that run is a background worker whose exit code is the record
    # ``lop services status`` reads: exiting 0 over a mobile timeout made it say
    # "ok" (PR #4004 QA Q2). ``restarting`` is not a failure — the nested child
    # handed the bounce to its own watchdog, which records it as its own run.
    return code or (1 if mobile.kind == "failed" else 0)


def mobile_refresh_command() -> int:
    """``lop update --refresh-mobile``: this daemon's plist and its bounce, one actor.

    The CHILD half of :func:`refresh_mobile_after_upgrade` (and, through it, of
    the TUI's own composition). It runs under the NEW wheel because the plist
    must be rendered by the build the installer just wrote — the parent process
    still holds the pre-upgrade modules in memory, and a repair rendered by them
    is a no-op wearing the costume of a fix.

    ONE OWNER FOR PLIST + BOUNCE (2026-09-30 design): the rewrite and the bounce
    must not split across actors — a bounce that lands before the rewrite
    restarts the previous definition, and the split double-bounced this daemon
    on the measured run. Refreshing here FIRST also keeps the per-daemon order
    the old serial composition bought ("every daemon's plist before that daemon's
    bounce") now that the plist child runs concurrently with this one.

    ONE BOUNDED RETRY, for the measured failure mode: the bounce's ``kickstart``
    was refused once because a concurrent repair wave had the job mid-bootout,
    and nothing retried it (2026-09-30; the relay recovered only when a foreign
    wave arrived ~4 minutes later). One retry after :data:`_MOBILE_RETRY_DELAY_S`
    rides out exactly that window; the parent's subprocess bound still bounds the
    whole child.

    A REFUSED REPAIR BOUNCES NOTHING — the same guard, asked in the same place,
    as :func:`daemons_refresh_command`; the PARENT asks it too, before spawning
    (so no product flow maps this child's refusal-rc-0 onto a claim), and this
    guard is what covers a direct run of the hidden flag.

    Exit code: 0 when the refresh did not FAIL (a ``current``, ``repaired`` or
    ``not-addressable`` outcome) and the bounce succeeded — or was skipped because
    the daemon was already on the current generation; 1 when either half did — the
    last stderr line is what the parent's failure sentence carries.

    NO REPORT LINE, for the same protocol reason as :func:`_run_daemon_repair`:
    this command IS a child of :func:`refresh_mobile_after_upgrade`, whose
    stdout carries ``daemon_report:`` lines and whose last stderr line becomes
    the parent's failure sentence. The parent turns this exit into
    ``daemons[].status = "failed"``, which is the machine-readable trace the
    update's own report carries.
    """
    refusal = _repair_refusal()
    if refusal is not None:
        print(f"warning: {refusal}", file=sys.stderr)
        return 0
    # This child can race the services child, or run without it. Plant from the
    # newly installed wheel here too, before mobile renders its own plist; the
    # old updater cannot know about newly introduced machine-level artifacts.
    if _HOST_IS_MACOS:
        ensure_daemon_image()
    from local_operator.mobile import install as mobile_install

    outcome = mobile_install.refresh_plist_if_stale()
    # The line the plist child used to print for this daemon; surfaced by the
    # parent through MobileRefresh.lines so a stale-LaunchAgent repair still
    # reaches the summary.
    line = outcome.summary()
    if line:
        print(line)
    refresh_failed = outcome.kind == "failed"
    warning = outcome.warning()
    if warning:
        print(warning, file=sys.stderr)

    # ALREADY THERE IS NOT A BOUNCE (D3). Once `lop update` moves the supervised
    # units on every run, every no-op update check reaches this child, and an
    # unconditional bounce would drop the phone's connection each time. The gate is
    # asked HERE rather than in the parent because the parent is the SUPERSEDED
    # build: skipping the spawn there would also skip the plist repair above. It is
    # asked only on a ``current`` plist outcome — a ``repaired`` one has just
    # rewritten this job's definition, where the bounce is what starts it.
    #
    # TRI-STATE, read exactly as `generation_staleness_of_process` documents it:
    # ``False`` means both the daemon's own generation and `current` were READ and
    # match; ``True`` is a proven move; ``None`` is the unanswered question (no
    # generation in its argv, no readable pointer) and a pip/pipx layout has no
    # pid here at all. Every answer except ``False`` bounces, so the mutable path
    # is byte-for-byte what it was.
    if outcome.kind == "current":
        pid = mobile_install._supervised_pid()
        if pid is not None and generation_staleness_of_process(pid) is False:
            print(_daemon_report_line("mobile", "already"), flush=True)
            return 0

    result = mobile_install.service_action("restart")
    if not result["ok"]:
        time.sleep(_MOBILE_RETRY_DELAY_S)
        result = mobile_install.service_action("restart")
    if not result["ok"]:
        print(str(result["error"]), file=sys.stderr)
        return 1
    if refresh_failed:
        # The bounce worked but the plist did not — both facts stay visible,
        # and the refresh's own warning above is what the parent's sentence will
        # quote.
        return 1
    return 0


def _print_current_generation() -> None:
    """Name the generation ``current`` now points at, or say nothing.

    Silent when there is no generation layout on this machine (a pip/pipx
    install, a machine that has not migrated), because there is nothing to say
    and a line reading "(none)" after a successful upgrade would look like a
    failure.
    """
    generation = current_generation()
    if generation is not None:
        print(f"current install: {generation}")


def _services_refusal(prefix: Path | None = None) -> str | None:
    """Why this process must not move the machine's services, or ``None``.

    THE SAME TWO QUESTIONS :func:`_repair_refusal` ASKS before it rewrites a
    plist, because moving a daemon onto a build is the same kind of act: it
    changes which install a long-lived process runs.

    1. **Is this an installation at all?** A kind that is not a uv tool — a
       source checkout, a pip or pipx tree, anything unrecognised — is refused
       outright (serve-reload review round 2, R2-1). A worktree venv once rewrote the
       operator's four live plists to point at itself, and the same reasoning
       applies to signalling the services those plists start.
    2. **Is this process running this machine's install?** (serve-reload review rounds 3
       and 4, R3-2 then R4-1.) Asking only the first let a pip-installed `lop update` on
       a uv-tool machine reload the fleet that install owns: harmless in
       destination, since everything converges on the shared pointer, but not in
       authority, and a spurious reload cuts the app's relay for nothing.

    **THE SECOND QUESTION IS NOT "IS THIS THE POINTER'S GENERATION"**, which is
    where the first attempt at it went wrong and had to be fixed a round later.
    ``perform_upgrade`` installs into a new generation and flips the pointer **in
    this same process** — nothing re-execs, and this module says so itself where
    it explains that ``sys.executable`` is "precisely the SUPERSEDED build"
    (``_tui_reexec_hint``'s neighbourhood). So on the one path where this stage
    matters most, the caller is *by construction* the generation the pointer has
    just moved past, and comparing against the current pointer refused the very
    caller that had performed the upgrade: `lop update` would move the tree,
    refuse to move a single service, and report success. That is the reported bug
    restored one generation later.

    The question that survives both cases is membership: is this one of THIS
    MACHINE's generations? A steady-state `lop` (invoked through `current`) is;
    the superseded build a flip has just left behind is; a pip tree, a worktree
    venv or anybody else's tool directory is not. That is also the honest
    reading of what the daemons have in common — they were all started from this
    install, and they all converge on its pointer.

    ``prefix`` is a seam, not a parameter anyone passes in production: it exists
    so the upgrade-path shape above can be tested by giving this function the
    superseded prefix, which a test cannot otherwise fabricate.
    """
    kind = install_kind()
    if kind is not InstallKind.UV_TOOL:
        return f"this install's kind is {kind.value}"
    mine = (prefix or Path(sys.prefix)).resolve()
    # ASK ABOUT THE SAME INSTALL, or the seam above silently checks one tree's
    # membership while judging another's kind (serve-reload review round 5, R5-2:
    # measured ACCEPT for a non-existent, non-install path under the store while
    # the calling process was a uv tool, because the kind question was still asked
    # about the CALLER).
    # KEYWORD, because `install_kind` is keyword-only: calling it positionally is a
    # TypeError, and that is what shipped in the previous revision of this line
    # (serve-reload review round 6, R6-1). It escaped 145 passing tests because the
    # guard short-circuits on `EDITABLE` in this venv before reaching it, and
    # because every test double was written `lambda *a, **k` — a WIDER signature
    # than the real function, so no double could see the mistake. The doubles now
    # mirror the real signature; see `_install_kind_double` in the tests.
    kind = install_kind(prefix=mine)
    if kind is not InstallKind.UV_TOOL:
        return f"this install's kind is {kind.value}"
    generations = (stable_root() / "generations").resolve()
    if mine == generations or not mine.is_relative_to(generations):
        return (
            f"this process runs from {mine}, which is not one of this machine's "
            f"install generations ({generations})"
        )
    return None


def _live_serve_records() -> dict[int, Any]:
    """The live serve records by pid, for the report's before/after diff.

    Never raises and degrades to ``{}``: a registry this function cannot read
    must not fail an update that has already succeeded, and an empty map simply
    produces an empty (honest) ``serve`` list.
    """
    from local_operator.services import live_serve_daemons

    try:
        return {record.pid: record for record in live_serve_daemons()}
    except Exception:  # noqa: BLE001 — the report must never fail the update
        logger.debug("serve scan for the update report failed", exc_info=True)
        return {}


def _serve_moves(before: dict[int, Any], after: dict[int, Any]) -> tuple[ServeMove, ...]:
    """The report's ``serve`` entries: one per live daemon at report time.

    ``before``/``after`` are the record versions on either side of the stage and
    ``moved`` is an ``instance_id`` change — the same proof the reload machinery
    itself waits on (``services._await_relocations``), never a version compare,
    because a same-version rebuild is this host's ordinary case. A daemon that
    appeared while the stage ran has no prior record and cannot claim a move.

    A ready-successor handoff replaces the serving PID on the SAME bound
    ``(host, port)`` while unpublishing the old PID, so when ``before.get(pid)``
    misses we also match a departed prior record on the same ``(host, port)``
    with a different ``instance_id``.
    """
    before_by_addr: dict[tuple[str, int], Any] = {}
    for prior_pid, prior in before.items():
        if prior_pid in after and after[prior_pid].instance_id != prior.instance_id:
            continue
        host = str(getattr(prior, "host", "") or "")
        port = getattr(prior, "port", 0)
        if host and isinstance(port, int) and port > 0:
            before_by_addr[(host, port)] = prior

    moves: list[ServeMove] = []
    for pid in sorted(after):
        record = after[pid]
        previous = before.get(pid)
        if previous is None:
            host = str(getattr(record, "host", "") or "")
            port = getattr(record, "port", 0)
            if host and isinstance(port, int) and port > 0:
                candidate = before_by_addr.get((host, port))
                if candidate is not None and candidate.instance_id != record.instance_id:
                    previous = before_by_addr.pop((host, port))
        moves.append(
            ServeMove(
                pid=pid,
                before=previous.version if previous is not None else "",
                after=record.version,
                moved=previous is not None and previous.instance_id != record.instance_id,
                instance=record.instance_id,
            )
        )
    return tuple(moves)


def _completed_statuses(name: str, statuses: tuple[DaemonStatus, ...]) -> tuple[DaemonStatus, ...]:
    """A refresh unit that did not complete reports ITSELF as failed.

    A unit that could not run (its interpreter vanished, the spawn raised, the
    bound killed it before it named a daemon) has no per-daemon rows to report.
    That must not read as "nothing to report": the update report's ``daemons``
    is the census, and an empty census is exactly what made
    ``central_services_complete`` able to be right about a partial stage
    (review round 1, B3). ``failed`` is the vocabulary's own word for a repair
    that was attempted and did not complete.
    """
    return statuses or (DaemonStatus(name, "failed"),)


def _collect_daemon_statuses(refreshes: Sequence[Any]) -> tuple[DaemonStatus, ...]:
    """Every machine-readable status the given refresh entries carry, in order.

    Takes :class:`DaemonRefresh` and :class:`ServiceRefresh` entries alike —
    both carry the ``statuses`` pass-through — so the stage and the
    ``--no-services`` tail share one collector.
    """
    return tuple(status for refresh in refreshes for status in refresh.statuses)


def _services_stage(
    *, wait_s: float | None = None, supervised: bool = True, installed: bool = False
) -> StageReport:
    """Bring the non-runtime fleet onto the build the pointer now names.

    THE STEP THAT MAKES AN UPDATE ACTUALLY AN UPDATE. Replacing the install used
    to leave every ``lop serve`` daemon serving the build it had loaded — for as
    long as it ran, by design (``server/retire`` refuses to exit on a marker) — so
    a desktop app's "update server" button moved the tree and left the backend
    where it was, then reported exactly that. ``local_operator.services`` owns the
    sentence and :mod:`local_operator.server.reload` the mechanism; this function
    exists only to call it and to word a failure as a warning on a successful
    update.

    Imported function-locally because ``services`` reaches the serve registry and
    ``update`` is on ``lop``'s startup path — the same rule that keeps this module
    free of uvicorn (``tests/unit/test_import_graph.py``).

    RETURNS its structured half for the process's single report emission: the
    serve before/after diff and the daemons' machine statuses, taken around
    ``restart_services`` (which owns the moving) and threaded back through the
    ``ServiceRefresh`` pass-through. A refusal or a failed stage returns an
    EMPTY report — the warning already carries what happened, and the report
    must not claim moves nobody made.

    ``installed`` is whether THIS run replaced the install; only the pipx/pip advice
    reads it (see :func:`_advise_inplace_daemons`).

    ``supervised=False`` is :func:`move_serve_after_upgrade`'s arm (the mesh
    member pass): the same refusal, the same rolling contract and the same
    serve reload, minus the supervised units that caller must roll after its
    reply. See ``services.restart_services`` for why that half cannot run here.
    """
    from local_operator.services import print_refreshes, restart_services

    # IS THIS THE INSTALL THAT OWNS THEM? `_services_refusal` carries both halves
    # and their reasoning. Before the services stage existed this was unreachable by
    # construction — a checkout that was behind hit `editable_refusal` above, and
    # one that was not behind returned early — so wiring the stage to the "nothing
    # to install" path is what opened it. The consequence was measured in review:
    # an editable caller classifies EVERY daemon as stale (its `disk_build()` is
    # None, and a comparison against an absent right-hand side is not a verdict)
    # and signals the machine's serve fleet.
    #
    # The plist half was never reachable this way: `_repair_refusal` already refuses
    # an editable caller inside the refresh child, so the blast radius here is the
    # SERVES (serve-reload review round 3, R3-4: an earlier version of this comment listed the
    # mobile daemon, the browser bridge and the tunnel too, and overclaimed). The
    # mobile daemon IS reachable from an editable caller, but only through
    # `--no-services` (serve-reload review round 4, R4-4), which is by design the pre-change path
    # and is therefore left exactly as it was.
    #
    # `services.reload_serve_daemons` refuses on the same missing stamp, so this is
    # the sentence rather than the fence — but the sentence is what an operator
    # reads, and "a worktree bounced your daemon" needs to be impossible to reach
    # rather than merely survivable.
    refusal = _services_refusal()
    if refusal is not None:
        # PIPX/PIP: the refusal's "run the update from the install that owns them" is
        # circular (this IS that install), so the advice that is true replaces it. It
        # is owned here, not by the caller, because this stage also runs on the
        # "nothing to install" path and for the mesh member pass, which never reach
        # ``update_command``'s own call.
        try:
            kind = install_kind()
        except Exception:  # noqa: BLE001 — an unreadable kind keeps the plain refusal
            kind = InstallKind.UNKNOWN
        if _updates_in_place(kind):
            _advise_inplace_daemons(kind, installed=installed)
            return StageReport()
        print(
            f"warning: {refusal}, so it does not own this machine's services and none "
            "were moved; run `lop services status` to see them, and run the update "
            "from the install that owns them",
            file=sys.stderr,
        )
        return StageReport()

    before = _live_serve_records()
    # ONE CALL, ONE OWNER (D1). This fork called `reload_serve_daemons(rolling=True)`
    # on a generation install and `restart_services()` on a mutable one, so the
    # branch that ships on this host's own layout never moved the supervised units:
    # the mobile relay, browser bridge, tunnel and wakes LaunchAgents stayed on
    # 0.71.5 through seven releases (0.73.1-0.73.10) and the phone served the
    # pre-#2465 asks sheet from a build nobody was updating. The fork is a
    # leftover, not a policy: it routed to serve-only when `refresh_daemons_after_upgrade`
    # still short-circuited a generation install to `pending`, and 4e512ae6e removed
    # that short-circuit. What differs between the layouts is the reload's rolling
    # contract, so that is all the argument carries.
    rolling = _is_generation_install()
    try:
        # Only the arguments a caller set are passed: `restart_services`'s own
        # defaults stay its own, and the `lop update` call is unchanged.
        options: dict[str, Any] = {"rolling": rolling}
        if wait_s is not None:
            options["wait_s"] = wait_s
        if not supervised:
            options["supervised"] = False
        # A MISSED SERVE MOVE IS RETRIED (fix B, 2026-11-17): the update hands
        # the miss to a bounded background worker instead of telling the
        # operator to restart by hand. See ``schedule_serve_move_retry``.
        options["schedule_retry"] = schedule_serve_move_retry
        refreshes = restart_services(**options)
    except Exception as exc:  # noqa: BLE001 — the install already succeeded
        print(
            f"warning: the installed services could not be moved onto the new build: {exc}; "
            "run `lop services restart` when this is resolved",
            file=sys.stderr,
        )
        return StageReport()
    print_refreshes(refreshes)
    return StageReport(
        serve=_serve_moves(before, _live_serve_records()),
        daemons=_reconcile_with_processes(_collect_daemon_statuses(refreshes)),
    )


def _reconcile_with_processes(
    statuses: tuple[DaemonStatus, ...],
    *,
    inventory: Callable[[], Sequence[Any]] | None = None,
) -> tuple[DaemonStatus, ...]:
    """The stage's statuses, corrected by what the daemon PROCESSES now run.

    THE REPORT USED TO TRUST THE REFRESHERS' OWN WORDS (2026-11-17, fix A): on
    Linux every per-daemon refresher but the relay's answered ``unsupported`` →
    ``already``, so node2's report said ``central_services_complete: true`` over
    a wakes supervisor and a secret broker on 0.102.2 and a browser bridge on
    0.105.3. After the stage, each background daemon process is asked which
    generation it runs (``services.stale_background_daemons``); one still on a
    superseded generation is ``pending`` WITH ITS REASON, whatever its refresher
    said — and a daemon no refresher owns (the secret broker) gains a row. A
    status that already carries a reason (a deferral) keeps it.
    """
    try:
        if inventory is None:
            from local_operator.services import stale_background_daemons

            inventory = stale_background_daemons
        stale = list(inventory())
    except Exception:  # noqa: BLE001 — a report correction must not fail the stage
        logger.debug("post-stage daemon inventory failed", exc_info=True)
        return statuses
    if not stale:
        return statuses
    reasons: dict[str, str] = {}
    for daemon in stale:
        reasons.setdefault(
            daemon.name, f"still running {daemon.generation} (pid {daemon.pid}); {daemon.reason}"
        )
    out: list[DaemonStatus] = []
    seen: set[str] = set()
    for status in statuses:
        seen.add(status.name)
        if status.name in reasons and status.status in ("refreshed", "already"):
            out.append(DaemonStatus(status.name, "pending", reasons[status.name]))
        elif status.name in reasons and not status.reason:
            out.append(DaemonStatus(status.name, status.status, reasons[status.name]))
        else:
            out.append(status)
    for name, reason in reasons.items():
        if name not in seen:
            out.append(DaemonStatus(name, "pending", reason))
    return tuple(out)


def move_serve_after_upgrade(*, wait_s: float | None = None) -> StageReport:
    """Move this machine's ``serve`` daemons onto the build just installed.

    THE ROLLOUT'S HALF OF ``lop update``'s SERVICES STAGE, and deliberately
    that stage itself rather than a copy (2026-10-28, lop-remote-node-2): a
    mesh rollout installed 0.91.1 and then 0.91.2 on a member, restarted its
    relay, audited ``update_completed`` — and left ``lop serve`` running the
    previous build both times, because the member pass rolled only the
    supervised units. ``lop update`` on the same node moved serve in place.
    A remote node has no operator watching it, so a serve left behind runs
    pre-fix code silently until somebody happens to read ``lop services
    status``; the move has to be the pass's own act.

    Same refusal (:func:`_services_refusal`), same rolling contract and same
    keep-conversations reload as the ``lop update`` path; only the supervised
    units are left out, because the member pass runs INSIDE the relay those
    units include and rolls them after its reply. Never raises; the caller
    judges the outcome by reading the fleet afterwards
    (``services.stale_serve_daemons``), never from this report alone — a
    refused or failed stage returns an empty report, which is not a verdict.
    """
    try:
        report = _services_stage(wait_s=wait_s, supervised=False)
    except Exception:  # noqa: BLE001 — the install already succeeded
        logger.warning("the serve move after the update did not run", exc_info=True)
        return StageReport()
    return report if report is not None else StageReport()


def _run_services_tail(*, services: bool, installed: bool = False) -> StageReport:
    """The successful exits' shared tail half: move the fleet, collect the report.

    One owner for the ``services``/``--no-services`` choice, so the three exits
    that share it cannot drift; ``--no-services`` stays exactly the pre-services
    path (the supervised daemons only), with its statuses collected straight
    from the refresh entries. Tolerates a patched ``_services_stage`` returning
    ``None`` in tests — an empty report is the honest fallback.
    """
    if services:
        # Only forwarded when true, so the exits that cannot install keep the
        # one-argument call their tests stub.
        report = _services_stage(installed=True) if installed else _services_stage()
        return report if report is not None else StageReport()
    refreshes = refresh_daemons_after_upgrade()
    _print_daemon_refreshes(refreshes)
    return StageReport(daemons=_collect_daemon_statuses(refreshes))


def _runtime_census(image: Path | None) -> tuple[dict[str, int], bool, tuple[str, ...]]:
    """Count live session runtimes by the tree they name, and whether the read was whole.

    THE NAMESPACE BUG THIS REPLACES (2026-10-24, `lop-update v0.90.0` report):
    the listing asked for ``"run"`` while ``registry.scan`` reads ``RUN_DIRNAME``
    (``run/mobile``), so the verdict compared **0 names against 13 parsed rows**
    and answered "unreadable" on every host with a session. ``measured`` was
    therefore always false and ``central_services_complete`` could never be true
    there, whatever the machine actually looked like.

    WHY NOT ``_records_under``: that reader answers a PRUNE's question — which
    trees are named by ANY artifact — and deliberately merges the reaped sidecars
    (records whose process is dead; that is why they were moved there) and the
    boot records (whose own contract says they are NOT liveness evidence, being
    left behind by unclean exits too). A runtime CENSUS must not count a dead
    session or an unclean exit's leftover as a live runtime, so it uses the
    registry's own ``(record, state)`` pairs — the one place liveness is answered
    — and brackets them with the listing of the SAME namespace.

    ``run/host`` IS READ TOO, for the ~1.2 s window in which a runtime has a boot
    record and no heartbeat yet: it appears nowhere else. A boot record is counted
    ONLY while its pid is alive, and deduped by session id against the live
    records (a healthy session eventually appears in both namespaces). Its own
    docstring forbids reading the record as liveness evidence on its own; the pid
    check is what makes this a measurement rather than a belief.
    """
    from local_operator.session.runtime import registry
    from local_operator.session.runtime.types import (
        HOST_RUN_DIRNAME,
        RUN_DIRNAME,
        SessionRecord,
    )

    counts = {"known_old_busy": 0, "known_old_idle": 0, "unknown": 0}
    measured = True
    reasons: list[str] = []

    def count(record: Any) -> None:
        pinned = str(getattr(record, "install_root", "") or "")
        if not pinned or image is None:
            counts["unknown"] += 1
        elif not Path(pinned).resolve().is_relative_to(generations_dir().resolve()):
            counts["unknown"] += 1
        elif Path(pinned).resolve() != image.resolve():
            busy = bool(getattr(record, "busy", False))
            counts["known_old_busy" if busy else "known_old_idle"] += 1

    for root in _config_roots():
        # DEDUPED BY PID, not session id: a RUNTIME is a process, and the same
        # process is the one thing that can appear in both namespaces (its boot
        # record, then its live record). Two pids that happen to share a session
        # id are two processes — a resume window can publish both — and a census
        # of runtimes must count both.
        seen: set[int] = set()
        unreachable = _unreachable_namespace(root, RUN_DIRNAME)
        if unreachable is None:
            try:
                # THE LISTING AND THE SCAN TAKE THE SAME NAME. ``RUN_DIRNAME`` is
                # the namespace ``registry.scan`` actually reads; spelling
                # anything else here is the defect this helper exists for.
                before = _entry_names(root, RUN_DIRNAME)
                rows = registry.scan(
                    root, parse=SessionRecord.from_json, reap=False, check_zombie=False
                )
                after = _entry_names(root, RUN_DIRNAME)
                unreadable, note = _verdict_from_listing(
                    root / RUN_DIRNAME, before, after, len(rows)
                )
                if unreadable:
                    measured = False
                    reasons.append(note or f"{root / RUN_DIRNAME} could not be read whole")
                for record, state in rows:
                    if state == "stale":
                        # A dead pid names no running runtime. This is the ONLY
                        # state that is excluded.
                        continue
                    pid = int(getattr(record, "pid", 0))
                    seen.add(pid)
                    if state in ("live", "wedged"):
                        # ``wedged`` IS A LIVE PROCESS: pid alive, owner stopped
                        # beating (``registry``'s own vocabulary). A long turn on
                        # an old generation is exactly the population
                        # ``known_old_busy`` exists for, so it is counted in its
                        # busy/idle bucket — not ``unknown``, which means "live but
                        # its tree cannot be classified".
                        count(record)
                    else:
                        # A state this build does not know: the record parsed, so a
                        # runtime likely exists, but its liveness cannot be placed.
                        counts["unknown"] += 1
            except Exception:  # noqa: BLE001 — unreadable is a reason, never a zero
                measured = False
                reasons.append(f"{root / RUN_DIRNAME} could not be read")
                logger.debug("runtime census unreadable under %s", root, exc_info=True)
        elif unreachable.unreadable:
            # AN OBSTRUCTED NAMESPACE IS A GAP, not an empty census: a regular
            # file where ``run/mobile`` should be is the shape whose records are
            # gone while every runtime still importing a generation has nothing
            # left to name it (``_unreachable_namespace``).
            measured = False
            reasons.append(unreachable.note or f"{root / RUN_DIRNAME} could not be read")
        # The pre-heartbeat window: a starting runtime is visible only here.
        boot = _boot_records_under(root)
        if boot.unreadable:
            measured = False
            reasons.append(boot.note or f"{root / HOST_RUN_DIRNAME} could not be read")
        for record, _value in boot.entries:
            try:
                if not registry.pid_alive(record.pid):
                    continue
                pid = int(getattr(record, "pid", 0))
                if pid in seen:
                    continue
                seen.add(pid)
                # ``count`` resolves the named tree; a path that cannot be
                # resolved must degrade the CENSUS, not escape this helper and
                # swallow the frozen report line (review round 1, R1-2).
                count(record)
            except Exception:  # noqa: BLE001 — one record costs the gap, not the report
                measured = False
                reasons.append(
                    f"{root / HOST_RUN_DIRNAME} record {getattr(record, 'pid', '?')} "
                    "names a tree this build could not read"
                )
                logger.debug("runtime census: unreadable boot record under %s", root, exc_info=True)
    return counts, measured, tuple(reasons)


def _rolling_receipt(promoted: Path | None, stage: StageReport) -> dict[str, Any]:
    """Loaded/serving/pending are measurements, never aliases for current.

    ``services`` carries BOTH halves: the serving rows measured around the stage,
    and one row per supervised status the stage reported (D2). The supervised rows
    used to be the ``pending`` ones only, so a generation install — the layout
    this host runs — recorded nothing about units that had just been moved, or
    about the ones that were not.

    ``central_services_complete`` USED TO BE THE LITERAL ``False``, which made it
    a constant rather than a reading. The 2026-10-24 0.89.0 run proved the
    difference: it recorded ``core_installed: true`` and
    ``central_services_complete: false`` while the report's own ``serve`` row
    said the daemon had moved to 0.89.0 and all five supervised units said
    ``refreshed`` — two contradictory accounts of one run. It is now computed
    from those same rows, and ``central_services_incomplete_reason`` names which
    condition failed, so the pair can never read as a contradiction: True means
    every reported daemon is ``refreshed``/``already``, every serving row is
    ``current``, and BOTH censuses were actually measured; anything less is
    False with a reason.
    """
    from local_operator import services

    current = current_generation()
    image = _generation_install_root(current) if current is not None else None
    counts, measured, census_reasons = _runtime_census(image)
    serving: list[dict[str, Any]] = []
    serving_measured = True
    # DISTINCT FROM ``serving_measured``: whether the census could be READ at
    # all. An empty-but-readable listing is not an unreadable one, and the
    # reason string must not call it that (review round 1, B3).
    serving_readable = True
    try:
        from local_operator.server import registry as serve_registry
        from local_operator.session.runtime.types import SERVE_RUN_DIRNAME

        serving_rows = []
        for root in _config_roots():
            before = _entry_names(root, SERVE_RUN_DIRNAME)
            rows = serve_registry.scan(root, reap=False)
            after = _entry_names(root, SERVE_RUN_DIRNAME)
            unreadable, _note = _verdict_from_listing(
                root / SERVE_RUN_DIRNAME, before, after, len(rows)
            )
            serving_measured = serving_measured and not unreadable
            serving_readable = serving_readable and not unreadable
            serving_rows.extend((record, state) for record, state in rows if state != "stale")
        if not serving_rows:
            # Empty discovery does not prove no pre-protocol API is serving.
            serving_measured = False
        for record, state in serving_rows:
            reading = services.probe_address(record)
            healthy = state == "live" and reading.verdict == services.SERVING and not reading.detail
            matches = (
                healthy and image is not None and Path(record.prefix).resolve() == image.resolve()
            )
            serving.append(
                {
                    "pid": record.pid,
                    "instance": record.instance_id,
                    "serving_version": record.version if healthy else "",
                    "loaded_root": record.prefix if healthy else "",
                    "state": "current" if matches else "pending",
                    "reason": (
                        "" if matches else reading.detail or "old serving build or unproved handoff"
                    ),
                }
            )
    except Exception:  # noqa: BLE001 — failed inventory is explicit
        serving_measured = False
        serving_readable = False
    supervised = [
        {"name": item.name, "state": item.status, "reason": item.reason} for item in stage.daemons
    ]
    # Completeness is a CONJUNCTION of measurements, never an assumption:
    # a census that could not be read cannot prove anything, and an empty
    # daemon list is not an authoritative "all clear" (the same rule the old
    # constant over-applied by refusing every run).
    incomplete: list[str] = []
    if not stage.daemons:
        incomplete.append("no supervised daemons reported")
    for item in stage.daemons:
        if item.status in ("refreshed", "already"):
            continue
        # THE WORD IS NOT A SYNONYM FOR failed (review round 1, B3):
        # unsupervised means no LaunchAgent owns the daemon, pending means the
        # stage did not finish it, and an entry with no usable status is the
        # census saying it could not answer.
        if item.status == "failed":
            incomplete.append(f"daemon {item.name} failed")
        elif item.status == "unsupervised":
            incomplete.append(f"daemon {item.name} is unsupervised")
        elif item.status == "pending":
            incomplete.append(
                f"daemon {item.name} is pending ({item.reason})"
                if item.reason
                else f"daemon {item.name} is pending"
            )
        else:
            incomplete.append(f"daemon {item.name} reported no usable status ({item.status!r})")
    pending_serve = [row for row in serving if row["state"] != "current"]
    if pending_serve:
        incomplete.append(f"{len(pending_serve)} serving row(s) pending")
    if not serving_measured:
        incomplete.append(
            "serving census unreadable" if not serving_readable else "no serving rows discovered"
        )
    if not measured:
        # Name the namespace(s) the read could not finish: "unreadable" alone
        # sends the reader to the wrong log (review: the 0-listed/13-parsed line
        # named ``run`` while the records lived in ``run/mobile``).
        detail = "; ".join(census_reasons)
        incomplete.append(
            f"runtime census unreadable: {detail}" if detail else "runtime census unreadable"
        )
    return {
        "contract": "rolling-no-kill-v1",
        "mode": "rolling-immutable",
        "promoted": {
            "generation": str(promoted or ""),
            "version": generation_version(promoted),
        },
        "now_current": {
            "generation": str(current or ""),
            "version": generation_version(current),
        },
        "core_installed": promoted is not None and generation_version(promoted) != "",
        "central_services_complete": not incomplete,
        # Always present, "" when complete: the sibling that stops the boolean
        # from reading as an observation the run never made.
        "central_services_incomplete_reason": "; ".join(incomplete),
        "serving_measured": serving_measured,
        "services": serving + supervised,
        "runtimes": {
            "measured": measured,
            **{key: value if measured else None for key, value in counts.items()},
            # "RETIRING", NOT "LEFT BEHIND" (update-parity item 4, 2026-11-18). The
            # receipt is written seconds after the flip, but an idle runtime on a
            # superseded generation leaves on its OWN soft refresh — the settle
            # (``buildwatch.BUILD_SETTLE_S``, 10 s) plus a stagger of up to
            # ``BUILD_STAGGER_S`` (20 s) — so ``known_old_idle`` alone read as
            # runtimes the update had stranded when they were ~30 s from gone.
            # The smaller of the two honest fixes: a label, not a 35 s re-count
            # that would hold every `lop update` exit (and the desktop app's
            # blocking wait on this line) for a reading that changes nothing it
            # does. Additive, so the ``rolling-no-kill-v1`` keys keep their
            # meaning; busy ones are NOT retiring — they wait for their turn.
            "retiring": counts["known_old_idle"] if measured else None,
        },
    }


def _incomplete_daemons(report: StageReport) -> list[dict[str, str]]:
    """Every daemon the stage left short of the new build, with its remedy.

    WHY THIS EXISTS (2026-11-25, updater daemon freshness): the closing report
    could read as a clean success while ``_reconcile_with_processes`` had just
    proven a supervised daemon still ran a superseded generation. That row is
    ``pending``, and ``pending`` rows are deliberately left out of
    ``daemons[]`` — so the frozen line carried no trace of it, ``ok`` was
    ``true``, and no sentence named what to run.

    THE REMEDY IS THE CENSUS'S, NEVER A SECOND TABLE: a row's own ``reason``
    when it has one (the reconciliation folds ``services._DAEMON_MODULES``'s
    sentence in there, a deferral keeps its own); else, for a ``failed`` row
    ONLY, the census sentence for that display name (``services.daemon_remedy``);
    else ``""`` — which the human half renders as "see ``lop services status``"
    (or, for ``unsupervised``, omits: its warning already named the fix).
    Adding a command list here would let this output disagree with ``lop
    services status``.

    WHY ONLY ``failed`` (merge gate run 45523620065): the census sentence is
    the fix for a supervised daemon that did not move. An ``unsupervised``
    row's refresher already printed its own warning naming the right command
    (``lop mobile serve``); the census's ``lop mobile restart`` is launchd-only
    and wrong there, and ``test_update_command_unsupervised_warns`` pins that
    it never appears. A reasonless ``pending`` row (reconciliation always gives
    one a reason) is likewise not proven to need that command, so it gets the
    generic pointer rather than a guess.

    Disclosure only: nothing here restarts, signals or re-reads a daemon.
    """
    from local_operator.services import daemon_remedy

    rows: list[dict[str, str]] = []
    for status in report.daemons:
        if status.status in ("refreshed", "already"):
            continue
        rows.append(
            {
                "name": status.name,
                "status": status.status,
                "remedy": status.reason
                or (daemon_remedy(status.name) if status.status == "failed" else ""),
            }
        )
    return rows


def _updates_in_place(kind: InstallKind) -> bool:
    """Whether an update replaces this install where it is, with no pointer to follow."""
    if kind is InstallKind.UV_TOOL:
        return procstate.is_windows()
    return kind in (InstallKind.PIPX, InstallKind.PIP)


def _advise_inplace_daemons(kind: InstallKind, *, installed: bool = False) -> None:
    """After a pipx, pip or Windows upgrade, say how running daemons reach the new build.

    Those installs have no generation pointer, so the services stage refuses (see
    :func:`_services_refusal`) and its own sentence — "run the update from the
    install that owns them" — points back at the command that was just run. This
    is the sentence that is true instead. Silent unless a daemon is actually left
    behind: a line on every update, including the one that installed nothing and
    left every daemon current, would train its reader to skip it. On STDERR with
    the other "the install is in, but…" warnings.

    WHAT "BEHIND" MEANS, per kind of daemon (the advice says the daemons are on the
    previous build, so it may only print when one is):

    * a SERVE daemon records its own build, and the install's stamp
      (``disk_build``, readable on pipx/pip) is what a fresh ``lop`` would load —
      the same comparison ``services._serves_current_build`` makes for ``lop services
      status``. An unreadable stamp counts as behind, as it does there: no answer is
      not a verdict of "current".
    * a SUPERVISED daemon's plist names an interpreter, not a build, so nothing on
      disk says whether it is current. The one fact that does is whether this run
      replaced the install (``installed``); a run that installed nothing cannot have
      left a plist-only daemon behind.
    """
    if not _updates_in_place(kind):
        return
    try:
        from local_operator.services import _serves_current_build

        stamp = disk_build()
        serve_behind = any(
            not _serves_current_build(record, stamp) for record in _live_serve_records().values()
        )
        supervised_behind = installed and bool(_installed_daemon_plists())
    except Exception:  # noqa: BLE001 — advice must not fail an update that succeeded
        logger.debug("daemon census for the in-place advice failed", exc_info=True)
        return
    if not (serve_behind or supervised_behind):
        return
    if procstate.is_windows():
        from local_operator.services import WINDOWS_SERVICES_ADVICE

        print(WINDOWS_SERVICES_ADVICE, file=sys.stderr)
        return
    from local_operator.i18n.keys import cli_update_daemons as _k
    from local_operator.i18n.text import tr

    print(tr("cli.update_daemons")(_k.inplace_daemons_advice()), file=sys.stderr)


def _print_incomplete_daemons(rows: Sequence[dict[str, str]]) -> None:
    """The human half of an incomplete daemon stage: a heading plus one row each.

    On STDERR, not stdout: the frozen report must stay stdout's last line and
    the existing one-line stdout contracts must not grow a line; stderr is
    where every other "the install is in, but…" warning of this command goes.
    Printed nowhere on a fully refreshed run, so that output is byte-identical
    to the pre-change one.
    """
    from local_operator.i18n.keys import cli_update_daemons as _k
    from local_operator.i18n.text import tr

    # MACHINE TRUTH KEPT, HUMAN REPEAT DROPPED (owner, PR #4562): a reasonless
    # ``unsupervised`` row stays in ``daemons_incomplete`` with ``remedy: ""`` so
    # ``daemons_complete`` never claims completeness over it — but its refresher
    # already printed a warning naming the fix (``lop mobile serve``). A per-daemon
    # line here would be a THIRD instruction (the generic ``lop services status``
    # pointer), and the census's ``lop mobile restart`` is launchd-only and wrong.
    # So the human channel prints no row for it. Other empty-remedy rows (a
    # reasonless ``failed``/``pending``) had no earlier warning, so they keep the
    # generic pointer. The heading prints only above a row, so an unsupervised-
    # only stage shows the warning and nothing extra.
    printed = [row for row in rows if row["remedy"] or row.get("status") != "unsupervised"]
    if not printed:
        return
    _t = tr("cli.update_daemons")
    print(_t(_k.incomplete_heading()), file=sys.stderr)
    for row in printed:
        remedy = row["remedy"] or _t(_k.remedy_fallback())
        print(_t(_k.incomplete_row(name=row["name"], remedy=remedy)), file=sys.stderr)


def _emit_update_report(
    *,
    install_version: str,
    target: str,
    stage: StageReport | None,
    promoted_generation: Path | None = None,
) -> None:
    """Emit the ONE machine-readable line at exit — additive to the sentences.

    THE LINE IS A CONTRACT (2026-09-30 design): the desktop app parses it to
    decide whether its backend provably moved (``serve``) and whether every
    supervised daemon is refreshed/already (``daemons``), so the key names, the
    ``schema`` token and the four status words are frozen; anything added here
    is additive or it is a schema bump that names itself in the token.

    ``install_version`` is the version the install NAMES when this line is
    written (the target on a successful upgrade; the running version on the
    "nothing to install" path) and ``target`` is the version the flow set out
    to have — the app's blocking wait ends when the two agree, so a
    disagreement is how a failed install is seen. Each daemon's ``version`` is
    the target when this stage moved it or found it already current, and empty
    when it failed or is unsupervised: no claim the evidence does not support.
    """
    report = stage if stage is not None else StageReport()
    daemons = [
        {
            "name": status.name,
            "status": status.status,
            "version": target if status.status in ("refreshed", "already") else "",
        }
        for status in report.daemons
        if status.status != "pending"
    ]
    payload = {
        "update_report": {
            "schema": _UPDATE_REPORT_SCHEMA,
            "ok": True,
            "install_version": install_version,
            "target": target,
            "serve": [
                {
                    "pid": move.pid,
                    "from": move.before,
                    "to": move.after,
                    "moved": move.moved,
                    "instance": move.instance,
                }
                for move in report.serve
            ],
            "daemons": daemons,
        }
    }
    incomplete = _incomplete_daemons(report)
    if incomplete:
        # ADDITIVE, AND ONLY WHEN TRUE (frozen ``update.report.v1``): ``ok`` keeps
        # meaning "the install succeeded" — it did — so it is NOT flipped; these
        # two keys are how a consumer tells "installed, daemons incomplete" from
        # "clean". Absent on a complete run, so a healthy line stays
        # byte-identical; a reader must treat absence as complete. Do not move
        # ``ok`` or the status words to carry this: that is a schema bump.
        payload["update_report"]["daemons_complete"] = False
        payload["update_report"]["daemons_incomplete"] = incomplete
        _print_incomplete_daemons(incomplete)
    if _is_generation_install() or promoted_generation is not None:
        # Keep the legacy FOUR-status vocabulary. New callers require the rolling
        # contract; empty legacy rows cannot prove central-services completion.
        rolling = _rolling_receipt(promoted_generation, report)
        payload["update_report"]["rolling"] = rolling
        if promoted_generation is not None:
            operation = install_transaction.operation_for_generation(promoted_generation)
            if operation is not None:
                # Receipt persistence belongs to the promoted candidate's intent,
                # even when newer current C now serves. Pending is recoverable,
                # never an invented all-central complete verdict.
                operation.advance(
                    "partial",
                    current=rolling["now_current"]["generation"],
                    receipts=rolling["services"],
                )
                payload["update_report"]["operation_id"] = operation.identifier
    print(json.dumps(payload, separators=(",", ":")), flush=True)


def _roll_after_update(*, before: str, after: str, via: str, roll: bool) -> None:
    """S3b's post-install hook: queue the mesh's rollout, render what it queued.

    Called from the two successful-install exits between ``_run_services_tail``
    and ``_emit_update_report`` — the summary precedes the frozen report line
    — and NOT from the no-install exit or the daemon-refresh child (note §3:
    that child runs concurrent repairs behind marker lines the desktop parses,
    and it also runs when nothing was installed).

    EVERYTHING here is best-effort: the install is already in, so the hook's
    own contract is that it never raises and never changes an exit code (note
    §3) — a failure is one sentence on stderr. The import is function-local
    because ``update`` is on ``lop``'s startup path and ``network`` is not
    (``tests/unit/test_import_graph.py``).
    """
    from local_operator.network import rollouts

    result = rollouts.open_after_update(before=before, after=after, via=via, no_roll=not roll)
    for line in result.lines:
        print(line)
    if result.failure:
        print(result.failure, file=sys.stderr)


def _generation_upgrade(
    total: int,
    *,
    services: bool = True,
    install_version: str = "",
    target: str = "",
    roll: bool = True,
    before_version: str = "",
    via: str = "snapshot",
    promoted_generation: Path | None = None,
    previous_generation: Path | None = None,
) -> int:
    """The tail successful installs share: report, retain roots, refresh, succeed.

    ``lop update --from-snapshot`` uses this directly; the PyPI path prints its own
    ``installed`` line and then runs the same tail. BOTH paths prune automatically
    after a promotion (:func:`reclaim_after_promotion`, the same guarded policy as
    ``lop install prune``; off with ``update.auto_prune: false``) — here only when
    ``promoted_generation`` names the build this run promoted, so a tail that did
    not promote anything never deletes.

    ``services=False`` (``lop update --no-services``) stops after the supervised
    daemons are repaired, which is the pre-``services`` behaviour exactly: a caller
    that wants the trees and nothing else is a caller that has its own reason for
    leaving a daemon where it is. The process's single machine-readable report
    line (:func:`_emit_update_report`) is emitted last, after every human line
    the successful exit prints.

    ``roll``/``before_version``/``via`` are S3b's trigger inputs (note §3):
    ``via`` names the front end, ``before_version`` is the version the pointer
    named when the command started (captured by the caller, because by hook
    time ``disk_build`` describes the generation just installed), and
    ``roll=False`` is ``--no-roll``. The hook writes the mesh's rollout record
    between the services tail and the report line.
    """
    _print_current_generation()
    _reach("services")
    stage = _run_services_tail(services=services)
    # Deferred until AFTER services + ``lop serve`` have rolled over so deleting
    # a ~370 MB old generation tree never delays ``lop serve`` handoff. Still
    # runs before the mesh roll and the frozen JSON report line.
    reclaim_after_promotion(
        promoted_generation, previous=previous_generation, on_prune=_print_prune_notice
    )
    _roll_after_update(before=before_version, after=install_version, via=via, roll=roll)
    _reach("report")
    _emit_update_report(
        install_version=install_version,
        target=target,
        stage=stage,
        promoted_generation=promoted_generation,
    )
    return total


def _snapshot_command(
    value: str, *, services: bool = True, allow_downgrade: bool = False, roll: bool = True
) -> int:
    """``lop update --from-snapshot <dir-or-ref>``: install a local build.

    The in-repo half of what the out-of-tree ``lop-update`` script does today,
    and the reason that script can be reduced to a delegator: the archive, the
    install and the pointer flip all happen here, under this repo's tests.

    Deliberately NOT gated on a PyPI version check. A snapshot's version comes
    from the tree being installed (its ``pyproject.toml`` still names the last
    release), so "am I behind PyPI" is not the question being answered —
    installing the tree is. A git snapshot also still upgrades from PyPI on a
    plain ``lop update``; nothing here changes that.

    The DOWNGRADE question IS gated, and it is the one thing this command
    refuses on version alone: a target STRICTLY OLDER than the install the
    pointer names is refused before any install work, on both routes — an
    explicit older tag must not be able to roll the whole fleet back
    (2026-10-10; see :func:`classify_snapshot_downgrade`). ``allow_downgrade``
    is the deliberate override: it warns loudly on stderr and the install
    marker records ``downgrade-allowed``.

    A REF THIS COMMAND RESOLVES TO A PUBLISHED RELEASE INSTALLS THE PUBLISHED
    WHEEL instead of building the tree, because that wheel is the only shape
    carrying the signed macOS key agent — see
    :func:`classify_snapshot_install` for the confirmation that requires and
    why every other case keeps the source build. This is not the version check
    the paragraph above declines: the question is "is this ref EXACTLY a
    released build", and it is asked once, before any install work.
    """
    kind = install_kind()
    if kind is InstallKind.EDITABLE:
        return _fail("environment", "refused", editable_refusal())
    if kind is not InstallKind.UV_TOOL:
        # The generation layout is uv-tool only, and so is this command: a pip
        # or pipx install has no per-generation root for a snapshot to land in,
        # and pretending otherwise would rewrite site-packages under the
        # running fleet — the failure this change exists to remove.
        return _fail(
            "environment",
            "refused",
            "lop update --from-snapshot installs into a uv-tool generation, "
            f"and this install is {kind.value} — install it with `uv tool "
            "install --force --from <dir> local-operator` instead.",
        )
    # THE HOOK'S ``before`` (S3b), captured before any install work: by the
    # time the hook runs, ``disk_build`` describes the generation just
    # installed, and the trigger's strictly-newer gate must compare the MOVE,
    # not the result with itself. Unreadable (None) stays "" — both sides must
    # parse for the hook to fire, and a snapshot that changes only the source
    # ref has nothing for members to do (note §3, condition 1).
    stamp_before = disk_build()
    before_version = str(stamp_before.version) if stamp_before is not None else ""
    # The same "before", as a TREE: the post-promotion prune keeps it (R2).
    previous_generation = previous_generation_for_reclaim()
    _reach("download")
    try:
        snapshot = resolve_snapshot(value)
    except UpdateError as exc:
        # These are input refusals (not a directory, not a ref, no
        # pyproject.toml), not transfer failures: the fetch, if any, succeeded
        # and the updater declined what it found.
        return _fail("download", "refused", str(exc))
    try:
        # THE DOWNGRADE GATE, asked before the route is even classified: a
        # refusal must not be buried under (or pay for) the route announcement
        # or the PyPI consult a release-tagged classification makes, and the
        # refusal return must still pass through the ``finally`` below so a
        # refused ref-snapshot reclaims its extract like the bundle refusal
        # does.
        downgrade = classify_snapshot_downgrade(snapshot, allow_downgrade=allow_downgrade)
        if downgrade.is_downgrade:
            lines = snapshot_downgrade_lines(downgrade, value=value)
            if not downgrade.allowed:
                return _fail(
                    "check",
                    "refused",
                    lines[0] if lines else "refusing to install an older build",
                    detail="\n".join(lines[1:]),
                    human="\n".join(lines),
                )
            for line in lines:
                print(line, file=sys.stderr)
        # THE ROUTE DECISION, made before any install work so the loud fallback
        # notice (or the wheel announcement) cannot end up buried behind a
        # bundle build or a refusal — see :func:`classify_snapshot_install` for
        # why every ambiguous case falls toward the source build.
        route = classify_snapshot_install(snapshot)
        shape = (
            f"{snapshot.version}, {snapshot.install_shape}"
            if snapshot.version
            else snapshot.install_shape
        )
        # The channel is part of the message: every fallback line leads with
        # ``warning:`` on stderr (a build the operator must not mistake for
        # presence-bearing is a warning), while the wheel announcement is
        # ordinary progress on stdout. ``route.reason`` is non-empty exactly
        # when the route is a fallback.
        for line in snapshot_route_lines(snapshot, route):
            print(line, file=sys.stderr if route.reason else sys.stdout, flush=True)
        # The marker's annotation slot: the route's fallback rationale, and —
        # when this install went backwards on purpose — the record of that, so
        # an auditor reading the generation later can tell a deliberate
        # rollback from the silent downgrade the gate above refuses.
        note = route.reason
        if downgrade.allowed:
            note = " ".join(part for part in (note, DOWNGRADE_NOTE) if part)
        # THE CANDIDATE THIS RUN PROMOTED, kept for the report. The PyPI path
        # collects the same value through ``on_promoted``; without it here the
        # rolling receipt could only read the POINTER, and a snapshot install
        # that landed correctly still reported ``core_installed: false`` and an
        # empty ``promoted`` (2026-10-24, v0.90.0 wheel route). "This operation
        # promoted a candidate" is not a property of the pointer — a concurrent
        # actor may have flipped it — so the value travels from the install call.
        promoted_generation: Path | None = None
        if route.install_from_wheel:
            # THE PyPI PATH: no source tree and no mobile-bundle step (the
            # wheel ships the built bundle), and the marker records
            # ``pypi <version>`` — this build genuinely has no git ref.
            try:
                promoted_generation = install_into_generation(
                    None,
                    version=route.version,
                    note=note,
                    # ``lop update`` CLI entry: see ``_publish_team_runtime``.
                    team_signing_prompt=True,
                )
            except UpdateError as exc:
                # The sibling of the source-tree branch below: this route used
                # to print and return, which was the one failing update exit
                # with no report at all (review round 1, B1).
                step = _progress().step
                return _fail(
                    step,
                    _classify_failure(step, exc),
                    str(exc),
                    target=route.version,
                    failure_code=_failure_code(exc),
                )
            installed_version = route.version
        else:
            # The mobile bundle, built INTO the snapshot before uv copies it: a
            # source snapshot carries the web SOURCES and no dist/ (gitignored),
            # so installing without this lands a generation with no UI — every
            # authed GET answers 503 "bundle not built" until someone runs `lop
            # mobile install` on that machine, which is exactly what happened on
            # 2026-09-19. The host script `~/.local/bin/lop-update` already
            # builds the tree it prepares (lines ~209-246 of that script); this
            # path had no equivalent, so the two installers disagreed about
            # whether a snapshot has a UI. Same line, same wording as the host
            # script's.
            #
            # Imported HERE rather than at module scope for the reason recorded on
            # _DAEMON_PLIST_LABELS: mobile.install pulls Starlette into the updater,
            # and that probe runs in the CLI and in the TUI's update worker. All three are
            # that module's own helpers for "is this tree's UI servable, and what can build
            # it" — re-implementing any of them here is how the two answers drift apart.
            from local_operator.mobile.install import (
                _EXACT_VERSION,
                _pinned_pnpm,
                _shim_argv,
                snapshot_bundle,
            )

            web_dir = snapshot.path / "local_operator" / "mobile" / "web"
            bundle_status = snapshot_bundle(web_dir)
            print(f"lop-update: mobile web bundle: {bundle_status}", flush=True)
            # ``snapshot_bundle`` NEVER raises — it returns a status STRING — and this
            # caller used to print that string and install anyway, so a snapshot whose
            # bundle did not build was flipped to `current` with no UI and exit 0: that is
            # how generations 0.61.13-0.61.16, 0.61.18 and 0.62.0 landed with no bundle,
            # the phone's portal answered 503 "mobile web bundle not built", and `lop
            # mobile status` still printed `healthy: yes` the whole time. A snapshot with
            # a `web/` tree whose build did not reach a servable dist is a FAILED update,
            # so it does not install.
            #
            # The tolerance is keyed on the `web/` DIRECTORY being absent, and NOT on the
            # `missing-sources` classifier: ``_bundle_state`` answers `missing-sources` for
            # any tree with neither `dist/` nor `package.json`, so keying on it alone also
            # tolerates a TRUNCATED copy that kept `web/src/` and lost the manifest — a
            # broken tree wearing the costume of a UI-less one. "No `web/` directory" is
            # the only shape that genuinely has no UI either way, and the non-web
            # snapshots this command legitimately installs all have it.
            #
            # The guard is inside the same try/finally as the install so the refusal
            # reclaims a temporary extract too: `_remove_tree` below is what keeps a
            # refused `--from-snapshot <ref>` from leaking its ~95 MB
            # `$TMPDIR/lop-snapshot-*` tree on every attempt.
            if web_dir.is_dir() and bundle_status not in ("built", "already built"):
                raw_pin = _pinned_pnpm(web_dir)
                # Whether the reader could even TYPE the fetch route (D2/R2-1/O1): a
                # range cannot be handed to `npx`, and recommending a fetch of the very
                # range this update just declined to auto-resolve reads as "we will not
                # do this — you do it". An absent pin is not a range: the default below
                # is one concrete version this module already uses.
                exact_pin = raw_pin is None or _EXACT_VERSION.fullmatch(raw_pin) is not None
                pinned = raw_pin or "11.22.0"
                if exact_pin:
                    # Same habit as `_pin_mismatch`'s route list: a remedy this host
                    # cannot run is a second refusal, so the npx clause is offered only
                    # where npx resolves. `lop mobile install` is named unconditionally
                    # — it is the primary remedy, and the one that needs no pin.
                    remedy = (
                        f"`lop mobile install`, or run `npx --yes pnpm@{pinned} "
                        "install --frozen-lockfile && "
                        f"npx --yes pnpm@{pinned} build` in local_operator/mobile/web, "
                        "then re-run this update."
                        if _shim_argv("npx") is not None
                        else "`lop mobile install`, then re-run this update."
                    )
                else:
                    remedy = (
                        f"`lop mobile install` — this tree pins a range "
                        f"(`pnpm@{raw_pin}`), so a by-hand fetch has to name a "
                        "concrete version; then re-run this update."
                    )
                # TWO sentences, one vocabulary ("mobile web UI"), and the status is
                # NOT re-spliced in: it is already printed on the line above, and
                # echoing it pushed the pair to ~470 characters (exact pin) / ~840
                # (range) as a single paragraph of nested parentheses — a wall, at the
                # one moment the reader's portal has already broken (design round 1,
                # D1/D3).
                return _fail(
                    "environment",
                    "refused",
                    "lop-update: refusing to install this build — it has no mobile "
                    "web UI to serve (bundle status above).",
                    detail=f"Fix the build with {remedy}",
                    human=(
                        "lop-update: refusing to install this build — it has no mobile "
                        f"web UI to serve (bundle status above).\n  Fix the build with {remedy}"
                    ),
                )
            _note_versions(target=snapshot.version)
            print(f"installing {snapshot.install_label} ({shape})")
            try:
                promoted_generation = install_into_generation(
                    snapshot.path,
                    version=snapshot.version,
                    commit=snapshot.commit,
                    ref=snapshot.ref,
                    origin=SNAPSHOT_SOURCE_TOKEN,
                    note=note,
                    team_signing_prompt=True,
                )
            except UpdateError as exc:
                step = _progress().step
                return _fail(
                    step,
                    _classify_failure(step, exc),
                    str(exc),
                    target=snapshot.version,
                    failure_code=_failure_code(exc),
                )
            installed_version = snapshot.version
    finally:
        if snapshot.temporary:
            # ``uv`` has copied what it needs; the extract is ours to reclaim,
            # and leaving 136 MB of tree per install in TMPDIR is how a machine
            # with a small /tmp dies on a day nobody is looking. The refusal path
            # above returns through here too, deliberately: a *refused*
            # ref-snapshot is the case that leaves the extract behind when this
            # sits outside the guard.
            _remove_tree(snapshot.path)
    return _generation_upgrade(
        0,
        services=services,
        install_version=installed_version,
        target=installed_version,
        roll=roll,
        before_version=before_version,
        via="snapshot",
        promoted_generation=promoted_generation,
        previous_generation=previous_generation,
    )


def _print_discovery(result: VersionCheck) -> None:
    """Print before any terminal report so its existing last-line contract holds.

    The receipt is a technical, closed-schema diagnostic, not evidence that uv
    was invoked or that any registry edge is globally current. Debug always
    includes it, even when all observed versions agree.
    """
    from local_operator.i18n.keys import cli_update_discovery as copy
    from local_operator.i18n.text import tr

    provenance = result.provenance
    if os.environ.get("LOCAL_OPERATOR_DEBUG") == "true":
        print("update-discovery " + json.dumps(asdict(provenance), sort_keys=True))
    if not result.behind or result.latest is None or provenance.source == "cache-fallback":
        print(
            tr("cli.update_discovery")(
                copy.check_summary(
                    source=(
                        f"{provenance.source}/{provenance.selected_view or '-'}"
                        f";fallback={provenance.fallback}"
                    ),
                    version=provenance.selected_version or provenance.named_version or "-",
                    readiness=provenance.readiness,
                    age=(
                        f"{provenance.cache_age_seconds}s"
                        if provenance.cache_age_seconds is not None
                        else "-"
                    ),
                )
            )
        )


def _no_upgrade_sentence(result: VersionCheck) -> str:
    from local_operator.i18n.keys import cli_update_discovery as copy
    from local_operator.i18n.text import tr

    installed = parse_version(result.installed)
    latest = parse_version(result.latest) if result.latest is not None else None
    if installed is not None and latest is not None and installed > latest:
        return tr("cli.update_discovery")(
            copy.check_ahead(
                installed=result.installed,
                latest=result.latest or "-",
            )
        )
    return f"local-operator {result.installed} is the latest"


def _parse_target_version(raw: str) -> tuple[str, Any] | None:
    """Validate ``--target-version`` as a single exact canonical PEP 440 version.

    Fail-closed: rejects empty strings, any whitespace, leading ``-``, URLs,
    paths, version specifiers (``==``, ``>=``, ``!=``, etc.), local segments
    (``+...``, disallowed on PyPI), and non-canonical spellings (``v1.2.3``,
    ``01.2.3``) so the validated token matches PyPI ``info.version``, wheel
    filenames, dist-info metadata, and ``local-operator==<version>`` verbatim.
    """
    if not isinstance(raw, str) or not raw:
        return None
    if raw.startswith("-") or any(ch.isspace() for ch in raw):
        return None
    from packaging.version import InvalidVersion, Version

    try:
        parsed = Version(raw)
    except InvalidVersion:
        return None
    if parsed.local is not None or str(parsed) != raw:
        return None
    return raw, parsed


def _verify_target_publication(
    target: str, *, client: Any | None = None
) -> tuple[PublicationEvidence | None, str, str]:
    """Verify exact ``target`` is published and downloadable on PyPI for this host.

    Returns ``(evidence, failure_kind, message)``. Queries PyPI's per-release
    JSON document directly and never consults or falls back to ``latest``.
    """
    document, complaint = _pypi_release_document(target, client=client)
    if document is None:
        if complaint == "PyPI could not be reached to check it":
            return (
                None,
                "network",
                f"could not reach PyPI to verify local-operator {target}",
            )
        if complaint == "PyPI does not serve it":
            return (
                None,
                "publication",
                f"local-operator {target} is not published on PyPI; nothing was installed",
            )
        return (
            None,
            "publication",
            f"could not verify local-operator {target} on PyPI "
            f"({complaint or 'version disagrees'}); nothing was installed",
        )
    evidence = _publication_evidence_from_document(target, "exact", document)
    if evidence is None:
        return (
            None,
            "publication",
            f"PyPI serves no compatible downloadable wheel for local-operator {target}; "
            "nothing was installed",
        )
    return evidence, "", ""


def _active_installed_version(kind: InstallKind) -> str:
    """The active on-disk install version to compare against a pinned target.

    On generation-layout ``uv-tool`` installs, read the version pointed to by
    ``current`` (:func:`current_generation`) — matching
    :func:`classify_snapshot_downgrade` and :func:`_check_promotion` — so
    invoking a superseded generation binary while ``current`` is newer still
    classifies downgrades accurately and propagates :data:`DOWNGRADE_NOTE`.
    Falls back to :func:`installed_version` when no generation pointer exists
    yet (legacy ``uv-tool``, ``pip``, ``pipx``, or editable/unknown installs).
    """
    if upgrade_runs_in_generation(kind):
        pointer_version = generation_version(current_generation())
        if pointer_version:
            return pointer_version
    return installed_version()


def _target_version_command(
    raw_target: str,
    *,
    services: bool = True,
    allow_downgrade: bool = False,
    roll: bool = True,
) -> int:
    """``lop update --target-version <VERSION>``: install an exact PyPI release.

    Pinned installs exist so automated callers (notably Desktop's combined
    "Install all updates") install the exact reviewed version rather than
    silently substituting a newer PyPI release uploaded mid-confirmation.
    Fail-closed on syntax, downgrades (unless ``--allow-downgrade``), PyPI
    publication/wheel readiness, and post-install version verification; never
    falls back to PyPI ``latest``.
    """
    _reach("check")
    parsed_target = _parse_target_version(raw_target)
    if parsed_target is None:
        return _fail(
            "check",
            "refused",
            f"invalid --target-version {raw_target!r}: "
            "must be a single exact PEP 440 version (for example, 0.136.36)",
        )
    canonical, target_parsed = parsed_target

    kind = install_kind()
    installed_before = _active_installed_version(kind)
    _note_versions(install_version=installed_before, target=canonical)

    from packaging.version import InvalidVersion, Version

    installed_parsed: Version | None = None
    if installed_before:
        try:
            installed_parsed = Version(installed_before)
        except InvalidVersion:
            installed_parsed = None

    is_downgrade = installed_parsed is not None and target_parsed < installed_parsed
    if is_downgrade and not allow_downgrade:
        return _fail(
            "check",
            "refused",
            f"refusing to downgrade from {installed_before} to {canonical}; "
            "pass --allow-downgrade to install an older release",
            target=canonical,
        )

    if installed_before == canonical:
        # Match the default PyPI path's `not result.behind` contract: "already
        # on target" still runs the services tail so any daemon serving an
        # older generation rolls onto `canonical`, then emits `update_report`.
        # Require exact canonical string equality (not PEP 440 numeric
        # equivalence) so an unpublished trailing-zero spelling like
        # `0.136.36.0` is never reported as already installed over `0.136.36`.
        print(f"local-operator {installed_before} is already at target {canonical}")
        _reach("services")
        stage = _run_services_tail(services=services)
        _reach("report")
        _emit_update_report(install_version=installed_before, target=canonical, stage=stage)
        return 0

    if kind is InstallKind.EDITABLE:
        return _fail("environment", "refused", editable_refusal(), target=canonical)
    if kind is InstallKind.UNKNOWN:
        return _fail("environment", "refused", unknown_refusal(), target=canonical)

    evidence, failure_kind, failure_msg = _verify_target_publication(canonical)
    if evidence is None:
        return _fail("check", failure_kind, failure_msg, target=canonical)

    if is_downgrade:
        print(
            f"warning: downgrading on purpose — current install {installed_before}, "
            f"target {canonical}; the install marker will record {DOWNGRADE_NOTE}",
            file=sys.stderr,
        )

    if is_git_snapshot():
        print(git_snapshot_notice())

    verb = "downgrading" if is_downgrade else "upgrading"
    print(f"local-operator {installed_before} (target is {canonical})")
    print(f"{verb} via {installer_label(kind)}…")
    previous_generation = (
        previous_generation_for_reclaim() if upgrade_runs_in_generation(kind) else None
    )
    pruned: list[str] = []
    promoted: list[Path] = []
    _reach("install")
    upgrade_kwargs: dict[str, Any] = {
        "target": canonical,
        "kind": kind,
        "target_mode": "exact",
        "publication": evidence,
        "on_prune": lambda plan: pruned.extend(prune_notice_lines(plan)),
        "on_promoted": promoted.append,
        "team_signing_prompt": True,
        "reclaim": False,
    }
    if is_downgrade:
        upgrade_kwargs["note"] = DOWNGRADE_NOTE
    try:
        installed = perform_upgrade(**upgrade_kwargs)
    except UpdateError as exc:
        step = _progress().step
        return _fail(
            step,
            _classify_failure(step, exc),
            str(exc),
            target=canonical,
            failure_code=_failure_code(exc),
        )
    if installed != canonical:
        return _fail(
            "install",
            "refused",
            f"installer reported {installed}, not the requested {canonical}",
            target=canonical,
        )

    print(f"installed {installed}")
    _print_current_generation()
    _reach("services")
    stage = _run_services_tail(services=services, installed=True)
    if promoted:
        reclaim_after_promotion(
            promoted[0],
            previous=previous_generation,
            on_prune=lambda plan: pruned.extend(prune_notice_lines(plan)),
        )
    for line in pruned:
        print(line)
    if not services:
        _advise_inplace_daemons(kind, installed=True)
    _roll_after_update(before=installed_before, after=installed, via="update", roll=roll)
    _reach("report")
    _emit_update_report(
        install_version=installed,
        target=canonical,
        stage=stage,
        promoted_generation=promoted[0] if promoted else None,
    )
    return 0


def _update_command_body(
    *,
    check: bool = False,
    refresh_daemons: bool = False,
    services_only: bool = False,
    refresh_mobile: bool = False,
    from_snapshot: str | None = None,
    target_version: str | None = None,
    services: bool = True,
    allow_downgrade: bool = False,
    roll: bool = True,
) -> int:
    """``lop update``, ``lop update --check``, ``--from-snapshot`` and the repair.

    ``--refresh-daemons`` is not an upgrade: it is the repair step that the
    upgrade path runs in a CHILD process from the newly installed wheel, so that
    the plists it renders are this build's and not the previous one's. See
    :func:`daemons_refresh_command` and :func:`_run_daemon_repair`. It is checked
    before the PyPI call because it must work on any machine, including one whose
    network is down, and it never reports a version. See the architect table for
    the other codes.

    ``services_only`` is what that CHILD is told by the upgrade that spawned it
    (``--services-only``, hidden like the flag above): the caller bounces the mobile
    daemon itself, immediately after, so the child must not — see
    :func:`_run_daemon_repair`. The mobile half's OWN child is
    ``--refresh-mobile`` (:func:`mobile_refresh_command`), which owns that daemon's
    plist repair and its bounce as one actor.

    A successful UPDATE exit prints ONE machine-readable line last
    (:func:`_emit_update_report`), and every failing update exit prints one too
    (:func:`_emit_update_failure`); the human sentences above it are unchanged
    and both are additive to them.

    THE TWO HIDDEN REFRESH FLAGS ARE NOT UPDATE RUNS, and they are the one
    exception: ``--refresh-daemons`` / ``--refresh-mobile`` are children whose
    stdout is the parent's marker protocol (``refreshing:`` / ``daemon_report:``
    lines, see :data:`_PROGRESS_PREFIX`). A JSON line there would be a third
    protocol on the same channel, and the parent copies the child's LAST line
    into its one-line failure sentence — so it would either corrupt the parse
    or the sentence. Their failure is carried by the parent's own report
    instead: the refresh entry that did not complete appears as
    ``daemons[].status = "failed"`` and, for the update's run,
    ``central_services_complete`` is false with a reason naming it. See
    :func:`_run_daemon_repair`.

    ``--from-snapshot`` is checked before the PyPI call for the same reason: it
    installs a build that is already on this machine, so a host with no route to
    the index (or no wish to use one) must be able to run it. Combining it with
    ``--check`` is a refusal rather than a precedence rule — the two answer
    different questions and a caller that asked for both has asked for neither.

    ``allow_downgrade`` (``--allow-downgrade``) belongs to ``--from-snapshot``
    and answers exactly one case: a target STRICTLY OLDER than the install the
    pointer names (see :func:`_snapshot_command`). Alone — on the PyPI path,
    the one left once the refresh flags above have answered — it is a refusal,
    on the same rule ``--check`` follows: the PyPI path's ``behind`` gate only
    ever installs NEWER versions, so "allow a downgrade" is a question nothing
    on that path can answer.
    """
    _begin_update()
    if target_version is not None:
        # Reject conflicting flag combinations fail-closed BEFORE the hidden
        # refresh flags so `--target-version X --refresh-daemons` never
        # silently runs a refresh child instead of refusing.
        if refresh_daemons:
            return _fail(
                "check",
                "refused",
                "--target-version cannot be combined with --refresh-daemons",
            )
        if refresh_mobile:
            return _fail(
                "check",
                "refused",
                "--target-version cannot be combined with --refresh-mobile",
            )
        if from_snapshot is not None:
            return _fail(
                "check",
                "refused",
                "--target-version installs a published PyPI release; "
                "--from-snapshot installs a tree",
            )
        if check:
            return _fail(
                "check",
                "refused",
                "--check compares against PyPI; --target-version installs an exact release",
            )
        return _target_version_command(
            target_version,
            services=services,
            allow_downgrade=allow_downgrade,
            roll=roll,
        )

    if refresh_daemons:
        # Handed off to a watched background worker when slow (see
        # ``_run_refresh_child``): the parent's bound must never be what kills a
        # restart that was merely taking its time.
        return _run_refresh_child(
            lambda: _run_daemon_repair(services_only=services_only),
            unit="services",
            bound_s=_SERVICES_BACKGROUND_BOUND_S,
        )

    if refresh_mobile:
        return _run_refresh_child(
            mobile_refresh_command, unit="mobile", bound_s=_MOBILE_BACKGROUND_BOUND_S
        )

    if from_snapshot is not None:
        if check:
            return _fail(
                "check",
                "refused",
                "--check compares against PyPI; --from-snapshot installs a tree",
            )
        return _snapshot_command(
            from_snapshot, services=services, allow_downgrade=allow_downgrade, roll=roll
        )

    if allow_downgrade:
        return _fail(
            "check",
            "refused",
            "--allow-downgrade applies to --from-snapshot or --target-version; "
            "the PyPI path only installs newer versions",
        )

    _reach("check")
    result = check_latest(force=True)
    _note_versions(install_version=result.installed, target=result.latest or "")
    _print_discovery(result)
    if result.provenance.source == "cache-fallback":
        # The background caller still gets its useful offline cache. An explicit
        # forced check, however, must not turn that stale observation into a
        # claim of current publication, an offer, or an installation attempt.
        from local_operator.i18n.keys import cli_update_discovery as copy
        from local_operator.i18n.text import tr

        return _fail(
            "check",
            "network",
            tr("cli.update_discovery")(
                copy.check_cached_unverified(
                    version=result.provenance.selected_version or "-",
                )
            ),
        )
    if result.latest is None:
        if result.pending_version is not None:
            # PyPI answered; the release exists and is still publishing.
            # Naming a connection fault here would send the reader to debug
            # a healthy network (UX round 1, M1) — coherent with the desktop
            # app's sentence for the same state.
            return _fail(
                "check",
                "publication",
                f"PyPI has named {result.pending_version} but its files are still "
                "publishing, so there is no update to install yet — try again in a few minutes",
            )
        return _fail("check", "network", "could not reach PyPI to learn the latest version")

    if check:
        if result.behind:
            print(f"local-operator {result.installed}")
            print(f"latest on PyPI: {result.latest}")
            print("run `lop update` to install")
            return 2
        # NOT a report exit: ``--check`` answers a question and installs
        # nothing, so the update report (which says an update ran) stays out.
        # Exit 2 for "behind" is the documented answer, not a failure.
        print(_no_upgrade_sentence(result))
        return 0

    if not result.behind:
        # NOT AN EARLY RETURN ANY MORE, and that is the whole fix for the report
        # this change exists for (serve-reload review round 1, R1-2). "Nothing to install" is
        # not "nothing to do": the reported machine printed exactly this line
        # while its backend went on serving a build four releases old, because
        # `behind` is a version-string compare and the SERVICES are not versioned
        # by the pointer at all — a daemon's build is whatever generation it
        # resolved at exec, so an install that never moves can still leave four
        # supervisors and a serve daemon behind it forever.
        #
        # The stage is idempotent and says so out loud: a service already on the
        # current build is reported as such and not touched, so the cost of
        # running it on every `lop update` is a health probe per daemon.
        print(_no_upgrade_sentence(result))
        _reach("services")
        stage = _run_services_tail(services=services)
        _reach("report")
        _emit_update_report(install_version=result.installed, target=result.latest, stage=stage)
        return 0

    kind = install_kind()
    if kind is InstallKind.EDITABLE:
        return _fail("environment", "refused", editable_refusal())
    if kind is InstallKind.UNKNOWN:
        return _fail("environment", "refused", unknown_refusal())

    if is_git_snapshot():
        print(git_snapshot_notice())

    print(f"local-operator {result.installed} (latest is {result.latest})")
    print(f"upgrading via {installer_label(kind)}…")
    previous_generation = (
        previous_generation_for_reclaim() if upgrade_runs_in_generation(kind) else None
    )
    pruned: list[str] = []
    promoted: list[Path] = []
    _reach("install")
    upgrade_kwargs: dict[str, Any] = {
        "target": result.latest,
        "kind": kind,
        "on_prune": lambda plan: pruned.extend(prune_notice_lines(plan)),
        "on_promoted": promoted.append,
        # The CLI entry is the one caller whose operator is at the
        # terminal that started it; see ``_publish_team_runtime``.
        "team_signing_prompt": True,
        # Defer old-generation deletion until AFTER services + ``lop serve``
        # have rolled over so deleting a ~370 MB old tree never delays serve
        # handoff.
        "reclaim": False,
    }
    if result.publication_evidence is not None:
        upgrade_kwargs["publication"] = result.publication_evidence
    try:
        installed = perform_upgrade(**upgrade_kwargs)
    except UpdateError as exc:
        step = _progress().step
        return _fail(
            step,
            _classify_failure(step, exc),
            str(exc),
            target=result.latest,
            failure_code=_failure_code(exc),
        )
    print(f"installed {installed}")
    # Names the layout, not the build: on a machine with generations the build
    # now lives in its own tree and `current` names it, which is the one fact a
    # person watching an upgrade wants to see and cannot otherwise know.
    _print_current_generation()
    _reach("services")
    stage = _run_services_tail(services=services, installed=True)
    # Reclaim old generations AFTER services + ``lop serve`` have rolled over
    # (and before the frozen JSON report line) so disk cleanup never blocks
    # serve handoff.
    if promoted:
        reclaim_after_promotion(
            promoted[0],
            previous=previous_generation,
            on_prune=lambda plan: pruned.extend(prune_notice_lines(plan)),
        )
    for line in pruned:
        print(line)
    if not services:
        # With the services stage on, a pipx/pip refusal has already given this advice
        # in place of its own sentence; saying it again would print it twice.
        _advise_inplace_daemons(kind, installed=True)
    _roll_after_update(before=result.installed, after=installed, via="update", roll=roll)
    _reach("report")
    _emit_update_report(
        install_version=installed,
        target=result.latest,
        stage=stage,
        promoted_generation=promoted[0] if promoted else None,
    )
    return 0


def update_command(
    *,
    check: bool = False,
    refresh_daemons: bool = False,
    services_only: bool = False,
    refresh_mobile: bool = False,
    from_snapshot: str | None = None,
    target_version: str | None = None,
    services: bool = True,
    allow_downgrade: bool = False,
    roll: bool = True,
) -> int:
    """``lop update``: the body's contract, plus the frozen failure report.

    Every ordinary refusal inside :func:`_update_command_body` returns through
    :func:`_fail`, which prints the human sentence and the machine-readable
    line together. This wrapper is the second half of the same guarantee: an
    ``UpdateError`` that ESCAPES the body (raised by a helper deep enough that
    the body has no return statement to attach the report to, or by the
    services tail after a successful install) is reported and turned into
    exit 1, so no failing exit reaches the process boundary without a report.

    A non-``UpdateError`` is reported with ``kind: unknown`` and the step that
    was running, then RE-RAISED: an unexpected bug keeps its traceback, because
    turning a crash into a tidy exit code is how a defect stops being visible.
    """
    _begin_update()
    try:
        return _update_command_body(
            check=check,
            refresh_daemons=refresh_daemons,
            services_only=services_only,
            refresh_mobile=refresh_mobile,
            from_snapshot=from_snapshot,
            target_version=target_version,
            services=services,
            allow_downgrade=allow_downgrade,
            roll=roll,
        )
    except UpdateError as exc:
        step = _progress().step
        return _fail(step, _classify_failure(step, exc), str(exc), failure_code=_failure_code(exc))
    except Exception as exc:  # noqa: BLE001 — reported, then re-raised
        step = _progress().step
        _emit_update_failure(
            step=step,
            kind="unknown",
            exit_code=1,
            error=f"{type(exc).__name__}: {exc}",
            failure_code=_failure_code(exc),
        )
        raise


def _main(argv: Sequence[str] | None = None) -> int:
    """``python -P -m local_operator.update --refresh-daemons | --refresh-mobile``.

    Slim module entry for post-upgrade refresh children (mirroring
    ``local_operator.services --retry-serve-move``): skips ``cli.py`` and the
    50+ subparser tree so generation children enter the refresh command directly.
    """
    import argparse

    parser = argparse.ArgumentParser(prog="local_operator.update")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--refresh-daemons", action="store_true")
    group.add_argument("--refresh-mobile", action="store_true")
    parser.add_argument("--services-only", action="store_true")
    args = parser.parse_args(argv)
    return update_command(
        refresh_daemons=args.refresh_daemons,
        services_only=args.services_only,
        refresh_mobile=args.refresh_mobile,
    )


if __name__ == "__main__":
    sys.exit(_main())
