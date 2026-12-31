"""Warm the transcript index cache for the journals a user is most likely to open.

WHY THIS EXISTS. The open frame answers its first read from the transcript index,
and an index that is not current yet answers ``building`` — the facts (the run
bars) then arrive one frame later, which is a paint the operator sees arrive.
Measured on this machine: **0 of 13,812 journals carry a current index cache**, so
in practice every conversation's first open pays the scan: 28-32 ms on a 5.9 MB
journal, 169 ms at 35 MB, 559 ms at 118 MB (the numbers #2102's body carries), and
the open frame's deadline is 120 ms — so anything above roughly 20 MB answers
``building`` on its first open and settles later.

Nothing is broken by that; it is simply work that can be done while nobody is
waiting, because the journals a user opens next are almost always the ones they
touched last. So the daemon warms the K most recently modified journals that have
no current cache, once, at startup, off the hot path.

WHAT IT IS NOT. Not a whole-population backfill: the cache for all 13,812
journals would be roughly 1.5 GB on a disk that is 96% full, bought for the 0.5%
of sessions anyone will open, and it would take minutes of scanning to produce.
K≈32 is the size that covers a working set: ~277 MB of journals scanned, ~25 MB
of cache.

THREE GUARDS, each of which answers "not now" rather than "partially":

* **Disk.** Below :data:`PREWARM_MIN_FREE_BYTES` the warm is skipped entirely.
  This is optional work — a cache the machine cannot afford to keep — and the
  operator's own store is the thing that must keep working. Measured with
  ``shutil.disk_usage`` (a read; never a probe write, the rule
  ``session.store_failures`` states for its own check).
* **Load.** The warm is DROPPED when the host is already busy enough that nobody
  is waiting on our latency, and re-checked before every journal, so a machine
  that gets busy mid-warm loses the REST of the queue rather than finishing it.
  The queue is deliberately the first thing to go: it is the only work here with
  no one waiting on it.
* **The event loop.** Selection and scanning both happen in threads or in a task
  that yields between journals, and :func:`start_index_prewarm` returns as soon as
  the task exists. The daemon's startup is the thing an attach waits on, so
  nothing in this module may run inside it — the same rule the tokenizer and
  bytecode warms follow in ``server.app.lifespan``.

EACH JOURNAL'S SCAN IS THE EXISTING ONE. ``transcript_index.start_refresh`` is
single-flight per session, so a user who opens a journal while its warm is in
flight JOINS that scan (``started=False``) instead of paying a second one — the
warm can only ever remove work, never add it to the open path.

IT ALSO PREHEATS THE COLD REPLAY, for the symptom those two caches do not touch:
the FIRST read of a large, not-yet-cached conversation pays a whole-suffix parse
(323-480 ms measured on a 6.7 MB journal — the operator's "cold switch into a big
conversation"). That read needs NO runtime (the cold facade is a viewer over the
journal), and its result lands in the process-local replay cache
(:mod:`local_operator.session.replay_cache`), which is EMPTY at every core start —
so the journals a user opens first after a restart are exactly the ones paying the
parse. The replay pass therefore runs beside the index pass, over the same newest
journals, through the SAME ``build_cold_replay``/``load_cold_replay`` the reader
uses, so a later open is a cache hit and an open that races the preheat JOINS it
rather than double-parsing. It is bounded by the replay cache's own entry bound
(:data:`PREWARM_REPLAYS`) and guarded by the same disk/load checks.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from local_operator.atomic_files import atomic_write_text
from local_operator.session.cold_metadata import safe_metadata_path
from local_operator.session.frontend_state import FRONTEND_CHECKPOINT_CUSTOM_TYPE
from local_operator.session.replay_cache import (
    REPLAY_CACHE_ENTRIES,
    build_cold_replay,
    cached_replay,
    load_cold_replay,
    replay_key,
)
from local_operator.session.spend import SESSION_SPEND_CUSTOM_TYPE
from local_operator.session.tail_anchor import (
    NoAnchorPin,
    build_anchor_settled,
    pin_holds,
    preserve_selection_evidence,
    read_anchor,
    validate_anchor,
    write_anchor,
)
from local_operator.session.transcript import TRANSCRIPT_FILENAME
from local_operator.session.transcript_index import (
    _REFRESH_EXECUTORS,
    _read_resume_head,
    _run_off_loop,
    _sig_matches,
    companion_first,
    defer_to_interactive_open,
    probe_index,
    start_refresh,
)

#: Unpatched reference so :func:`sessions_needing_warm` uses the cheap head-only
#: check in production while still honouring tests that monkeypatch ``probe_index``.
_DEFAULT_PROBE_INDEX = probe_index


async def _run_bg(executors: Any, fn: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
    """Run one prewarm disk/parse probe on ``executors.background`` (fallback: ``to_thread``)."""
    return await _run_off_loop(executors, ("background",), fn, *args, **kwargs)


if TYPE_CHECKING:
    # The return annotation of ``_cold_replay_key`` names it, so it must be BOUND for
    # pyflakes/pyright — a quoted annotation alone still trips F821 when the name is
    # never imported. ``TYPE_CHECKING``-only keeps the import off the runtime path:
    # this module is built at core startup and the name is used in annotations alone.
    from local_operator.session.replay_cache import ReplayKey

logger = logging.getLogger(__name__)

#: How many journals one warm covers. 32 is #2102's figure and the reason is its
#: own measurements: ~277 MB of journals and ~25 MB of cache, which is a working
#: set (the sessions a user moves between) rather than a population backfill.
PREWARM_JOURNALS = 32

#: How many journals one REPLAY preheat materializes. The SMALLER of the index
#: queue's working set and the replay cache's own entry bound, because a replay
#: entry is the expensive one: it pins a whole conversation's replayed messages
#: (the cache refuses one over ``REPLAY_CACHE_BYTES``). Materializing more than the
#: cache can hold would evict the early entries to make room for the late ones —
#: the queue spending its pass thrashing the LRU instead of warming a working set.
#: Reusing the cache's own bound keeps the preheat and the cache ONE policy.
PREWARM_REPLAYS = min(PREWARM_JOURNALS, REPLAY_CACHE_ENTRIES)

#: Free-space floor for the warm, in bytes (2 GiB). Deliberately much higher than
#: ``store_failures.FULL_VOLUME_FLOOR_BYTES``, which answers "can the store still
#: write at all": a cache is optional, and the margin that matters is the one
#: left for the journals, not the one left for their index.
PREWARM_MIN_FREE_BYTES = 2 * 1024**3

#: Load per CPU at or above which the warm is dropped. A host with every core
#: already queued is a host where the scan would compete with work someone asked
#: for, and this module's work is the only work here nobody is waiting on. The
#: threshold is a RATIO rather than an absolute number so the same rule reads the
#: same on a 4-core laptop and a 14-core build host.
PREWARM_MAX_LOAD_PER_CPU = 1.0
#: Load per CPU at or above which even the single degraded-mode index warm slot
#: is skipped so an already-saturated host does not hydrate a large journal.
PREWARM_HARD_LOAD_PER_CPU = 4.0

#: Journals whose anchor question was SETTLED in this process, as
#: ``{session directory: (inode, size)}``.
#:
#: WHY THIS EXISTS (review round 3, F11). ``build_anchor`` returns ``None`` for a
#: journal that already carries the checkpoint row — there is nothing to prove, so no
#: sidecar is written — which means a size-only "is the anchor current?" test answers
#: NO for that journal forever. Under the degraded pass (one journal per pass) the
#: single slot then goes to the same newest, already-warm journal every time, and the
#: journal the anchor exists for is never reached: measured on a real store as
#: ``pass 1/2/3: candidates=['new', 'old'] started=1 anchor(new)=False anchor(old)=False``.
#: Recording the settlement keeps the queue moving; the ``(inode, size)`` pair
#: invalidates it when the journal GROWS, is replaced, or is trimmed, so a row that
#: appears later (or a torn row that completes) is examined again. The limit, stated
#: rather than implied: a same-size IN-PLACE rewrite changes neither number and keeps
#: the settlement — the write path appends or replaces, never rewrites in place, so
#: this is a limit of the instrument rather than a case a writer reaches.
_NO_ANCHOR_NEEDED_MAX = 2048
_NO_ANCHOR_NEEDED: OrderedDict[str, tuple[int, int]] = OrderedDict()


def _record_no_anchor_needed(key: str, sig: tuple[int, int]) -> None:
    """Record a settled journal in ``_NO_ANCHOR_NEEDED`` with bounded LRU eviction."""
    _NO_ANCHOR_NEEDED[key] = sig
    if isinstance(_NO_ANCHOR_NEEDED, OrderedDict):
        _NO_ANCHOR_NEEDED.move_to_end(key)
        while len(_NO_ANCHOR_NEEDED) > _NO_ANCHOR_NEEDED_MAX:
            _NO_ANCHOR_NEEDED.popitem(last=False)
    else:
        while len(_NO_ANCHOR_NEEDED) > _NO_ANCHOR_NEEDED_MAX:
            _NO_ANCHOR_NEEDED.pop(next(iter(_NO_ANCHOR_NEEDED)), None)


#: Raw transcript size ceiling above which background ``warm_replay_cache``
#: skips ``build_cold_replay`` unconditionally: materialized Python message
#: dicts expand 4-6x in memory (100-600 MB) and ``publish_replay``'s 48 MiB
#: budget discards them anyway. Direct ``build_cold_replay`` calls stay uncapped.
_WARM_REPLAY_MAX_RAW_BYTES = 24 * 1024 * 1024
#: When the on-disk ``cold_replay/<sid>.json`` witness is already valid for the
#: current journal version, skip background re-parsing for journals larger than
#: this threshold so boot prewarm does not burn CPU/RSS re-hydrating multi-MB
#: transcripts just to skip rewriting an already-valid metadata record.
_WARM_REPLAY_VALID_RECORD_MAX_BYTES = 1 * 1024 * 1024

#: Where the DURABLE half of that settlement lives:
#: ``<config>/cache/prewarm_settled/<session>.json``, one small record per journal.
#:
#: WHY IT EXISTS (#4362 QA, observation O1). ``_NO_ANCHOR_NEEDED`` dies with the
#: process, so after every serve start the selector re-picked the newest journals
#: that carry a checkpoint row — and ``warm_index_cache`` then hydrated each one's
#: whole transcript index (~1.2 ms of GIL-held CPU per journal MB; the operator's
#: newest journals are 174-827 MB) exactly while the operator starts clicking. The
#: record is keyed and validated like the cold-replay records beside it
#: (``cold_metadata``: one file per session under ``cache/``, atomically replaced,
#: any doubt is a miss): it holds a :class:`~local_operator.session.tail_anchor.
#: NoAnchorPin` and is honoured only while ``tail_anchor.pin_holds`` accepts it.
#:
#: A CACHE DIRECTORY, NOT A SESSION SIDECAR, on purpose: session directories carry
#: allow-lists (``network.sync``'s move manifest, ``retention``'s bookkeeping set)
#: that every new file there must join, and this record is meaningless on another
#: device anyway (it pins an inode). Losing it costs one re-scan, never an answer.
SETTLED_DIRNAME = "prewarm_settled"

#: Schema of a settled record; any other value is a miss.
_SETTLED_SCHEMA = 1

#: The id allow-list ``cold_metadata`` applies before an id becomes a path.
_SETTLED_STEM = re.compile(r"[A-Za-z0-9_-]{1,128}")

#: Single-flight guard for the anchor write, keyed by session directory.
#:
#: WHY (review round 3, F15): the write is reachable from the startup queue AND from
#: a warm request, and its expensive half is a whole-file scan for a checkpointless
#: journal. Two concurrent callers would both scan and both write — the scan is the
#: thing the record exists to make unnecessary, so paying it twice is exactly the
#: waste this module is for.
_ANCHOR_IN_FLIGHT: set[str] = set()
_ANCHOR_LOCK = threading.Lock()

#: Strong references to the warm tasks, for the reason
#: ``transcript_index.start_refresh`` documents for its own: a bare
#: ``asyncio.create_task`` holds only a weak referent and can be collected
#: mid-flight.
_TASKS: set[asyncio.Task[Any]] = set()

_T = TypeVar("_T")


def free_bytes(root: str | Path | None = None) -> int | None:
    """Free bytes on the volume holding ``root``, or ``None`` if unmeasurable.

    ``None`` is not zero: a root this process cannot stat says nothing about the
    disk, and the caller decides which way to fail (it treats it as "free
    enough", because the guard exists to protect a disk we can see).
    """
    try:
        usage = shutil.disk_usage(str(root) if root is not None else str(Path.home()))
    except OSError:
        return None
    return usage.free


def load_per_cpu() -> float | None:
    """One-minute load average divided by the CPU count, or ``None``.

    ``os.getloadavg`` is absent (and raises) on some platforms; an unmeasurable
    load means "do not drop the work", the same direction the disk guard fails.
    """
    try:
        load1, _load5, _load15 = os.getloadavg()
    except (OSError, AttributeError, NotImplementedError):
        return None
    cpus = os.cpu_count() or 1
    return load1 / cpus


def skip_reason(root: str | Path, *, free: int | None = None) -> str | None:
    """Why the warm must not run AT ALL now, or ``None`` when it may.

    DISK PRESSURE ONLY, and that is the degradation: this fleet runs at 1-8 load
    per CPU through the working day, so a load clause here refused the queue exactly
    when a store needed it and a machine that is never quiet warmed nothing (QA round
    2 measured the refusal — ``load: 1.28 per CPU ...``, 0 caches). Disk pressure is
    different in kind: it is the one condition under which the warm must not write.
    Load now PACES the queue instead — see :func:`pace_reason`.
    """
    measured_free = free_bytes(root) if free is None else free
    if measured_free is not None and measured_free < PREWARM_MIN_FREE_BYTES:
        return f"disk: {measured_free} bytes free is under {PREWARM_MIN_FREE_BYTES}"
    return None


def pace_reason(*, load: float | None = None) -> str | None:
    """Why the queue should STOP here — not why it must not start.

    Re-checked before every journal AFTER the first, so a host that becomes busy
    mid-warm keeps what it warmed and drops the rest, and a host that is already busy
    does ONE journal per pass rather than none.
    """
    measured_load = load_per_cpu() if load is None else load
    if measured_load is not None and measured_load >= PREWARM_MAX_LOAD_PER_CPU:
        return f"load: {measured_load:.2f} per CPU is at or above {PREWARM_MAX_LOAD_PER_CPU}"
    return None


def _index_head_ready(root: str | Path, session_id: str, journal_stat: os.stat_result) -> bool:
    """Head-only currency check (no full ``.snapshot`` JSON decode)."""
    head = _read_resume_head(root, session_id)
    if head is None:
        return False
    sig, _scan, _generation, _size = head
    return _sig_matches(sig, journal_stat)


def sessions_needing_warm(root: str | Path, *, limit: int = PREWARM_JOURNALS) -> list[str]:
    """The ``limit`` most recently modified journals that owe this job something.

    TWO REASONS A JOURNAL IS A CANDIDATE, and either one is enough (review round 1,
    F4): its transcript index is not current, or its TAIL ANCHOR is not current
    (``session.tail_anchor`` — the record that lets a checkpointless journal be read
    without scanning to BOF). The index probe used to decide this list alone, so a
    journal with a warm index was skipped by the refresh and silently skipped by the
    anchor pass that shares the loop — on a store whose indexes were warmed by an
    earlier run, that was every journal, and the anchors were never written at all.

    SYNCHRONOUS and it stats every journal, so its callers run it in a thread
    (``asyncio.to_thread``): 13,812 stats plus the probes for the newest few is
    tens of milliseconds of syscalls, which is a stall the event loop this daemon
    serves HTTP from does not owe anyone.

    Walks newest-first and stops at ``limit`` rather than probing the whole store:
    on this machine 0 of 13,812 journals have a current cache, so the first
    ``limit`` journals examined are the answer, and a store where that is not true
    (a warm one) is where the early exit saves the most.

    A journal with no ``transcript.jsonl`` is not a candidate, and neither is a
    directory this process cannot read: both are skipped rather than reported.
    """
    defer_to_interactive_open()
    from local_operator.session import compression

    sessions_dir = Path(root) / "sessions"
    journals: list[tuple[float, str, os.stat_result]] = []
    try:
        with os.scandir(sessions_dir) as it:
            for entry in it:
                try:
                    if not entry.is_dir():
                        continue
                    observed = compression.observe_transcript_source(
                        Path(entry.path), plain_only=True
                    )
                except OSError:
                    continue
                if observed is None:
                    continue
                _name, st = observed
                journals.append((st.st_mtime, entry.name, st))
    except OSError:
        return []
    journals.sort(key=lambda item: (item[0], item[1]), reverse=True)
    use_head_only = probe_index is _DEFAULT_PROBE_INDEX
    candidates: list[str] = []
    for _mtime, session_id, st in journals:
        if len(candidates) >= limit:
            break
        needs = False
        try:
            needs = (
                not _index_head_ready(root, session_id, st)
                if use_head_only
                else probe_index(root, session_id).state != "ready"
            )
        except Exception:  # noqa: BLE001 — fall through to the anchor test
            logger.debug("index prewarm: probe failed for %s", session_id, exc_info=True)
        if not needs and not _anchor_current(sessions_dir / session_id):
            needs = True
        if needs:
            candidates.append(session_id)
    return candidates


def sessions_needing_replay(root: str | Path, *, limit: int = PREWARM_REPLAYS) -> list[str]:
    """The ``limit`` newest journals whose cold replay THIS PROCESS has not cached.

    A DIFFERENT QUESTION FROM :func:`sessions_needing_warm`, and it must be asked
    separately rather than by reusing that selection. That one asks whether a
    journal's ON-DISK caches are current, and a store warmed once answers "yes"
    for the journals a user is most likely to open — the exact set the replay pass
    exists for. The replay cache is PROCESS-LOCAL and empty at every core start
    (see :mod:`local_operator.session.replay_cache`), so its question is "is this
    key in THIS process's cache", and the newest journals answer it by the same
    mtime order the index pass uses.

    The key is built exactly as the reader builds it for a cold open
    (``want_checkpoint`` -- a checkpoint is REQUIRED, the spend record
    OPPORTUNISTIC -- no cursor, non-strict cut), so a materialized entry is the
    one that open will look up. A journal whose ``replay`` is already cached is
    skipped: re-materializing it would be a second parse for a hit, and
    ``load_cold_replay`` would answer from memory anyway.

    SYNCHRONOUS and it stats/keys every journal, so its caller runs it in a thread
    (``asyncio.to_thread``), for the reason :func:`sessions_needing_warm` states.
    """
    defer_to_interactive_open()
    from local_operator.resume import is_user_session_origin, session_origin
    from local_operator.session import compression

    root_path = Path(root)
    sessions_dir = root_path / "sessions"
    service = _service_session_ids(root_path)
    journals: list[tuple[float, str]] = []
    try:
        with os.scandir(sessions_dir) as it:
            for entry in it:
                if entry.name in service:
                    continue
                try:
                    if not entry.is_dir():
                        continue
                    observed = compression.observe_transcript_source(
                        Path(entry.path), plain_only=True
                    )
                except OSError:
                    continue
                if observed is None:
                    continue
                if observed[1].st_size > _WARM_REPLAY_MAX_RAW_BYTES:
                    continue
                journals.append((observed[1].st_mtime, entry.name))
    except OSError:
        return []
    # Sort newest-first BEFORE reading origin.json so we only inspect origins
    # until ``limit`` eligible uncached user conversations are collected.
    journals.sort(reverse=True)
    candidates: list[str] = []
    for _mtime, session_id in journals:
        if len(candidates) >= limit:
            break
        entry_dir = sessions_dir / session_id
        if not is_user_session_origin(session_origin(entry_dir)):
            continue
        key = _cold_replay_key(entry_dir)
        if key is not None and cached_replay(key) is None:
            candidates.append(session_id)
    return candidates


def _cold_replay_key(directory: Path) -> "ReplayKey | None":
    """The key a cold open of ``directory`` looks up, or ``None`` when absent.

    ONE SPELLING, shared by the selection above and the preheat below, so the two
    cannot disagree about which read they are preparing -- and so a later edit
    cannot make the pass preheat a key no reader asks for.
    """
    return replay_key(
        directory,
        through_id=None,
        strict_cut=False,
        checkpoint_types=(FRONTEND_CHECKPOINT_CUSTOM_TYPE,),
        opportunistic_types=(SESSION_SPEND_CUSTOM_TYPE,),
    )


def start_session_warm(root: str | Path, session_id: str, *, executors: Any = None) -> bool:
    """Warm ONE session's index now — the per-session path — and return at once.

    WHY IT EXISTS. The queue above covers the newest journals once, at core start. A
    conversation opened minutes later has no such pass and pays the cold index scan
    on whoever opens it. A client that knows which session it is about to open can
    ask for that work now, on a background task.

    THE ANCHOR WRITE RIDES ALONG, on its own task beside the refresh, and it is the
    half that is NEW work on every open: the queue above warms the newest journals at
    core start, while the anchor a given open needs is the one for the session being
    opened. It is deferred to that task rather than skipped — the write is a
    whole-file scan for a checkpointless journal and must not run on the request's
    time.

    NEVER RAISES and NEVER BLOCKS: the caller is an HTTP handler. The scan is the
    same single-flight task ``start_refresh`` hands out, so a second request — or the
    startup queue — joins it rather than repeating it. Returns whether work was
    scheduled; a joiner, or a machine under disk pressure, gets ``False`` and no
    error.
    """
    reason = skip_reason(root)
    if reason is not None:
        logger.debug("session warm skipped (%s)", reason)
        return False
    exec_token = _REFRESH_EXECUTORS.set(executors) if executors is not None else None
    try:
        # The module-level import, deliberately: a local one would shadow the name
        # every other call in this file goes through, and with it the seam a test
        # (or a caller) uses to see that the refresh was scheduled.
        start_refresh(root, session_id)
    except Exception:  # noqa: BLE001 — a hint must never be the failure of a request
        logger.debug("session warm could not be scheduled", exc_info=True)
        return False
    finally:
        if exec_token is not None:
            _REFRESH_EXECUTORS.reset(exec_token)
    # THE ANCHOR WRITE RIDES ALONG, on its own task: it is a whole-file scan for a
    # checkpointless journal and must not run on the request's time any more than the
    # index scan does. Held in ``_TASKS`` so the loop cannot collect it mid-flight.
    anchor_task = asyncio.get_running_loop().create_task(
        _write_anchor(root, session_id, executors=executors)
    )
    _TASKS.add(anchor_task)
    anchor_task.add_done_callback(_TASKS.discard)
    return True


async def _write_anchor(root: str | Path, session_id: str, *, executors: Any = None) -> None:
    """Write one session's tail anchor, with the queue's own exception contract.

    WHY IT IS WRAPPED (review round 4, F19): this runs on a task nobody retrieves, so
    a raise inside it becomes an unretrieved-task exception rather than a line in the
    log — and the queue's call of the same writer already states the intent, that "an
    unwritable anchor is a slower read, not a failure". Two anchors landing at once is
    the single-flight guard's business (``_ANCHOR_IN_FLIGHT``): the second caller
    returns without scanning. A named helper rather than a closure so the contract is
    callable in a test.
    """
    try:
        await _run_bg(executors, write_tail_anchor, root, session_id)
    except Exception:  # noqa: BLE001 — an unwritable anchor is a slower read, not a failure
        logger.debug("tail anchor not written for %s", session_id, exc_info=True)


def _is_archived(directory: Path) -> bool:
    """Whether this session's transcript is stored compressed.

    Both prewarm selectors walk the store to find journals a READER will scan:
    a tail anchor names a plain inode, and a warmed index/replay is materialised
    from plain bytes. An archive is skipped here and restored by the reader that
    actually opens the session, so the pass never decompresses the store.
    """
    from local_operator.session import compression

    return compression.archive_path(directory) is not None


def _anchor_current(directory: Path) -> bool:
    """Whether this journal's tail anchor already describes its current version.

    A stat and a small read, deliberately — NOT
    ``tail_anchor.validate_anchor``, which scans everything appended since the
    record. That scan is the right price for a reader about to skip a whole-file
    walk and the wrong price for a selector that runs over the newest journals on
    every core start: a journal the selector wrongly calls current is simply
    re-checked by ``write_tail_anchor``, which does validate before writing.
    """
    from local_operator.session.tail_anchor import drop_anchor, read_anchor

    if _is_archived(directory):
        # An anchor cannot describe an archive. Drop a stale one and settle the
        # question as "nothing to do", or the selector reports this journal as
        # needing a warm on every pass.
        drop_anchor(directory)
        return True
    try:
        stat = (directory / TRANSCRIPT_FILENAME).stat()
    except OSError:
        return False
    settled = _NO_ANCHOR_NEEDED.get(str(directory))
    if settled == (stat.st_ino, stat.st_size):
        if isinstance(_NO_ANCHOR_NEEDED, OrderedDict):
            _NO_ANCHOR_NEEDED.move_to_end(str(directory))
        # Asked and answered in this process: this journal needs no sidecar (see
        # ``_NO_ANCHOR_NEEDED``). Without this the degraded pass spins on it forever.
        return True
    if _settled_on_disk(directory) and _companion_answers(directory.parent.parent, directory.name):
        # Asked and answered by an EARLIER process, and the pin still holds (see
        # ``SETTLED_DIRNAME``): without this every serve start re-selected it and
        # hydrated an index its open path no longer reads. COMPANION-FIRST ONLY,
        # deliberately: a smaller journal's open reads the RESIDENT index first,
        # so the per-start warm it gets by being re-selected is the warm the queue
        # exists for, and it stays exactly as it was.
        #
        # AND ONLY WHILE THE COMPANION READS ``ready`` (PR #4398 QA, Q1). The
        # record settles the ANCHOR question; it says nothing about the companion
        # the open path actually reads. A companion that is missing or names
        # another derivation (a read-model ``SCHEMA`` bump renames every one, a
        # serve stopped before ``_publish_when_idle``, a pruned or failed publish)
        # would otherwise never be rebuilt at boot, and the first click would pay
        # the whole resident hydration. Falling through re-selects the journal, and
        # ``warm_index_cache``'s own ``_companion_answers`` check then refreshes it.
        # ``_companion_answers`` is itself size-gated (``companion_first``), and
        # the selector runs on a worker thread, so its head read is allowed here.
        return True
    if _rewritten_since_record(directory, stat):
        return False
    anchor = read_anchor(directory)
    if anchor is None:
        return False
    return anchor.checkpoint_absent and anchor.inode == stat.st_ino and anchor.size == stat.st_size


def _settled_path(directory: Path) -> Path | None:
    """The durable settlement record for the journal in ``directory``, or ``None``.

    ``directory`` is ``<config>/sessions/<id>``, so the config dir is two levels up;
    an id that cannot name a file has no record (and is simply re-asked).
    """
    if not _SETTLED_STEM.fullmatch(directory.name):
        return None
    return directory.parent.parent / "cache" / SETTLED_DIRNAME / f"{directory.name}.json"


def settled_record_path(config_dir: str | Path, session_id: str) -> Path | None:
    """The settlement record a session id names, for ``cleanup._drop_session_sidecars``.

    The record lives under ``cache/``, outside the session directory, so removing
    the directory never took it (PR #4398 review, m1); the remover clears it by
    this name. ``None`` for an id the stem allow-list refuses, which never had one.
    """
    return _settled_path(Path(config_dir) / "sessions" / session_id)


def _settled_on_disk(directory: Path) -> bool:
    """Whether a persisted :class:`NoAnchorPin` still settles this journal.

    A miss for every doubt — absent, unreadable, another schema, another reason, or
    a pin ``tail_anchor.pin_holds`` refuses (replaced, shrunk, regrown over the
    pinned row, or rewritten in place at the same size). A miss only means the
    journal is asked again, which is the pre-record behaviour.
    """
    path = _settled_path(directory)
    if path is None:
        return False
    try:
        with path.open(encoding="utf-8") as handle:
            recorded_ns = os.fstat(handle.fileno()).st_mtime_ns
            raw = json.load(handle)
    except (OSError, ValueError):
        return False
    if not isinstance(raw, dict) or raw.get("schema") != _SETTLED_SCHEMA:
        return False
    inode, size, digest, reason = (raw.get(k) for k in ("inode", "size", "tail_digest", "reason"))
    if type(inode) is not int or type(size) is not int:
        return False
    if not isinstance(digest, str) or not isinstance(reason, str):
        return False
    return pin_holds(directory, NoAnchorPin(inode, size, digest, reason), recorded_ns=recorded_ns)


def _write_settled(directory: Path, pin: NoAnchorPin) -> bool:
    """Persist ``pin`` atomically (PID-suffixed temp + ``os.replace``); never raises.

    The same idiom ``cold_metadata.write_cold_metadata`` uses: two processes that
    settle one journal each write a whole document, and the later one wins.
    """
    path = _settled_path(directory)
    if path is None:
        return False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(
            path,
            json.dumps(
                {
                    "schema": _SETTLED_SCHEMA,
                    "inode": pin.inode,
                    "size": pin.size,
                    "tail_digest": pin.tail_digest,
                    "reason": pin.reason,
                }
            ),
            hidden=True,
        )
        return True
    except OSError:
        # The writer has already removed its own temp.
        logger.debug("prewarm settlement not written for %s", directory, exc_info=True)
        return False


def _companion_answers(root: str | Path, session_id: str) -> bool:
    """Whether the open path answers this journal from its companion, unhydrated.

    WHY THE WARM SKIPS THESE (#4362 QA, observation O1). Since #4362 a journal at
    or above ``transcript_index.COMPANION_FIRST_MIN_BYTES`` opens from the
    persisted read-model companion and no longer arms a resident hydration, so a
    warm that hydrates it buys the open nothing and costs ~1.2 ms of GIL-held serve
    CPU per journal MB plus the index's RSS — seconds on the operator's 174-827 MB
    journals, at boot, beside the first sidebar clicks.

    ONLY A ``ready`` COMPANION COUNTS: ``index_read_model.header`` reads the cached
    index's head and one stat of the journal, and answers ``ready`` only when the
    companion for THAT derivation exists and the journal has not moved since. A
    missing or stale companion keeps the warm, because then the refresh is real
    catch-up work that publishes the companion the next open (and the next start)
    reads. Below the line nothing changes: small journals still warm resident.
    WORKER-THREAD ONLY (a file read).
    """
    from local_operator.session import index_read_model

    if not companion_first(root, session_id):
        return False
    try:
        return index_read_model.header(root, session_id).state == "ready"
    except Exception:  # noqa: BLE001 — an unreadable companion means "warm as before"
        logger.debug("index prewarm: companion check failed for %s", session_id, exc_info=True)
        return False


def _rewritten_since_record(directory: Path, journal: os.stat_result) -> bool:
    """Whether the journal's inode metadata moved after the anchor was published.

    THE PREWARM HALF OF THE DESKTOP REWRITE GUARD
    (``server.utils.desktop_sessions._checkpoint_proven_absent``, #2941). That reader
    refuses a record when the journal has not grown and its ``st_ctime_ns`` is at or
    past the record file's ``st_mtime_ns``: the journal's bytes below the recorded
    size are trusted by the boundary digest, and a same-size in-place rewrite is the
    one change that digest cannot see. A plain ``chmod``/``chown`` (or a backup
    tool's metadata restore) moves ctime the same way, and no reader can tell those
    apart, so the reader answers "cannot tell" and takes the full walk.

    AT OR PAST, NOT NEWER — copied from the reader, never re-derived. Coarse
    filesystem timestamps put an untouched journal's ctime EQUAL to the record's
    mtime, and a strict test there lets a same-tick rewrite through on the open
    path (CI, #2941 shard test(3.12,2)). Two spellings of one decision would let the
    reader refuse what this function calls current, and the record would then be
    trusted by the selector while the open path ignored it, or rebuilt every pass.

    WHY IT IS HERE AT ALL: without it the selector sees an unchanged inode/size and
    calls the record current, ``write_tail_anchor`` sees ``validate_anchor`` pass
    and returns early, and a metadata bump would leave the cold open on the full
    walk for good. Answering "stale" makes the next pass rebuild the record once
    (one ``build_anchor`` scan, off the hot path), which is exactly the work
    prewarm exists to do.

    RESIDUAL, disclosed rather than papered over: on a filesystem too coarse to
    separate the journal's ctime from the newly written record's mtime, the rebuilt
    record still cannot be trusted, so those journals pay one ``build_anchor`` scan
    per prewarm pass instead of once. That is a bounded, off-hot-path cost and it is
    paid rather than weakening the reader; stamping the validated ctime into a new
    record field would settle it if it ever proves measurable.

    Same-size only: a grown journal is the append path, whose ctime moves by
    construction and whose suffix the validator already scans.
    """
    from local_operator.session.tail_anchor import anchor_path

    try:
        record = os.stat(anchor_path(directory))
    except OSError:
        return False
    anchor = read_anchor(directory)
    return (
        anchor is not None
        and journal.st_size == anchor.size
        and journal.st_ctime_ns >= record.st_mtime_ns
    )


async def warm_index_cache(
    root: str | Path, *, limit: int = PREWARM_JOURNALS, executors: Any = None
) -> int:
    """Warm up to ``limit`` journals, one at a time; returns how many were started.

    SEQUENTIAL ON PURPOSE. The scan is CPU-bound in this process and the daemon is
    also serving HTTP; one at a time is the rate that keeps the loop responsive,
    and ``await asyncio.sleep(0)`` between journals is what gives the loop its turn
    even when a scan returns without suspending.

    The guard is re-checked before EVERY journal: a host that becomes busy
    mid-warm keeps whatever was already warm and drops the rest, which is the
    right way round — the queue has no one waiting on it.
    """
    reason = skip_reason(root)
    if reason is not None:
        logger.debug("index prewarm skipped (%s)", reason)
        return 0
    exec_token = _REFRESH_EXECUTORS.set(executors) if executors is not None else None
    try:
        candidates = await _run_bg(executors, sessions_needing_warm, root, limit=limit)
        # DEGRADED MODE: a host that is already busy gets ONE journal this pass instead
        # of a refused queue, and the pass after it — the next core start, or a request
        # that asks for its own session (:func:`start_session_warm`) — can do one more.
        measured_load = load_per_cpu()
        if measured_load is not None and measured_load >= PREWARM_HARD_LOAD_PER_CPU:
            candidates = []
            logger.debug(
                "index prewarm skipped degraded slot (load: %.2f per CPU >= %.1f)",
                measured_load,
                PREWARM_HARD_LOAD_PER_CPU,
            )
        else:
            already_busy = pace_reason(load=measured_load)
            if already_busy is not None:
                candidates = candidates[:1]
                logger.debug("index prewarm degraded (%s): one journal this pass", already_busy)
        started = 0
        for position, session_id in enumerate(candidates):
            # AFTER the first, not before it: the degraded pass is allowed the one
            # journal it came for.
            later = pace_reason() if position else None
            if later is not None:
                logger.debug("index prewarm dropped after %d journals (%s)", started, later)
                break
            try:
                await _run_bg(executors, write_tail_anchor, root, session_id)
            except Exception:  # noqa: BLE001 — an unwritable anchor is a slower read, not a failure
                logger.debug("tail anchor not written for %s", session_id, exc_info=True)
            if await _run_bg(executors, _companion_answers, root, session_id):
                # The anchor half above still ran (cheap, and persisted); only the
                # whole-index hydration is skipped — see ``_companion_answers``.
                logger.debug("index prewarm: %s served by its companion; no hydration", session_id)
                await asyncio.sleep(0)
                continue
            try:
                task, was_started = start_refresh(root, session_id)
                await task
            except Exception:  # noqa: BLE001 — one unreadable journal must not end the warm
                logger.debug("index prewarm failed for %s", session_id, exc_info=True)
                await asyncio.sleep(0)
                continue
            started += 1 if was_started else 0
            await asyncio.sleep(0)
        logger.debug("index prewarm started %d refresh(es)", started)
        # THE REPLAY PASS RAINS LAST and on purpose: the index scan is bounded and cheap
        # (single-digit to tens of ms) while the replay parse is the heavy one, so the
        # cheap work lands first and a host that turns busy mid-startup still got its
        # indexes even if the replays are dropped. Neither pass is ever on a request's
        # time; both reuse the existing single-flights.
        try:
            await (
                warm_replay_cache(root, limit=min(limit, PREWARM_REPLAYS), executors=executors)
                if executors is not None
                else warm_replay_cache(root, limit=min(limit, PREWARM_REPLAYS))
            )
        except Exception:  # noqa: BLE001 — the preheat is an optimisation, never the answer
            logger.debug("replay prewarm unavailable", exc_info=True)
        return started
    finally:
        if exec_token is not None:
            _REFRESH_EXECUTORS.reset(exec_token)


def _build_cold_replay_background(directory: str | Path, **kwargs: Any) -> Any:
    """The prewarm's cold replay build: gives way while an interactive open is live.

    ``build_cold_replay`` is shared with the interactive cold-open reader, which
    defers itself (``AttachedSession.cold`` awaits the async deferral with its
    own session exemption); the prewarm's worker has no such exemption and is
    never awaited by an open it would otherwise starve -- except when a reader
    races the preheat and joins ``load_cold_replay``, which is why the deferral
    sits on THIS worker wrapper and not inside the shared builder.
    """
    defer_to_interactive_open()
    return build_cold_replay(directory, **kwargs)


async def warm_replay_cache(
    root: str | Path, *, limit: int = PREWARM_REPLAYS, executors: Any = None
) -> int:
    """Materialize up to ``limit`` journals' cold replays; returns how many landed.

    THE COMPANION PASS TO :func:`warm_index_cache`, over the SAME newest journals,
    for the cost that pass does not touch: the first read of a large conversation
    parses its journal end to end (323-480 ms on 6.7 MB), and the parser only ever
    reads from the newest compaction forward — so the replay is a small window that
    a later open either pays once or finds already in
    :mod:`local_operator.session.replay_cache`. The cache is process-local and empty
    at every core start, so a warm here is what makes the first click after a
    restart a hit rather than a parse.

    NO RUNTIME IS SPAWNED AND NONE IS NEEDED. The cold replay is a read of durable
    rows (:func:`replay_cache.build_cold_replay`), the same one the desktop's cold
    facade pays on its first read; nothing here dials an owner. It writes exactly
    what a reader would have written, under the same key, so a subsequent open is a
    hit.

    SEQUENTIAL and BOUNDED, for :func:`warm_index_cache`'s reasons: one parse at a
    time keeps the loop responsive while the daemon serves HTTP, and
    ``await asyncio.sleep(0)`` between journals gives the loop its turn. The DISK
    guard is asked ONCE, at the top (:func:`warm_index_cache` asks it the same way,
    through the same :func:`skip_reason`): disk pressure is the one condition under
    which the pass must not write at all, so a full volume stops the whole pass
    before the first journal. The LOAD guard is re-checked between journals, so a
    host that turns busy mid-pass keeps whatever is warm and drops the rest.

    A FAILED JOURNAL NEVER FAILS THE PASS. One unreadable or oversize journal is
    logged and skipped: the queue has no one waiting on it and the reader that later
    opens that session pays its own parse exactly as it does today.
    """
    reason = skip_reason(root)
    if reason is not None:
        logger.debug("replay prewarm skipped (%s)", reason)
        return 0
    candidates = await _run_bg(executors, sessions_needing_replay, root, limit=limit)
    already_busy = pace_reason()
    if already_busy is not None:
        candidates = candidates[:1]
        logger.debug("replay prewarm degraded (%s): one journal this pass", already_busy)
    sessions_dir = Path(root) / "sessions"
    started = 0
    # OLDEST-FIRST, so the NEWEST journal is materialized LAST and therefore
    # survives the cache's LRU. ``sessions_needing_replay`` returns newest-first
    # (the order a user is most likely to open); inserting in that order would make
    # the newest the OLDEST entry the byte bound evicts first — measured: 8
    # materializations against a 48 MiB bound kept the OLDEST 3 and evicted the
    # newest, so the open that mattered still paid its parse. The selection order is
    # what the reader wants; the insertion order is what the bound wants, and they
    # are deliberately opposite.
    for position, session_id in enumerate(reversed(candidates)):
        later = pace_reason() if position else None
        if later is not None:
            logger.debug("replay prewarm dropped after %d journals (%s)", started, later)
            break
        directory = sessions_dir / session_id
        key = await _run_bg(executors, _cold_replay_key, directory)
        if key is None:
            continue
        if key.size > _WARM_REPLAY_MAX_RAW_BYTES:
            logger.debug(
                "replay prewarm: skipping oversized journal %s (%d bytes > %d cap)",
                session_id,
                key.size,
                _WARM_REPLAY_MAX_RAW_BYTES,
            )
            await asyncio.sleep(0)
            continue
        record_path, record_valid = await _run_bg(
            executors, _cold_record_plan, root, session_id, key
        )
        if record_valid and key.size > _WARM_REPLAY_VALID_RECORD_MAX_BYTES:
            logger.debug(
                "replay prewarm: skipping %s (%d bytes; on-disk cold record valid)",
                session_id,
                key.size,
            )
            await asyncio.sleep(0)
            continue
        # ``load_cold_replay`` IS the reader's own single-flight: a user who opens
        # this session while its preheat is in flight JOINS this task instead of
        # starting a second parse, and a key already materialized is answered from
        # memory (the selection above skips those, so in practice this starts the
        # read). The parse itself is threaded, like the reader's.
        try:
            replay = await load_cold_replay(
                key,
                lambda directory=directory, key=key, record_path=record_path: _run_bg(
                    executors,
                    _build_cold_replay_background,
                    directory,
                    key=key,
                    want_checkpoint=True,
                    through_id=None,
                    strict_cut=False,
                    # FILE THE COLD RECORD, at the path ``AttachedSession.cold``
                    # files it (``root`` is the config dir that owns
                    # ``sessions/``). The RAM entry above dies with this process;
                    # the record is the only part of this parse the NEXT start's
                    # first open can use, and without it most first opens missed
                    # (a real store: 827 of 850 recently touched journals had
                    # none). Same witness discipline as the open path, because it
                    # IS the open path's code: ``build_cold_replay`` files only
                    # after its after-read re-stat equals ``key``, and only for
                    # the cold-open request shape this call makes. ``None`` when
                    # a valid record already stands (``_record_path_to_file``).
                    metadata_path=record_path,
                ),
            )
        except Exception:  # noqa: BLE001 — one unreadable journal must not end the preheat
            logger.debug("replay prewarm failed for %s", session_id, exc_info=True)
            await asyncio.sleep(0)
            continue
        # COUNT ONLY WHAT THE CACHE ACTUALLY HOLDS. ``publish_replay`` REFUSES an
        # over-budget entry by returning it with ``retained == 0`` rather than
        # storing it, so the read still answers but nothing landed — counting that
        # as a materialization would over-report a cache the bound kept empty, on
        # exactly the large journals the number is watched for. A stored entry (fresh
        # or the rare already-cached hit the selection did not skip) carries its
        # retained size, which is why the test is ``> 0`` and not "no exception".
        if replay.retained > 0:
            started += 1
        await asyncio.sleep(0)
    logger.debug("replay prewarm materialized %d replay(s)", started)
    return started


def _cold_record_plan(
    root: str | Path, session_id: str, key: "ReplayKey"
) -> tuple[Path | None, bool]:
    """Return ``(metadata_path_to_write, on_disk_record_is_valid)`` for ``key``.

    WORKER-THREAD ONLY: reads and parses ``cold_replay/<session_id>.json`` when
    present. Returns ``(None, True)`` when the existing on-disk record already
    matches ``witness_for(key)``, ``(None, False)`` when ``session_id`` cannot
    name a safe cache file, and ``(path, False)`` when the record is missing,
    stale, or unreadable and should be filed.
    """
    defer_to_interactive_open()
    from local_operator.session.cold_metadata import read_cold_metadata, witness_for

    path = safe_metadata_path(root, session_id)
    if path is None:
        return None, False
    try:
        if read_cold_metadata(path, witness_for(key)) is not None:
            return None, True
    except Exception:  # noqa: BLE001 — an unreadable record is one to replace
        logger.debug("cold record check failed for %s", session_id, exc_info=True)
    return path, False


def _record_path_to_file(root: str | Path, session_id: str, key: "ReplayKey") -> Path | None:
    """Where this warm should file ``session_id``'s cold record, or ``None`` to skip.

    ``None`` when the record on disk is ALREADY VALID for ``key`` (PR #3009
    review MINOR-1): a journal untouched since the last boot would otherwise be
    re-filed with identical bytes at every start (a temp file plus a rename per
    journal, per boot). WORKER-THREAD ONLY: it reads and parses the record,
    which can be ~1 MB.
    """
    path, _valid = _cold_record_plan(root, session_id, key)
    return path


def write_tail_anchor(root: str | Path, session_id: str) -> bool:
    """Record that this journal's newest checkpoint row is ABSENT — the cold-read hint.

    Idempotent and cheap when the record already holds: the existing sidecar is
    validated first (one stat, plus a scan of anything appended since), so a
    journal warmed twice in one day costs one stat the second time. Returns
    whether a NEW record was written.
    """
    directory = Path(root) / "sessions" / session_id
    # The durable record exists only for companion-first journals (PR #4398 review,
    # m1/m2): below that line the selector never honours it, so writing one costs a
    # file per checkpointed session for nothing, and reading one would skip the
    # scan on a size the record does not describe. One stat; the same gate
    # ``_anchor_current`` applies through ``_companion_answers``.
    durable = companion_first(root, session_id)
    if durable and _settled_on_disk(directory):
        # Settled by an earlier pass and still pinned: nothing to prove, and the
        # backward scan below is the cost the record exists to skip. Mirrored into
        # the in-process record so the selector's F11 rule holds for this process.
        try:
            stat = (directory / TRANSCRIPT_FILENAME).stat()
        except OSError:
            return False
        _record_no_anchor_needed(str(directory), (stat.st_ino, stat.st_size))
        return False
    if validate_anchor(directory, read_anchor(directory)) is not None:
        try:
            journal = (directory / TRANSCRIPT_FILENAME).stat()
        except OSError:
            return False
        if not _rewritten_since_record(directory, journal):
            return False
        # Valid but older than the journal's last metadata change: the desktop
        # reader will not trust it, so rebuild it once (see
        # ``_rewritten_since_record``).
    # SINGLE-FLIGHT (F15): the expensive half is ``build_anchor``'s whole-file scan
    # for a checkpointless journal, and this writer is reachable from both the
    # startup queue and a warm request. The second caller leaves immediately; the
    # first one's result is the answer either way.
    key = str(directory)
    with _ANCHOR_LOCK:
        if key in _ANCHOR_IN_FLIGHT:
            return False
        _ANCHOR_IN_FLIGHT.add(key)
    try:
        # The whole-file anchor scan is background work nobody's first frame
        # waits on: give way while an interactive open is live.
        defer_to_interactive_open()
        anchor, pin = build_anchor_settled(directory)
        if anchor is None:
            if pin is not None and durable:
                # DURABLE when the reason survives any append (``NoAnchorPin``):
                # the next serve start reads this instead of re-selecting the
                # journal. The in-process record below still covers the rest.
                _write_settled(directory, pin)
            # SETTLE IT (F11): ``build_anchor`` returns None for a journal that
            # already carries the checkpoint row (nothing to prove) or cannot be
            # described at all. Either way there is nothing to write, and recording
            # which keeps the degraded pass from spending every pass on this journal.
            try:
                stat = (directory / TRANSCRIPT_FILENAME).stat()
            except OSError:
                return False
            _record_no_anchor_needed(key, (stat.st_ino, stat.st_size))
            return False
        return write_anchor(directory, preserve_selection_evidence(directory, anchor))
    finally:
        with _ANCHOR_LOCK:
            _ANCHOR_IN_FLIGHT.discard(key)


#: How many user conversations the model-metadata warm resolves. The replay
#: pass's bound, because it targets the same "opened first after a restart" set;
#: in practice the answer is the same handful of models, so every journal after the
#: first few costs only its (memoised) selection read.
PREWARM_MODELS = PREWARM_REPLAYS

#: Wall-clock budget for the WHOLE model warm, in seconds (review MINOR-1). One
#: resolution is already bounded by discovery's own ceilings (10 s for the
#: provider listing, 2-3 s for the keyless legs, one shared deadline), but eight
#: of them in sequence on a blackholed link would be minutes of background
#: requests after boot. Checked between journals; the one in flight finishes
#: under its own ceiling.
PREWARM_MODELS_BUDGET_S = 20.0


def _service_session_ids(root: Path) -> set[str]:
    """The sessions the daemon creates for itself at boot: Aida and the Librarian.

    Their identity is the session id each one's own ``state.json`` names — the
    same check ``aida.state.is_aida_session`` and
    ``librarian.state.is_librarian_session`` make. Neither carries an
    ``origin.json`` (the Librarian deliberately does not, so she stays visible on
    every surface), so the origin rule below cannot see them, and their
    transcripts are written at boot, so by mtime they are always the newest.
    """
    from local_operator.aida import state as aida_state
    from local_operator.librarian import state as librarian_state

    ids: set[str] = set()
    for reader in (aida_state.session_id_of, librarian_state.session_id_of):
        try:
            session_id = reader(root)
        except Exception:  # noqa: BLE001 — an unreadable state file is "no such session"
            logger.debug("model prewarm: service session state unreadable", exc_info=True)
            continue
        if session_id:
            ids.add(session_id)
    return ids


def _user_journal_mtime(entry: Path, service: set[str]) -> float | None:
    """``entry``'s plain-journal mtime when it is a USER conversation, else ``None``.

    ONE PREDICATE FOR BOTH BOOT WARMS (the model warm's ``_newest_journals`` and
    the replay warm's ``sessions_needing_replay``), so the two cannot disagree
    about which conversations a user opens. They did disagree, and the replay
    warm's single paced slot went to a boot-created service session (PR #3009
    review MAJOR-1). Excluded:

    * the service sessions named by their own state files (``service``, from
      :func:`_service_session_ids`; neither carries an ``origin.json``);
    * an ARCHIVE, found by the archive-aware resolver rather than a plain-name
      stat (the ``test_transcript_reads_are_archive_aware`` guard). A codec
      means only an archive is on disk, and the warms must not decompress the
      store (see ``_is_archived``). A session holding BOTH a plain journal and an
      archive resolves to the plain one, as every reader resolves it, so it is
      kept. A missing journal resolves to the plain path and fails the stat;
    * any session whose ``origin.json`` is not a user origin
      (``resume.is_user_session_origin``, THE visibility rule the pickers use).
      Asked LAST because it reads a file, after the two cheap rejections.

    The runtime STANDBYS a host warms at boot need no rule of their own: a
    standby has no session directory and no transcript until it is claimed
    (``session/runtime/standby.py``).
    """
    from local_operator.resume import is_user_session_origin, session_origin
    from local_operator.session import compression

    if entry.name in service:
        return None
    journal, codec = compression.transcript_source(entry)
    if codec is not None:
        return None
    try:
        mtime = journal.stat().st_mtime
    except OSError:
        return None
    if not is_user_session_origin(session_origin(entry)):
        return None
    return mtime


def _newest_journals(root: str | Path, *, limit: int) -> list[str]:
    """The ``limit`` most recently modified USER conversations, newest first.

    WHY THE FILTER (QA round 1, Q-1). On a booted store the two newest journals
    are the daemon's own service sessions, and the load guard then cut the pass
    to one journal — so the one warmed journal was never one the user opens.
    Excluded: archived journals; any session whose ``origin.json`` is not a
    user origin (``resume.is_user_session_origin``, THE visibility rule the
    pickers use — subagents, agent shells, configuration runs); and the
    service sessions named by their own state files — sorted by mtime BEFORE
    reading ``origin.json`` so only the top user candidates are opened.
    """
    from local_operator.resume import is_user_session_origin, session_origin
    from local_operator.session import compression

    root_path = Path(root)
    sessions_dir = root_path / "sessions"
    service = _service_session_ids(root_path)
    journals: list[tuple[float, str]] = []
    try:
        with os.scandir(sessions_dir) as it:
            for entry in it:
                if entry.name in service:
                    continue
                try:
                    if not entry.is_dir():
                        continue
                    observed = compression.observe_transcript_source(
                        Path(entry.path), plain_only=True
                    )
                except OSError:
                    continue
                if observed is None:
                    continue
                journals.append((observed[1].st_mtime, entry.name))
    except OSError:
        return []
    journals.sort(reverse=True)
    picked: list[str] = []
    for _mtime, session_id in journals:
        if len(picked) >= limit:
            break
        if is_user_session_origin(session_origin(sessions_dir / session_id)):
            picked.append(session_id)
    return picked


def _resolve_model(root: str | Path, session_id: str) -> bool:
    """Run the cold open's model resolution once; ``False`` when a leg could not answer.

    The SAME call ``cold_model.synthesise_cold_state`` makes, so whatever it
    caches is exactly what the open will look up — the import graph, the
    metadata memo, the listing document, and the selection memo. Imported here
    rather than at module scope: ``cold_model`` pulls the model-config stack, and
    this module is imported on daemon startup.

    The return value is the listing legs' own report
    (``catalogue.collect_unavailable``): a failed fetch, a backed-off one with no
    document, or a leg that raised. The pass stops on it, because a network that
    failed one listing will fail the next seven the same way.
    """
    from local_operator.model.catalogue import collect_unavailable
    from local_operator.session.cold_model import resolve_conversation_model

    defer_to_interactive_open()
    with collect_unavailable() as unavailable:
        resolve_conversation_model(Path(root), Path(root) / "sessions" / session_id)
    return not unavailable


async def _in_daemon_thread(fn: Callable[[], _T]) -> _T:
    """``await fn()`` on a DAEMON thread, so an in-flight request cannot hold exit.

    ``asyncio.to_thread`` uses the default executor, whose workers are joined at
    interpreter shutdown — a resolution parked in a provider read would then hold
    the daemon's exit for up to that request's timeout (review MINOR-1). Cancelling
    the awaiting task stops the pass; this is what stops the worker from mattering.
    """
    loop = asyncio.get_running_loop()
    future: asyncio.Future[_T] = loop.create_future()

    def deliver(outcome: Callable[[], None]) -> None:
        if not future.done():
            outcome()

    def run() -> None:
        serve_qos = sys.modules.get("local_operator.server.serve_qos")
        promote = getattr(serve_qos, "prioritize_worker_thread", None)
        if callable(promote):
            promote()
        try:
            result = fn()
        except BaseException as exc:  # noqa: BLE001 — relayed to the awaiting task
            error = exc
            loop.call_soon_threadsafe(deliver, lambda: future.set_exception(error))
        else:
            loop.call_soon_threadsafe(deliver, lambda: future.set_result(result))

    threading.Thread(target=run, name="lop-model-prewarm", daemon=True).start()
    return await future


async def warm_model_metadata(
    root: str | Path,
    *,
    limit: int = PREWARM_MODELS,
    budget_s: float = PREWARM_MODELS_BUDGET_S,
    executors: Any = None,
) -> int:
    """Resolve recently active conversations' models at boot; returns how many resolved.

    WHAT IT DOES ON THE WIRE (review MINOR-2). At daemon boot, with no user
    action, it resolves the saved models of the ``limit`` most recently active
    user conversations — including ones nobody opens in this process. That
    reaches exactly the endpoints, credentials and headers an open of those
    conversations would (the provider's ``/models`` listing with the stored
    credential, then the keyless price catalogues), because it IS the open's
    resolution; nothing new is sent, only sooner.

    WHY (l9-first-open-warm). The first cold open in a fresh daemon spent
    188-363 ms in ``synthesise_cold_state`` against 1-30 ms on every later open.
    The cost was not the journal: it was process warmup inside the model
    resolution. Measured on the 51.7 MB fixture (cProfile, fresh process):
    a SYNCHRONOUS ``GET /v1/models`` for the saved provider (~130-220 ms, from
    ``spec_for_target`` -> ``resolve_model_info`` -> discovery, run when no
    current listing document exists) plus ~25-40 ms of lazy imports
    (``providers.failover``, ``model.prices``, ``httpcore``, ``h11``). A HEALTHY
    answer is memoised for the day (``configure._resolve_model_info_cached``)
    and written as a listing document, so the daemon can pay it at boot rather
    than on the user's first click. A FAILED one is memoised only for
    ``configure.DEGRADED_MEMO_TTL_S``, so a boot that ran before the network was
    up cannot pin a degraded answer onto a later open.

    WHY NOT A NARROWER WARM. Importing the modules alone left the fetch on the
    open (measured 62-200 ms), and the fetch's target depends on the journal's
    SAVED selection, so the honest warm is the open's own resolution over the
    journals most likely to be opened. Any answer it caches is the one the open
    would have computed itself a moment later, so the first frame is unchanged.

    BOUNDS: sequential, one daemon thread at a time, the loop given a turn
    between journals; the disk guard refuses it outright; the load guard and
    ``budget_s`` stop it between journals; the first resolution that reports an
    unavailable leg stops it (offline, there is no point asking seven more times);
    and lifespan teardown cancels it (:func:`cancel_prewarm`).
    """
    reason = skip_reason(root)
    if reason is not None:
        logger.debug("model prewarm skipped (%s)", reason)
        return 0
    started = time.monotonic()
    candidates = await _run_bg(executors, _newest_journals, root, limit=limit)
    resolved = 0
    for position, session_id in enumerate(candidates):
        stop = pace_reason() if position else None
        if stop is None and position and time.monotonic() - started >= budget_s:
            stop = f"budget: {budget_s:.0f}s spent"
        if stop is not None:
            logger.debug(
                "model prewarm stopped after %d of %d user journals (%s)",
                resolved,
                len(candidates),
                stop,
            )
            return resolved
        try:
            answered = await _in_daemon_thread(
                lambda session_id=session_id: _resolve_model(root, session_id)
            )
        except Exception:  # noqa: BLE001 — a warm-up must never be the failure
            logger.debug("model prewarm failed for %s", session_id, exc_info=True)
            await asyncio.sleep(0)
            continue
        resolved += 1
        if not answered:
            logger.debug(
                "model prewarm stopped after %d of %d user journals (a listing was unavailable)",
                resolved,
                len(candidates),
            )
            return resolved
        await asyncio.sleep(0)
    logger.debug("model prewarm resolved %d of %d user journals", resolved, len(candidates))
    return resolved


async def cancel_prewarm() -> None:
    """Cancel every warm this module started and wait for them to unwind.

    For the daemon's lifespan TEARDOWN (review MINOR-1): the warms are optional
    work nobody is waiting on, and a pass still queued at shutdown would
    otherwise keep issuing requests while the server drains. Never raises.
    """
    tasks = list(_TASKS)
    for task in tasks:
        task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
    # A cancelled warm's worker thread may still hold a listing fetch lease; left
    # standing, the NEXT process's first cold read waits it out (QA round 2,
    # Q-2: 2209.5 ms). Only an unlink of our own lease files.
    try:
        from local_operator.model.catalogue import release_held_leases

        release_held_leases()
    except Exception:  # noqa: BLE001 — teardown of a warm-up must never be the failure
        logger.debug("listing lease release failed at shutdown", exc_info=True)


def start_index_prewarm(root: str | Path, *, executors: Any = None) -> asyncio.Task[Any] | None:
    """Spawn :func:`warm_index_cache` off the hot path; ``None`` when skipped.

    NEVER RAISES and NEVER BLOCKS: the caller is the daemon's ``lifespan``, where
    an escaping exception fails startup and where anything awaited is startup
    latency. The DISK guard is consulted HERE as well as inside the task so a
    machine that cannot afford the writes does not even get a task; load pressure
    does not suppress the task, it shortens the queue inside it. The returned task is
    held in :data:`_TASKS` until it settles.
    """
    try:
        reason = skip_reason(root)
        if reason is not None:
            logger.debug("index prewarm not started (%s)", reason)
            return None
        loop = asyncio.get_running_loop()
        task = loop.create_task(
            warm_index_cache(root, executors=executors)
            if executors is not None
            else warm_index_cache(root)
        )
        # ITS OWN TASK, not a step of the index queue: the index and replay passes
        # take seconds on a real store, and the model warm is mostly a network
        # wait that overlaps them for free. Queued behind them, a first click a
        # few seconds after boot would still pay the fetch.
        model_task = loop.create_task(
            warm_model_metadata(root, executors=executors)
            if executors is not None
            else warm_model_metadata(root)
        )
    except Exception:  # noqa: BLE001 — a warm-up must never be the failure
        logger.debug("index prewarm unavailable at startup", exc_info=True)
        return None
    for held in (task, model_task):
        _TASKS.add(held)
        held.add_done_callback(_TASKS.discard)
    return task
