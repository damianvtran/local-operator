"""The wake index: one small JSON file per wake-carrying session.

``<config_dir>/wakes/<session_id>.json`` answers, for a process that has no
session open, the one question a wake trigger needs: *which sessions have
schedules, and when is the next one due?* Absent file ⇒ no wakes.

**Derived, never authoritative.** The transcript's ``wake_schedules`` custom
entry (written by ``Session._persist_wake_schedules``) is the source of truth
for a session's schedules; this file is a projection of it that the session
rewrites immediately after every transcript append AND on every open (after
``_load_wake_schedules``). That second rewrite is the self-healing property:
a deleted, corrupt, or stale index entry is repaired the next time the
session is built, and an entry for a session whose schedules were emptied is
removed. Nothing ever reads this file to decide what a session's schedules
*are* — a reader that finds the file wrong should open the session, not
patch the file.

**Why it lives outside the session directory.** Two reasons, both about the
readers. The junk-session reap deletes whole session directories, and an
index that lived inside one would vanish with the transcript it describes
(correct) but also be invisible to a scan that does not want to open 4,000
session directories to find the twelve with wakes (not acceptable for a
process that ticks every minute). A flat ``wakes/`` directory holds exactly
one file per session that has something scheduled, so the scan is
O(sessions-with-wakes), and the directory is empty on the typical machine.

**Why this module must stay import-light.** Its readers are the wake
supervisor — a ~40 MB always-on process whose whole justification is that it
does NOT load the harness — and the TUI's session picker at boot, before any
session exists. Importing ``asyncio``, ``pydantic``, or anything under
``local_operator.session``/``harness`` here would put those on the
supervisor's resident set and on the picker's startup path, and it would
break the cold-boot rule that the picker opens no session. So: stdlib only.
Schedules are handled as plain dicts (the ``model_dump()`` form the transcript
already stores); the ``WakeSchedule`` type is imported for annotations only.
``tests/unit/test_import_graph.py`` pins this in a fresh interpreter.

Every writer here is best-effort *by contract with its caller*: the session
wraps the call so a failed index write can never break wake persistence — the
transcript entry is what matters, and the next open rebuilds the index.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:
    from local_operator.harness.wake import WakeSchedule
    from local_operator.stat_cache import StatDirCache

logger = logging.getLogger(__name__)

# Lazily constructed so importing ``wakes.store`` keeps its exact module-scope
# import closure pinned by ``tests/unit/test_import_graph.py``.
_DIR_CACHE: "StatDirCache[dict[str, Any]] | None" = None
_DIR_CACHE_LOCK = threading.Lock()


def _dir_cache() -> "StatDirCache[dict[str, Any]]":
    global _DIR_CACHE
    cache = _DIR_CACHE
    if cache is None:
        with _DIR_CACHE_LOCK:
            cache = _DIR_CACHE
            if cache is None:
                from local_operator.stat_cache import StatDirCache

                cache = StatDirCache(maxsize=1024)
                _DIR_CACHE = cache
    return cache


#: Subdirectory of the config dir holding one ``<session_id>.json`` per
#: wake-carrying session. Flat, not nested under ``sessions/``: see the module
#: docstring for why the index deliberately does not live with the transcript.
WAKES_DIRNAME = "wakes"

#: Bumped only on an incompatible change to the entry shape. Readers skip
#: entries whose schema they do not understand rather than guess, and the
#: owning session rewrites the entry on its next open — so a schema bump
#: heals itself the same way a deleted file does.
INDEX_SCHEMA = 1


def wakes_dir(config_dir: Path) -> Path:
    return Path(config_dir) / WAKES_DIRNAME


def entry_path(config_dir: Path, session_id: str) -> Path:
    return wakes_dir(config_dir) / f"{session_id}.json"


def _schedule_dict(schedule: "WakeSchedule | Mapping[str, Any]") -> dict[str, Any]:
    """Accept either the pydantic model or its already-dumped dict.

    Duck-typed on ``model_dump`` rather than an ``isinstance`` check so this
    module never imports the model at runtime (see the import-light rule).
    """
    if isinstance(schedule, Mapping):
        return dict(schedule)
    dump = getattr(schedule, "model_dump", None)
    if callable(dump):
        dumped = dump()
        if isinstance(dumped, Mapping):
            return dict(dumped)
    raise TypeError(f"not a wake schedule: {schedule!r}")


def is_held(entry: Mapping[str, Any] | None) -> bool:
    """Whether an entry is parked: ``stopped_at`` or Aida's ``held_at``.

    ONE predicate for both markers because they mean the same thing to every
    reader that ACTS on them — this session must not fire until someone
    reopens it (``stopped_at``, the stop lever's) or resumes it (``held_at``,
    the pause lever's, written by ``local_operator.aida.proactive.pause`` and
    cleared by resume). Kept beside the entry shape so a reader does not have
    to know both key names, and so a future park marker has one place to land.

    The two are deliberately separate keys rather than one: reopening a
    stopped session must not resume a paused Aida, and resuming her must not
    un-stop a session the user ended. Readers that only ask "will this fire"
    ask this; readers that OWN one of the levers keep naming their own key
    (``clear=("stopped_at",)`` on the open-time rewrite, ``clear=("held_at",)``
    on resume).
    """
    if not isinstance(entry, Mapping):
        return False
    return bool(entry.get("stopped_at") or entry.get("held_at"))


def next_due_at(entry: Mapping[str, Any]) -> int | None:
    """Earliest ``next_due_at`` (epoch ms) across an entry's schedules, or
    ``None`` when the entry carries none. Tolerates malformed rows: a
    supervisor scanning many entries must not die on one bad file."""
    earliest: int | None = None
    for raw in entry.get("schedules") or ():
        if not isinstance(raw, Mapping):
            continue
        due = raw.get("next_due_at")
        if isinstance(due, bool) or not isinstance(due, int):
            continue
        if earliest is None or due < earliest:
            earliest = due
    return earliest


def _parse_entry_file(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        logger.warning("wake index: unreadable entry %s; treating as absent", path, exc_info=True)
        return None
    if not isinstance(data, dict) or data.get("schema") != INDEX_SCHEMA:
        logger.warning("wake index: skipping entry %s with unknown schema", path)
        return None
    if path.name.endswith(".json"):
        # The filename is the lookup key; normalize ``session_id`` once at
        # parse time (before caching) so read-only scans (``clone=False``)
        # never mutate the shared cached dict.
        data["session_id"] = path.name[: -len(".json")]
    return data


def read_entry(config_dir: Path, session_id: str) -> dict[str, Any] | None:
    """One session's entry, or ``None`` when absent or unreadable.

    Unreadable is treated exactly like absent — "no wakes known" — because
    the transcript is the truth and the next open rewrites the file. A
    reader that raised on a half-written file would take down a scan over
    every other session for one bad entry.
    """
    return _dir_cache().get_entry(entry_path(config_dir, session_id), _parse_entry_file)


def read_index(config_dir: Path, *, clone: bool = True) -> dict[str, dict[str, Any]]:
    """Every readable entry keyed by session id. A missing directory is an
    empty index — the common case on a machine that has never set a wake.

    Pass ``clone=False`` ONLY when the caller treats every returned entry and
    nested list/dict as strictly read-only (for example ``DesktopFeed``'s 1 Hz
    status probe), avoiding per-tick ``clone_json`` allocations on cache hits.
    """
    return read_index_report(config_dir, clone=clone)[0]


def is_patience_row(row: Any) -> bool:
    """Whether ``row`` is a HIDDEN patience wait (model or dumped dict alike).

    Defined HERE, beside the index readers, so every consumer that must
    subtract these rows to answer a human question — the picker's armed-wake
    count, the CLI listing, the desktop listing and feed, the dormant-count
    receipt — makes the same call rather than each filtering a shape the next
    reader cannot see. Two readers must stay UNFILTERED on purpose: the wake
    supervisor (a hidden timer still engages a runtime) and the session (it
    owns the rows and delivers them hidden).
    """
    kind = row.get("kind") if isinstance(row, Mapping) else getattr(row, "kind", None)
    return str(kind or "") == "patience"


def is_ask_timeout_row(row: Any) -> bool:
    """Whether ``row`` is a HIDDEN queued-ask deadline (model or dumped dict).

    The queue's timer rides this same engine deliberately (design D10: a second
    timer substrate beside the wake supervisor is the defect class this
    subsystem exists to avoid), so it appears in the same ``schedules`` lists
    every wake surface reads — and it must be invisible to all of them for the
    same reason a patience wait is: it is a mechanism, not a reminder the user
    or the model set.
    """
    kind = row.get("kind") if isinstance(row, Mapping) else getattr(row, "kind", None)
    return str(kind or "") == "ask_timeout"


def is_cache_keepalive_row(row: Any) -> bool:
    """Whether ``row`` is a HIDDEN prompt-cache keep-alive (model or dumped dict).

    Armed by the session at turn end (``compaction/keepalive.py``) so the
    supervisor relaunches a runtime to re-read the cached prefix before it
    expires. A mechanism, like ``ask_timeout``: no human surface may show it.
    """
    kind = row.get("kind") if isinstance(row, Mapping) else getattr(row, "kind", None)
    return str(kind or "") == "cache_keepalive"


def is_internal_wake_row(row: Any) -> bool:
    """Whether ``row`` is one of the HIDDEN internal timers (patience ∪
    ask_timeout ∪ cache_keepalive).

    ONE predicate for every HUMAN-SURFACE subtraction — the picker's armed-wake
    count, the CLI listing, the desktop listing and feed, the wake tool's own
    list op, the visible catch-up fold — so that adding a third internal kind
    later cannot leak a row through one surface that forgot to learn its name
    (the review finding that produced ``is_patience_row``).

    The narrow predicate is still the right one where the code is ABOUT
    patience: its own cap, its cancel path and its watermark delivery read
    ``is_patience_row`` directly. Only the question "may a human see this?"
    takes the union.
    """
    return is_patience_row(row) or is_ask_timeout_row(row) or is_cache_keepalive_row(row)


def scheduled_rows(rows: Sequence[Any]) -> list[Any]:
    """The rows a human surface may show: everything except the internal timers."""
    return [row for row in rows or () if not is_internal_wake_row(row)]


def read_index_report(
    config_dir: Path, *, clone: bool = True
) -> tuple[dict[str, dict[str, Any]], bool]:
    """``(entries, read_error)`` — :func:`read_index` plus whether the
    DIRECTORY could not be listed.

    The two empty answers are different claims and one caller has to tell them
    apart. "The directory is not there" means no wakes, which is the ordinary
    state of a machine that never scheduled one; "the directory is there and
    unreadable" means this process does not know, and rendering it as "no
    schedules" is the painted-frame-contradicts-the-process defect this
    subsystem exists to remove. The distinction lives HERE, beside the read it
    describes, rather than as a second listdir in the caller that could drift
    from this one.

    A per-ENTRY failure is deliberately not reported: ``read_entry`` treats a
    corrupt or unknown-schema file as absent, which is the store's documented
    contract (the owning session rewrites it on its next open), and folding
    that into ``read_error`` would make one bad row speak for the whole store.

    When ``clone=False``, entries are returned straight from the stat-validated
    cache without ``clone_json`` deep copies; callers MUST NOT mutate them.
    """
    directory = wakes_dir(config_dir)
    try:
        if clone:
            scanned = _dir_cache().scan_entries(
                directory,
                _parse_entry_file,
                suffix=".json",
                skip_dotfiles=True,
                raise_on_error=True,
            )
        else:
            scanned = _dir_cache().scan_entries(
                directory,
                _parse_entry_file,
                suffix=".json",
                skip_dotfiles=True,
                copy_fn=None,
                raise_on_error=True,
            )
    except OSError:
        logger.warning("wake index: cannot list %s", directory, exc_info=True)
        return {}, True
    index: dict[str, dict[str, Any]] = {}
    for name, entry in scanned:
        session_id = name[: -len(".json")]
        # ``_parse_entry_file`` already normalized ``session_id`` before
        # caching. Keep the fallback non-mutating on ``clone=False`` in case a
        # test monkeypatches ``_parse_entry_file``.
        if entry.get("session_id") != session_id:
            if clone:
                entry["session_id"] = session_id
            else:
                entry = {**entry, "session_id": session_id}
        index[session_id] = entry
    return index, False


def write_entry(
    config_dir: Path,
    session_id: str,
    *,
    cwd: str,
    schedules: "Sequence[WakeSchedule | Mapping[str, Any]]",
    preserve: Mapping[str, Any] | None = None,
    clear: tuple[str, ...] = (),
) -> Path | None:
    """Write (replace) one session's entry. Returns the path, or ``None``
    when no schedules or goal-only park/stop marker remain.

    ``preserve`` is an existing entry whose unknown keys should survive the
    rewrite (today: ``stopped_at``, which a later change uses to keep a
    stopped session's wakes dormant). Keys named in ``clear`` are dropped even
    if present in ``preserve`` — the open-time rewrite clears ``stopped_at``
    because opening a session is what un-stops it.

    Staged write + ``os.replace`` so a reader never sees a torn file: the
    supervisor may scan while the session writes, and ``replace`` is atomic
    on every platform we run on. The temp name starts with ``.`` so the
    directory scan in :func:`read_index` skips it.
    """
    rows = [_schedule_dict(s) for s in schedules]
    path = entry_path(config_dir, session_id)
    entry: dict[str, Any] = {}
    if preserve:
        # Unknown keys ride along untouched; the fields below are rewritten
        # from the caller's (authoritative) values regardless of what the
        # old file said.
        entry.update({k: v for k, v in preserve.items() if k not in clear})
    if not (entry.get("stopped_at") or entry.get("parked_at")):
        entry.pop("goal_only", None)
    if not rows and not entry.get("goal_only"):
        remove_entry(config_dir, session_id)
        return None
    entry.update(
        {
            "schema": INDEX_SCHEMA,
            "session_id": session_id,
            "cwd": cwd,
            "updated_at": int(time.time() * 1000),
            "schedules": rows,
        }
    )
    directory = path.parent
    directory.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=f".{session_id}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(entry, handle, separators=(",", ":"), sort_keys=True)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def remove_entry(config_dir: Path, session_id: str) -> bool:
    """Delete one session's entry. Idempotent: absent is success."""
    path = entry_path(config_dir, session_id)
    try:
        path.unlink()
    except FileNotFoundError:
        if _DIR_CACHE is not None:
            _DIR_CACHE.invalidate(path)
        return False
    if _DIR_CACHE is not None:
        _DIR_CACHE.invalidate(path)
    return True
