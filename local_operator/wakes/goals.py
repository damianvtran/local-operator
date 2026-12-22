"""Derive goal wakes from the owner's journal, not a second schedule to reconcile."""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

# A recovery probe is not the healthy turn loop. Match the existing five-minute
# residency sweep cadence so parking never turns an outage into a prompt storm.
GOAL_RETRY_S = 300.0

#: Flat derived index directory under ``<config_dir>/wakes/`` holding one tiny
#: ``<session_id>.json`` marker per active goal session plus ``.indexed-v1``.
#: ``sessions/<id>/goal.json`` remains the authoritative record (preserving
#: downgrade round-trips and ``session_dir`` mtime).
GOALS_INDEX_DIRNAME = "goals"
GOALS_INDEX_SENTINEL = ".indexed-v1"

#: Low-frequency self-heal sweep cadence in the supervisor so goal records
#: written by an older CLI build (that does not update ``wakes/goals/``) still
#: converge without reintroducing a per-tick ``sessions/*`` scan.
GOAL_INDEX_SELF_HEAL_S = 1800.0


def goals_index_dir(config_dir: Path) -> Path:
    return Path(config_dir) / "wakes" / GOALS_INDEX_DIRNAME


def goal_index_sentinel_path(config_dir: Path) -> Path:
    return goals_index_dir(config_dir) / GOALS_INDEX_SENTINEL


def is_goal_index_ready(config_dir: Path) -> bool:
    return goal_index_sentinel_path(config_dir).is_file()


def _valid_goal_session_id(session_id: str) -> bool:
    return (
        bool(session_id)
        and session_id not in {".", ".."}
        and not any(ch in session_id for ch in ("/", "\\", "\0"))
    )


def sync_goal_index_entry(config_dir: Path, session_id: str, payload: Mapping[str, Any]) -> None:
    """Best-effort sync of ``<config_dir>/wakes/goals/<session_id>.json``.

    Creates/replaces the marker when ``payload.get("status") == "active"`` and
    unlinks it for terminal or inactive statuses. Never raises so the
    authoritative ``sessions/<sid>/goal.json`` write is never disrupted.
    """
    if not _valid_goal_session_id(session_id):
        return
    directory = goals_index_dir(config_dir)
    target = directory / f"{session_id}.json"
    status = payload.get("status")
    if status == "active":
        data = json.dumps(
            {"session_id": session_id, "status": "active"},
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        try:
            directory.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=directory, prefix=f".{session_id}.", suffix=".tmp")
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(data)
                os.chmod(tmp, 0o600)
                os.replace(tmp, target)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
                raise
        except OSError:
            return
    else:
        with contextlib.suppress(OSError):
            target.unlink()


def backfill_goal_index(config_dir: Path) -> None:
    """Populate ``<config_dir>/wakes/goals/`` from ``sessions/*/goal.json`` + ``.indexed-v1``.

    Called by the wake supervisor on startup when ``.indexed-v1`` is absent and
    on its low-frequency self-heal cadence. No-op when ``sessions/`` does not
    exist yet so fresh installs stay clean.
    """
    from local_operator.resume import GOAL_SIDECAR_NAME, read_goal_record

    root = Path(config_dir)
    sessions_dir = root / "sessions"
    if not sessions_dir.is_dir():
        return
    directory = goals_index_dir(root)
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    active_ids: set[str] = set()
    from local_operator.atomic_files import is_link

    try:
        for goal_file in sessions_dir.glob(f"*/{GOAL_SIDECAR_NAME}"):
            session_dir = goal_file.parent
            sid = session_dir.name
            if not _valid_goal_session_id(sid) or is_link(session_dir):
                continue
            record = read_goal_record(session_dir)
            if record and record.get("status") == "active":
                active_ids.add(sid)
                sync_goal_index_entry(root, sid, record)
    except OSError:
        return
    # Reconcile stale markers without racing a concurrent active goal write:
    # re-check authoritative ``goal.json`` before unlinking any marker we did
    # not observe during the glob.
    try:
        with os.scandir(directory) as it:
            existing_names = [entry.name for entry in it]
    except OSError:
        existing_names = []
    for name in existing_names:
        if not name.endswith(".json") or name.startswith("."):
            continue
        sid = name[: -len(".json")]
        if sid in active_ids or not _valid_goal_session_id(sid):
            continue
        current = read_goal_record(sessions_dir / sid)
        if not current or current.get("status") != "active":
            with contextlib.suppress(OSError):
                (directory / name).unlink()
    sentinel = goal_index_sentinel_path(root)
    try:
        fd, tmp = tempfile.mkstemp(dir=directory, prefix=".indexed.", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(b"1\n")
            os.chmod(tmp, 0o600)
            os.replace(tmp, sentinel)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise
    except OSError:
        return


def retry_at(session_dir: Path) -> int | None:
    """Return the earliest recovery time, in epoch milliseconds.

    The sidecar's atomic write timestamps the last transition even if the owner
    exits just after writing it. Legacy waiting records already have this clock.
    """
    from local_operator.resume import (
        GOAL_SIDECAR_NAME,
        ORIGIN_FORK,
        USER_ORIGINS,
        _fork_instant,
        read_goal_record,
        session_origin,
    )
    from local_operator.session.goal_judge import GOAL_REARM_STATES

    try:
        updated = (session_dir / GOAL_SIDECAR_NAME).stat().st_mtime
    except OSError:
        return None
    record = read_goal_record(session_dir)
    if not record or record.get("status") != "active" or record.get("recover") is False:
        return None
    text, token, judge = record.get("goal"), record.get("token"), record.get("judge")
    if not (isinstance(text, str) and text.strip() and isinstance(token, str) and token):
        return None
    if not isinstance(judge, dict) or not isinstance(state := judge.get("state"), str):
        return None
    if judge.get("held") is True:
        # The user stopped this goal. Only the user restarts it.
        return None
    if state not in GOAL_REARM_STATES:
        return None
    origin = session_origin(session_dir)
    if origin and origin not in USER_ORIGINS:
        return None
    if origin == ORIGIN_FORK:
        # A fork may copy the parent's goal without the user opening the fork.
        # Only a subsequent goal transition on that fork can arm recovery.
        forked_at = _fork_instant(session_dir)
        if forked_at is not None and updated <= forked_at:
            return None
        if forked_at is None and record.get("recover") is not True:
            return None
    return int((updated + GOAL_RETRY_S) * 1000)


def legacy_stopped(session_dir: Path) -> bool:
    """Before goal-only holds, a deliberate stop could leave only a run receipt."""
    from local_operator.session.runtime import journal, registry

    marker = registry.read_stop_marker(session_dir)
    if not marker or marker.get("deliberate") is not True:
        return False
    killer = marker.get("killer")
    command = killer.get("command") if isinstance(killer, dict) else None
    if isinstance(command, str) and command in {
        "control.park_session",
        "sessions tool park",
        "sessions tool park (self)",
        "fleet guard park",
    }:
        # Older parks used the deliberate stop ladder, but did not suspend work.
        return False
    stopped_run = marker.get("started_at")
    if isinstance(stopped_run, (int, float)):
        # The live-run receipt survives an unclean exit; a clean exit replaces
        # it with the exit receipt. Neither depends on a still-addressable PID.
        for receipt in (
            journal.read_run_record(session_dir),
            journal.read_exit_record(session_dir),
        ):
            if receipt is not None and receipt.started_at > stopped_run:
                return False
    return True


def permits_wake(directory: Path, due: int) -> bool:
    """Revalidate the selected occurrence against the current durable hold and goal."""
    from local_operator.wakes.store import is_held, read_entry

    entry = read_entry(directory.parent.parent, directory.name) or {}
    return (
        not is_held(entry)
        and retry_at(directory) == due
        and (bool(entry.get("parked_at")) or not legacy_stopped(directory))
    )


def _candidate_row(directory: Path, index: Mapping[str, Any]) -> tuple[str, str, int] | None:
    """Evaluate one session directory against authoritative ``goal.json``."""
    from local_operator.atomic_files import is_link
    from local_operator.resume import read_goal_record
    from local_operator.session.compression import has_transcript
    from local_operator.wakes.store import is_held

    entry = index.get(directory.name) or {}
    if not isinstance(entry, dict) or is_held(entry) or is_link(directory):
        return None
    try:
        if (due := retry_at(directory)) is None or not has_transcript(directory):
            return None
        if not entry.get("parked_at") and legacy_stopped(directory):
            return None
    except OSError:
        return None
    record = read_goal_record(directory) or {}
    cwd = entry.get("cwd") or record.get("cwd")
    return (directory.name, cwd if isinstance(cwd, str) else "", due)


def candidates(config_dir: Path, index: Mapping[str, Any]) -> list[tuple[str, str, int]]:
    """Find persisted goals, including those that never had an armed wake row.

    When ``<config_dir>/wakes/goals/.indexed-v1`` exists, scans ONLY the flat
    derived goal index (O(active goals)) and reads each session's authoritative
    ``sessions/<sid>/goal.json`` without mutating disk. Falls back to
    ``sessions.glob("*/goal.json")`` when ``.indexed-v1`` is absent so
    pre-upgrade stores and hand-written test fixtures continue to work.
    """
    from local_operator.resume import GOAL_SIDECAR_NAME

    root = Path(config_dir)
    sessions_dir = root / "sessions"
    candidate_dirs: list[Path] = []
    use_index = is_goal_index_ready(root)
    if use_index:
        try:
            with os.scandir(goals_index_dir(root)) as it:
                names = sorted(entry.name for entry in it)
        except OSError:
            use_index = False
        else:
            for name in names:
                if not name.endswith(".json") or name.startswith("."):
                    continue
                sid = name[: -len(".json")]
                if not _valid_goal_session_id(sid):
                    continue
                candidate_dirs.append(sessions_dir / sid)

    if not use_index:
        for goal_file in sessions_dir.glob(f"*/{GOAL_SIDECAR_NAME}"):
            candidate_dirs.append(goal_file.parent)

    rows: list[tuple[str, str, int]] = []
    for directory in candidate_dirs:
        row = _candidate_row(directory, index)
        if row is not None:
            rows.append(row)
    return rows
