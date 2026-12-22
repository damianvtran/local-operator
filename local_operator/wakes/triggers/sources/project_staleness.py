"""Project staleness: a tracked project going quiet earns a check-in.

THE RULE, and it is deliberately a MIRROR of the one authority rather than a
second opinion: only LIVE rows (``planning``/``active``/``qa``/``validation``)
can be stale. The configured window runs from ``progress_updated_at`` with
report text, otherwise from ``created_at`` if known. A recent refresh quiets
this trigger without making the report fresh. The store's ``progress_is_stale``
is the authority and re-verifies at consume; this copy exists because the
supervisor must not import the harness, and the copy reads THE SAME threshold
from the published settings snapshot (``projects.stale_after_hours``), so the
two cannot disagree about a number.

WHY THE ROW IS READ AS JSON. The projects store is ``<config>/projects/<id>.json``
files written through ``ProjectRegistry``; a read-only stdlib parse of those
rows is the smallest honest thing the supervisor can do, and any row it cannot
parse is skipped (one bad file costs one candidate; the store's own readers are
the authority for repair).

THE FINGERPRINT is the ``(id, status, int(progress_updated_at))`` shape — the
same first three elements the completion-time check's latch carries (that
latch adds the refresh assertion as a fourth; this stdlib reader keeps the
three a published snapshot can see) — so "what counts as a new stale episode"
cannot mean two different things: a status move or a NEW content line moves
it, and a refresh deliberately does not (a check-in is not an update — the
store's own content clock reads the same way); milestone edits and other
metadata do not.

LIVENESS IS A FLOOR, NOT A VERDICT. The payload annotates each linked session
with the smallest honest signal a stdlib reader can get: ``live``/``wedged``
from the runtime registry when it answers, else ``cold`` (a record-less
session) or ``missing`` (no directory), plus the newest mtime among the
session's transcript and spool. "Stalled" is deliberately NOT computed here —
the decision to resume belongs to the consuming engine, which has probes this
source does not.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from local_operator.wakes import triggers as _triggers
from local_operator.wakes.triggers import TriggerContext, TriggerInstance

logger = logging.getLogger(__name__)

#: The registry name; stable, because records and log lines carry it.
NAME = "project_staleness"

#: The source's own kill switch, beside the rule it gates. The settings
#: anti-drift test pins the registry row's default to this constant.
DEFAULT_ENABLED = True

ENABLED_KEY = "wakes.triggers.project_staleness.enabled"

#: The seconds window when the snapshot is absent, mirroring
#: ``projects.PROJECT_PROGRESS_STALE_S`` (4 h). The supervisor cannot import
#: ``local_operator.projects`` (harness weight), so the value is restated
#: here and pinned to that constant by the source's unit tests.
_DEFAULT_STALE_S = 14400.0

#: The settings key the window is read from — the SAME key every rendered
#: reader resolves through ``projects.stale_after_s``.
STALE_AFTER_HOURS_KEY = "projects.stale_after_hours"

#: Statuses that can read stale: the store's ``PROJECT_LIVE_STATUSES``. The
#: copy is deliberate (see the module docstring) and pinned by tests.
_LIVE_STATUSES = frozenset({"planning", "active", "qa", "validation"})

#: Bounds mirroring the store's read path: one PAGE of rows ranked by recency
#: (``projects._MAX_ROWS`` — the mirror is pinned by this source's tests, since
#: the supervisor cannot import the store), and a cap on the annotated session
#: list per row. A pass must stay bounded: a store with thousands of rows is a
#: runaway writer, not a workload.
_MAX_ROWS = 2000
_MAX_SESSIONS = 64

#: The two per-session files whose newest mtime is the activity floor.
_INBOX_NAME = "inbox.jsonl"


class ProjectStalenessSource:
    """The v1 source: one module, no state of its own."""

    name = NAME

    def enabled(self, values: Mapping[str, Any]) -> bool:
        return _triggers._strict_bool(values.get(ENABLED_KEY), DEFAULT_ENABLED)

    def evaluate(self, ctx: TriggerContext) -> Sequence[TriggerInstance]:
        """Evaluate every readable project row; return the stale subset."""
        root = Path(ctx.config_dir)
        stale_s = stale_after_s(ctx.values)
        now_s = ctx.now_ms / 1000.0
        rows = _read_rows(root)
        if not rows:
            return []
        stale = [row for row in rows if _is_stale(row, now_s=now_s, stale_s=stale_s)]
        if not stale:
            return []
        # ONE runtime scan for the whole pass, and only once something is
        # actually stale: the scan reaps dead records (a write), so a pass with
        # nothing to report must stay a pure read.
        states = _runtime_states(root)
        return [_instance(root, row, now_s=now_s, states=states) for row in stale]


SOURCE = ProjectStalenessSource()


def stale_after_s(values: Mapping[str, Any]) -> float:
    """The configured staleness window in seconds, or the default.

    Reads ``projects.stale_after_hours`` from the published snapshot. The
    registry enforces 1–168 on writes; a value that is not a positive integer
    anyway (a hand-edited snapshot) falls back to the default rather than
    inventing an extreme window.
    """
    raw = values.get(STALE_AFTER_HOURS_KEY)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return _DEFAULT_STALE_S
    hours = float(raw)
    if hours <= 0:
        return _DEFAULT_STALE_S
    return hours * 3600.0


def _read_rows(root: Path) -> list[dict[str, Any]]:
    """The store's rows, MOST RECENTLY WRITTEN FIRST, bounded to one page.

    Recency, not filename — the store's own rule, mirrored here because the two
    readers must agree about which rows are worth reading. Filename order is
    unrelated to activity, and a cut taken in it froze an arbitrary tail out
    forever (the store's ordinal-502 incident).

    What falls off this page is decided by WRITE recency, not by liveness: a
    row that is quiet — dormant, or live but not reported recently — can be
    among the oldest and drop off. The bound is therefore "the M most recently
    WRITTEN rows are evaluated", and the warning below states the exact counts
    rather than leaving the reader to guess; a write promotes a row back onto
    the page (m3).
    """
    out: list[dict[str, Any]] = []
    try:
        children = list((root / "projects").iterdir())
    except OSError:
        # Absent store (never written) and unreadable store are both "no
        # candidates": harness-only installs pay one stat.
        return out
    from local_operator.atomic_files import is_link

    ranked: list[tuple[int, str, Path]] = []
    for child in children:
        # The same neighbourhood rules ProjectRegistry._load applies: dot
        # entries are lock/temp files, symlinks are refused, and only .json
        # files are rows.
        if child.name.startswith(".") or is_link(child) or not child.is_file():
            continue
        if not child.name.endswith(".json"):
            continue
        try:
            mtime_ns = child.stat().st_mtime_ns
        except OSError:
            continue
        # Descending mtime, filename as the deterministic tiebreak — the
        # store's ranking, exactly.
        ranked.append((-mtime_ns, child.name, child))
    ranked.sort()
    page = ranked[:_MAX_ROWS]
    for _rank, _name, child in page:
        try:
            data = json.loads(child.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            out.append(data)
    hidden = len(ranked) - len(page)
    if hidden:
        logger.warning(
            "project store at %s holds %d rows; evaluating the %d most recently "
            "written and leaving %d quiet row%s unevaluated (a write promotes a "
            "row back onto the page)",
            root / "projects",
            len(ranked),
            len(page),
            hidden,
            "" if hidden == 1 else "s",
        )
    return out


def _is_stale(row: Mapping[str, Any], *, now_s: float, stale_s: float) -> bool:
    """The trigger staleness rule, aligned with the store and consume check.

    Honors ``progress_refreshed_at`` within the staleness window so an honest
    ``op='refresh'`` quiets the trigger for one window, and applies a
    ``created_at`` grace period for brand-new empty-progress rows when
    ``created_at > 0`` (legacy/hand-crafted rows without ``created_at`` remain
    stale by construction).
    """
    status = row.get("status")
    status = status if isinstance(status, str) else "active"
    if status not in _LIVE_STATUSES:
        return False
    refreshed = _number(row.get("progress_refreshed_at"))
    if refreshed is not None and (now_s - refreshed) <= stale_s:
        return False
    progress = row.get("progress")
    stamp = _number(row.get("progress_updated_at"))
    # Empty progress or missing progress stamp: wait out ``stale_s`` from
    # ``created_at`` when present so a freshly-created project does not fire at
    # 0 s old. Missing/zero ``created_at`` keeps the legacy stale-by-construction
    # rule.
    if not isinstance(progress, str) or not progress or stamp is None:
        created = _number(row.get("created_at"))
        if created is not None and created > 0:
            return (now_s - created) > stale_s
        return True
    return (now_s - stamp) > stale_s


def _milestone_tally(row: Mapping[str, Any]) -> tuple[int, int]:
    """Return ``(done, total)`` milestone counts from a raw JSON project row."""
    raw = row.get("milestones")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return 0, 0
    done = 0
    total = 0
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        total += 1
        completed = item.get("completed_at")
        if isinstance(completed, str) and completed.strip():
            done += 1
    return done, total


def _progress_snippet(row: Mapping[str, Any], *, limit: int = 100) -> str:
    """Single-line clipped progress summary for compact triage payloads."""
    raw = row.get("progress")
    if not isinstance(raw, str) or not raw.strip():
        return ""
    collapsed = " ".join(raw.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 1].rstrip() + "…"


def _instance(
    root: Path,
    row: Mapping[str, Any],
    *,
    now_s: float,
    states: Mapping[str, tuple[str, bool]],
) -> TriggerInstance:
    """One stale row → one instance (the payload the message renders from)."""
    project_id = str(row.get("id") or "")
    status = row.get("status")
    status = status if isinstance(status, str) else "active"
    stamp = _number(row.get("progress_updated_at"))
    progress_age_s = int(max(0.0, now_s - stamp)) if stamp is not None else None
    refreshed = _number(row.get("progress_refreshed_at"))
    refreshed_age_s = (
        int(max(0.0, now_s - refreshed))
        if refreshed is not None and refreshed > float(stamp or 0.0)
        else None
    )
    anchor = stamp if stamp is not None else _number(row.get("created_at"))
    age_s = max(0.0, now_s - anchor) if anchor is not None else 0.0
    milestones_done, milestones_total = _milestone_tally(row)
    return TriggerInstance(
        source=NAME,
        key=project_id,
        fingerprint=(project_id, status, int(stamp or 0)),
        payload={
            "name": str(row.get("name") or ""),
            "display_name": _display_name(row),
            "status": status,
            "progress_age_s": progress_age_s,
            "milestones_done": milestones_done,
            "milestones_total": milestones_total,
            "progress_snippet": _progress_snippet(row),
            "refreshed_at_s": refreshed,
            "refreshed_age_s": refreshed_age_s,
            "sessions": _sessions(root, row, states=states),
        },
        age_s=age_s,
    )


def _display_name(row: Mapping[str, Any]) -> str:
    """``title`` when set, else ``name`` — the store's own precedence."""
    title = row.get("title")
    name = row.get("name")
    return str(title or name or "")


def _number(raw: Any) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    return float(raw)


def _sessions(
    root: Path, row: Mapping[str, Any], *, states: Mapping[str, tuple[str, bool]]
) -> list[dict[str, Any]]:
    """The linked sessions, each annotated with the floor liveness signal."""
    raw = row.get("sessions")
    out: list[dict[str, Any]] = []
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return out
    for session_id in list(raw)[:_MAX_SESSIONS]:
        if not isinstance(session_id, str) or not session_id:
            continue
        directory = root / "sessions" / session_id
        if not directory.is_dir():
            out.append({"id": session_id, "last_activity_age_s": None, "live": "missing"})
            continue
        live, busy = states.get(session_id, ("cold", False))
        entry: dict[str, Any] = {
            "id": session_id,
            "last_activity_age_s": _last_activity_age_s(directory),
            "live": live,
        }
        if live == "live":
            entry["busy"] = busy
        out.append(entry)
    return out


def _last_activity_age_s(directory: Path) -> int | None:
    """The newest mtime among the session's transcript and spool, or ``None``.

    A FLOOR on idleness, not a verdict: files can be touched by non-turn
    traffic, and a session with neither file reads ``None`` (unknown) rather
    than a fabricated age.

    The transcript is stat-ed at its PHYSICAL path (``transcript_source``), so a
    compressed session keeps the exact age it had before the pass: compression
    stamps the archive with the source's mtime precisely so this clock does not
    move. Statting the plain name here would turn a compressed session into
    "unknown idleness", which the engine reads as "ask again", forever.
    """
    from local_operator.session import compression

    transcript, _codec = compression.transcript_source(directory)
    newest: float | None = None
    for path in (transcript, directory / _INBOX_NAME):
        try:
            stamp = path.stat().st_mtime
        except OSError:
            continue
        newest = stamp if newest is None else max(newest, stamp)
    if newest is None:
        return None
    return int(max(0.0, time.time() - newest))


def _runtime_states(root: Path) -> dict[str, tuple[str, bool]]:
    """``session id → (live|wedged|cold, busy)`` for every runtime whose record answers.

    Best-effort and function-local: the registry is harness-adjacent, so the
    sweep pays for it only when something is stale, and any failure leaves
    every session reading ``cold`` — the direction that asks the engine to
    look, never the one that claims a dead session is alive.
    """
    states: dict[str, tuple[str, bool]] = {}
    try:
        from local_operator.session.runtime.registry import scan

        for record, state in scan(root):
            session_id = getattr(record, "session_id", "")
            if not isinstance(session_id, str) or not session_id:
                continue
            # PRIORITY live > wedged > cold: two records for one session are a
            # transient, and the reading that must win is the strongest answer
            # the registry gave (a session with one answering runtime is
            # served, never "wedged" because a dead sibling was seen first).
            mapped = state if state in ("live", "wedged") else "cold"
            busy = bool(getattr(record, "busy", False)) if mapped == "live" else False
            current = states.get(session_id)
            if mapped == "live":
                prev_busy = current[1] if (current is not None and current[0] == "live") else False
                states[session_id] = ("live", prev_busy or busy)
            elif mapped == "wedged" and (current is None or current[0] != "live"):
                states[session_id] = ("wedged", False)
            elif current is None:
                states[session_id] = (mapped, False)
    except Exception:  # noqa: BLE001 — liveness is an annotation, never the pass
        logger.debug("could not scan the runtime registry", exc_info=True)
    return states
