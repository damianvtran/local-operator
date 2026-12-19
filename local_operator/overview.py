"""Read-only, single-pass cross-session status aggregator for the ``overview`` tool.

WHY THIS MODULE EXISTS. Getting a faithful "lay of the land" across asks, live
projects, running/stalled/wake-armed sessions, todos, monitors and cached PRs
previously required 6-10 tool calls or shell scripts, and ad-hoc summaries kept
tripping on three recurring failure modes:

1. Calling a wake-armed project "stale" when its owning session is intentionally
   parked between scheduled ticks.
2. Reading only ``project(op='list')`` and missing unlinked live sessions, open
   asks, errored-stalled sessions or failing monitors.
3. Reporting cached PR/MR states or handoffs as shipped without stating cache
   freshness and scope boundaries.

HARD INVARIANTS
===============

- **Strictly read-only, zero writes, zero network, zero subprocesses.**
  * Runtimes are scanned with ``reap=False`` and no resource-usage subprocesses.
  * Absent directories and SQLite files (``notifications.db``, ``attention.db``)
    are checked with ``.is_file()`` / ``.is_dir()`` before any store opens so
    an empty or partial config root is NEVER mutated.
  * Transcript reads use ``checkpoint_manifest(..., prefix_ok=True)`` first and
    strictly read-only bounded fallbacks (``read_latest_custom(..., read_only=True)``,
    stat-cached previews) — never ``transcript_index.read_index`` cold and never
    in-place decompression of compressed archives.
  * Code-request rows come exclusively from ``ledger.read_index`` +
    ``service.view_rows`` (cache-only, zero network).
- **Per-source graceful degradation.** Every data source runs inside
  :func:`_safe` so one unreadable or corrupt store records ``errors[name]``
  without failing the rest of the overview.
- **Function-local heavy imports.** Keeps startup/import-graph cost at zero
  when ``local_operator.tools.registry`` registers the deferred ``overview``
  tool.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

#: Bounded tail window (bytes) for the read-only plain-transcript fallback when
#: a session has no ready checkpoint manifest yet (e.g. a brand-new session or
#: isolated test fixture without the background SQLite indexer).
_FALLBACK_USER_TAIL_BYTES = 64 * 1024

#: Maximum open/blocked todo items retained per session for drill-down and
#: blocked-reason reporting.
_MAX_OPEN_TODO_ITEMS = 15

#: Code-request relations representing work a session actually owns or touched
#: (excluding bare URL mentions and fork inheritance noise).
_OWNED_CR_RELATIONS = frozenset({"opened", "acted", "unknown"})

#: Deterministic priority order for sorting projects that need attention.
_PROJECT_FLAG_SEVERITY: tuple[str, ...] = (
    "errored_session",
    "unattended_stale",
    "close_candidate",
    "no_sessions",
    "no_live_session",
    "stale_while_running",
)

#: All canonical project statuses in display order.
PROJECT_STATUS_ORDER: tuple[str, ...] = (
    "planning",
    "active",
    "qa",
    "validation",
    "paused",
    "done",
    "archived",
)


def _safe(name: str, fn: Callable[[], _T], default: _T, errors: dict[str, str]) -> _T:
    """Run one read probe; capture failure under ``errors[name]`` and return ``default``."""
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 — one broken store must not blank the overview
        logger.debug("overview: %s probe failed", name, exc_info=True)
        errors[name] = f"{type(exc).__name__}: {exc}"[:120]
        return default


def _pos_int(value: Any) -> int:
    """Positive int, excluding ``bool`` (which is an ``int`` subclass in Python)."""
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return value if value > 0 else 0


def _opt_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _epoch_s(value: Any) -> float | None:
    """Normalise an epoch timestamp in seconds or milliseconds to epoch seconds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    stamp = float(value)
    if stamp <= 0:
        return None
    # Epoch ms stamps sit above 1e12 (~year 2001 in ms); seconds sit around 1.7e9.
    return stamp / 1000.0 if stamp > 1e12 else stamp


def _collapse(text: Any, limit: int = 160) -> str:
    """Collapse whitespace to one line and ellipsize cleanly at ``limit`` chars."""
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    if limit <= 1:
        return cleaned[:limit]
    return cleaned[: limit - 1].rstrip() + "…"


def _format_ref(row: Mapping[str, Any]) -> str:
    """Human-scannable PR/MR ref (``owner/repo#12`` / ``group/proj!34``), else ``key``."""
    project = str(row.get("project") or "").strip()
    number = row.get("number")
    forge = str(row.get("forge") or "").strip().lower()
    if project and isinstance(number, int) and not isinstance(number, bool):
        sep = "!" if "gitlab" in forge else "#"
        return f"{project}{sep}{number}"
    return str(row.get("key") or row.get("url") or "").strip()


def _pick_runtime(lines: Sequence[Any]) -> Any | None:
    """Prefer ``live`` over ``wedged``; break ties by freshest heartbeat then newest start."""
    rank = {"live": 0, "wedged": 1}
    active = [line for line in lines if getattr(line, "state", "") in rank]
    if not active:
        return None
    active.sort(
        key=lambda line: (
            rank[line.state],
            float(getattr(line, "heartbeat_age_s", 0.0) or 0.0),
            -float(getattr(line, "started_at", 0.0) or 0.0),
        )
    )
    return active[0]


def _scan_runtimes(root: Path, stamp: float, errors: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Read-only runtime scan (``reap=False``, zero subprocesses)."""
    from local_operator.session.runtime.types import RUN_DIRNAME

    if not (root / RUN_DIRNAME).is_dir():
        return {}

    def _probe() -> dict[str, dict[str, Any]]:
        from local_operator.info.collect import collect_sessions
        from local_operator.network.types import row_needs_claim
        from local_operator.session.runtime import registry as runtime_registry

        info = collect_sessions(
            root,
            scan=lambda r: runtime_registry.scan(r, reap=False),
            usage=lambda _pids: {},
            now=stamp,
        )
        grouped: dict[str, list[Any]] = {}
        for line in info.lines:
            sid = str(getattr(line, "session_id", "") or "")
            if sid:
                grouped.setdefault(sid, []).append(line)

        out: dict[str, dict[str, Any]] = {}
        for sid, group in grouped.items():
            picked = _pick_runtime(group)
            if picked is None:
                continue
            claim = row_needs_claim(state=picked.state, pending=picked.pending)
            waiting_on = _pos_int(getattr(picked, "waiting_on", 0))
            subagents_running = _opt_int(getattr(picked, "subagents_running", None))
            jobs_running = _opt_int(getattr(picked, "jobs_running", None))
            out[sid] = {
                "session_id": sid,
                "state": picked.state,
                "pid": picked.pid,
                "busy": bool(picked.busy),
                "pending_claim": claim,
                "waiting_on": waiting_on,
                "subagents_running": subagents_running,
                "jobs_running": jobs_running,
                "heartbeat_age_s": float(picked.heartbeat_age_s),
                "uptime_s": float(picked.uptime_s),
                "started_at": float(picked.started_at),
                "model_label": str(picked.model_label or ""),
                "cwd": str(picked.cwd or ""),
                "conversation_name": str(picked.conversation_name or ""),
                "stall_held": bool(getattr(picked, "stall_held", False)),
            }
        return out

    return _safe("runtimes", _probe, {}, errors)


def _load_projects(
    root: Path, project_registry: Any | None, errors: dict[str, str]
) -> tuple[list[Any], dict[str, Any] | None, float]:
    """Read projects without creating absent directories."""
    from local_operator.projects import PROJECT_PROGRESS_STALE_S, stale_after_s

    window_s = _safe(
        "projects.window", lambda: stale_after_s(root), PROJECT_PROGRESS_STALE_S, errors
    )
    if project_registry is None and not (root / "projects").is_dir():
        return [], None, window_s

    def _probe() -> tuple[list[Any], dict[str, Any] | None]:
        reg = project_registry
        if reg is None:
            from local_operator.notifications.items import shared_project_registry

            reg = shared_project_registry(root).registry_for_read()
        rows = list(reg.list_projects())
        load_err = getattr(reg, "_load_error", None)
        if load_err:
            errors["projects"] = str(load_err)[:120]
        pc = getattr(reg, "page_counts", None)
        page_info = (
            {
                "loaded": int(pc.loaded),
                "total_rows": int(pc.total_rows),
                "beyond_page": int(pc.beyond_page),
                "unreadable": int(getattr(pc, "unreadable", 0)),
            }
            if pc is not None
            else None
        )
        return rows, page_info

    rows, page_info = _safe("projects", _probe, ([], None), errors)
    return rows, page_info, window_s


def _load_open_asks(root: Path, stamp: float, errors: dict[str, str]) -> list[dict[str, Any]]:
    """Every open ask across sessions, newest first."""
    if not (root / "asks").is_dir():
        return []

    def _probe() -> list[dict[str, Any]]:
        from local_operator.notifications.items import first_question, open_asks

        raw_rows = open_asks(root)
        out: list[dict[str, Any]] = []
        for row in raw_rows:
            if not isinstance(row, Mapping):
                continue
            ask_id = str(row.get("ask_id") or "")
            sid = str(row.get("session_id") or "")
            created_ms = _pos_int(row.get("created_at"))
            expires_ms = _pos_int(row.get("expires_at"))
            created_s = created_ms / 1000.0 if created_ms else None
            expires_s = expires_ms / 1000.0 if expires_ms else None
            questions = [q for q in (row.get("questions") or ()) if isinstance(q, Mapping)]
            remaining_s = (expires_s - stamp) if expires_s is not None else None
            out.append(
                {
                    "ask_id": ask_id,
                    "session_id": sid,
                    "question": first_question(row),
                    "question_count": len(questions) or (1 if first_question(row) else 0),
                    "urgent": bool(row.get("urgent")),
                    "created_at_s": created_s,
                    "expires_at_s": expires_s,
                    "age_s": max(0.0, stamp - created_s) if created_s is not None else None,
                    "remaining_s": remaining_s,
                    "overdue": bool(remaining_s is not None and remaining_s <= 0),
                }
            )
        return out

    return _safe("asks", _probe, [], errors)


def _cr_sort_key(cr: Mapping[str, Any]) -> tuple[int, float, str]:
    """Order PR/MR rows: open/draft first, then uncached, then settled; newest first."""
    st = str(cr.get("state") or "").lower()
    open_rank = 0 if st in {"open", "draft"} else (1 if st == "uncached" else 2)
    freshness = max(float(cr.get("last_at_s") or 0.0), float(cr.get("fetched_at_s") or 0.0))
    return (open_rank, -freshness, str(cr.get("ref") or ""))


def _load_notifications(
    root: Path,
    stamp: float,
    limit: int,
    errors: dict[str, str],
    *,
    focus: str = "all",
    target_sid: str | None = None,
) -> dict[str, Any]:
    """Read unread actionable & low notification counts without creating ``notifications.db``."""
    empty: dict[str, Any] = {
        "actionable_unread": 0,
        "low_unread": 0,
        "items": [],
        "session_items": [],
    }
    if not (root / "notifications.db").is_file():
        return empty

    def _probe() -> dict[str, Any]:
        from local_operator.notifications.store import (
            NotificationStore,
            excerpt,
            priority_rank,
        )

        store = NotificationStore(root)
        actionable_unread, low_unread, _high_water = store.counts_with_low()
        fetch_cap = max(10, min(limit, 100)) if focus == "needs" else max(10, min(limit, 25))

        def _sort_key(item: Mapping[str, Any]) -> tuple[int, int, str]:
            # Negate priority_rank so high (2) sorts ahead of normal (1) ahead of low (0).
            return (
                -priority_rank(str(item.get("priority") or "normal")),
                -_pos_int(item.get("updated_at")),
                str(item.get("id") or ""),
            )

        def _format_row(row: Mapping[str, Any]) -> dict[str, Any]:
            updated_s = _epoch_s(row.get("updated_at"))
            return {
                "id": str(row.get("id") or ""),
                "session_id": str(row.get("session_id") or ""),
                "priority": str(row.get("priority") or "normal"),
                "title": str(row.get("title") or ""),
                "excerpt": excerpt(str(row.get("body_md") or ""), 140),
                "key": str(row.get("key") or ""),
                "updated_at_s": updated_s,
                "age_s": max(0.0, stamp - updated_s) if updated_s is not None else None,
            }

        high_rows, _ = store.list_items(state="unread", priority="high", limit=fetch_cap)
        normal_rows, _ = store.list_items(state="unread", priority="normal", limit=fetch_cap)
        combined = list(high_rows) + list(normal_rows)
        combined.sort(key=_sort_key)
        items = [_format_row(row) for row in combined[:fetch_cap]]

        session_items: list[dict[str, Any]] = []
        if target_sid:
            sid_cap = max(1, min(limit, 100))
            sid_high, _ = store.list_items(
                state="unread", priority="high", session_id=target_sid, limit=sid_cap
            )
            sid_normal, _ = store.list_items(
                state="unread", priority="normal", session_id=target_sid, limit=sid_cap
            )
            sid_low, _ = store.list_items(
                state="unread", priority="low", session_id=target_sid, limit=sid_cap
            )
            sid_combined = list(sid_high) + list(sid_normal) + list(sid_low)
            sid_combined.sort(key=_sort_key)
            session_items = [_format_row(row) for row in sid_combined[:sid_cap]]

        return {
            "actionable_unread": int(actionable_unread),
            "low_unread": int(low_unread),
            "items": items,
            "session_items": session_items,
        }

    return _safe("notifications", _probe, empty, errors)


def _load_wakes(root: Path, now_ms: int, errors: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Visible wake schedules per session (excluding hidden internal timers)."""
    from local_operator.wakes import store as wake_store

    if not wake_store.wakes_dir(root).is_dir():
        return {}

    def _probe() -> dict[str, dict[str, Any]]:
        entries, read_error = wake_store.read_index_report(root)
        if read_error:
            errors["wakes"] = "wake index directory could not be listed"
        out: dict[str, dict[str, Any]] = {}
        for sid, entry in entries.items():
            visible = wake_store.scheduled_rows(entry.get("schedules") or ())
            if not visible:
                continue
            held = wake_store.is_held(entry)
            armed_count = 0
            dormant_count = 0
            next_due_ms: int | None = None
            rows: list[dict[str, Any]] = []
            for raw in visible:
                if not isinstance(raw, Mapping):
                    continue
                due = _opt_int(raw.get("next_due_at"))
                until = _opt_int(raw.get("until_at"))
                expired = until is not None and until <= now_ms
                is_armed = (not held) and (not expired)
                if is_armed:
                    armed_count += 1
                    if due is not None and (next_due_ms is None or due < next_due_ms):
                        next_due_ms = due
                else:
                    dormant_count += 1
                rows.append(
                    {
                        "id": str(raw.get("id") or ""),
                        "message": _collapse(raw.get("message") or "", 120),
                        "next_due_at_ms": due,
                        "every_ms": _opt_int(raw.get("every_ms")),
                        "armed": is_armed,
                    }
                )
            if rows:
                out[sid] = {
                    "session_id": sid,
                    "armed_count": armed_count,
                    "dormant_count": dormant_count,
                    "held": held,
                    "next_due_at_ms": next_due_ms,
                    "rows": rows,
                }
        return out

    return _safe("wakes", _probe, {}, errors)


def _load_monitors(root: Path, now_ms: int, errors: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Effective monitor rows & health counts per session."""
    from local_operator.monitors import store as monitor_store

    if not monitor_store.monitors_dir(root).is_dir():
        return {}

    def _probe() -> dict[str, dict[str, Any]]:
        entries, read_error = monitor_store.read_index_report(root)
        if read_error:
            errors["monitors"] = "monitor index directory could not be listed"
        out: dict[str, dict[str, Any]] = {}
        for sid, entry in entries.items():
            held = monitor_store.is_held(entry)
            eff_rows = list(monitor_store.effective_rows(root, sid, entry, include_health=True))
            if not eff_rows:
                continue
            armed_count = 0
            dormant_count = 0
            failing_count = 0
            blind_count = 0
            deferred_count = 0
            next_due_ms: int | None = None
            first_failure = ""
            rows: list[dict[str, Any]] = []

            for row in eff_rows:
                disabled = bool(row.get("disabled"))
                until = _opt_int(row.get("until_at"))
                expired = until is not None and until <= now_ms
                is_armed = (not held) and (not disabled) and (not expired)
                due = _opt_int(row.get("next_due_at"))
                hint = monitor_store.health_hint(row, now_ms)
                strikes = _pos_int(row.get("consecutive_failures"))
                is_blind = is_armed and bool(row.get("blind"))
                is_failing = (
                    (not held)
                    and (not expired)
                    and (bool(row.get("failing")) or strikes > 0 or disabled)
                )
                is_deferred = is_armed and (
                    monitor_store.unavailable_since_of(row) > 0
                    or monitor_store.is_idle(row, now_ms)
                )

                if is_armed:
                    armed_count += 1
                    if due is not None and (next_due_ms is None or due < next_due_ms):
                        next_due_ms = due
                else:
                    dormant_count += 1
                if is_blind:
                    blind_count += 1
                if is_failing:
                    failing_count += 1
                    if not first_failure:
                        if disabled:
                            first_failure = monitor_store.disabled_clause(row)
                        elif hint:
                            first_failure = hint
                        else:
                            first_failure = _collapse(row.get("last_error") or "check failed", 120)
                elif is_blind and not first_failure and hint:
                    first_failure = hint
                if is_deferred:
                    deferred_count += 1

                if held:
                    state = "dormant"
                elif disabled:
                    state = "disabled"
                elif expired:
                    state = "expired"
                elif is_blind:
                    state = "blind"
                elif is_failing:
                    state = "failing"
                elif is_deferred:
                    state = "deferred"
                else:
                    state = "armed"

                rows.append(
                    {
                        "id": str(row.get("id") or ""),
                        "name": str(row.get("name") or row.get("id") or ""),
                        "tool": str(row.get("tool") or ""),
                        "state": state,
                        "next_due_at_ms": due,
                        "health": _collapse(
                            (
                                monitor_store.disabled_clause(row)
                                if disabled
                                else (
                                    hint or (str(row.get("last_error") or "") if is_failing else "")
                                )
                            ),
                            140,
                        ),
                    }
                )

            # Reconcile against monitor_store.has_armed when not held (counter-file
            # disables in effective_rows may refine it downward, never upward).
            if not held and armed_count > 0 and not monitor_store.has_armed(entry, now_ms):
                armed_count = 0
                next_due_ms = None
            out[sid] = {
                "session_id": sid,
                "armed_count": armed_count,
                "dormant_count": dormant_count,
                "failing_count": failing_count,
                "blind_count": blind_count,
                "deferred_count": deferred_count,
                "held": held,
                "next_due_at_ms": next_due_ms,
                "first_failure": _collapse(first_failure, 140),
                "rows": rows,
            }
        return out

    return _safe("monitors", _probe, {}, errors)


def _load_attention_states(
    root: Path, session_ids: Sequence[str], errors: dict[str, str]
) -> dict[str, dict[str, Any]]:
    """Batch-read latest attention state per session id without creating ``attention.db``."""
    ids = [sid for sid in dict.fromkeys(session_ids) if sid]
    if not ids or not (root / "attention.db").is_file():
        return {}

    def _probe() -> dict[str, dict[str, Any]]:
        from local_operator.session.attention import AttentionStore

        store = AttentionStore(root / "attention.db")
        raw = store.state_many([f"{ns}/{sid}" for sid in ids for ns in ("session", "agent")])
        out: dict[str, dict[str, Any]] = {}
        for sid in ids:
            chosen = raw.get(f"session/{sid}") or raw.get(f"agent/{sid}")
            if isinstance(chosen, Mapping) and (
                chosen.get("kind") or chosen.get("cause") or chosen.get("reason")
            ):
                out[sid] = {
                    "kind": str(chosen.get("kind") or ""),
                    "reason": str(chosen.get("reason") or ""),
                    "cause": str(chosen.get("cause") or ""),
                    "needs_user": bool(chosen.get("needs_user")),
                    "unseen": bool(chosen.get("unseen")),
                }
        return out

    return _safe("attention", _probe, {}, errors)


def _load_outcome_lists(
    root: Path,
    live_ids: set[str],
    limit: int,
    errors: dict[str, str],
    *,
    include_paused_scan: bool = True,
) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """Read stored failed & paused session lists when ``attention.db`` exists."""
    if not (root / "attention.db").is_file() or not (root / "sessions").is_dir():
        return [], []

    def _probe() -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
        from local_operator.info.collect import (
            FAILED_OUTCOME_KINDS,
            PAUSED_OUTCOME_KINDS,
            stored_sessions_by_outcome,
        )

        cap = max(limit, 30)
        failed = stored_sessions_by_outcome(
            root, FAILED_OUTCOME_KINDS, exclude_ids=live_ids, limit=cap
        )
        paused = (
            stored_sessions_by_outcome(root, PAUSED_OUTCOME_KINDS, exclude_ids=live_ids, limit=cap)
            if include_paused_scan
            else []
        )
        return failed, paused

    return _safe("outcomes", _probe, ([], []), errors)


def _load_recent_rows(root: Path, limit: int, errors: dict[str, str]) -> dict[str, Any]:
    """Read recent session rows (title + mtime) without mutating absent dirs."""
    if not (root / "sessions").is_dir():
        return {}

    def _probe() -> dict[str, Any]:
        from local_operator.resume import recent_session_rows

        rows = recent_session_rows(root, limit=max(limit * 2, 40))
        return {row.id: row for row in rows}

    return _safe("recent_sessions", _probe, {}, errors)


def _extract_user_text_from_payload(payload: Mapping[str, Any]) -> str:
    content = payload.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, Mapping) and block.get("type") == "text":
                text = str(block.get("text") or "").strip()
                if text:
                    parts.append(text)
        return " ".join(parts).strip()
    return ""


def _fallback_last_user_text_and_ts(session_dir: Path) -> tuple[str, float | None]:
    """Bounded read-only tail scan for a plain transcript without an index.

    Compressed archives are skipped without decompression or disk writes.
    """
    from local_operator.session import compression

    src_path, codec = compression.transcript_source(session_dir)
    if codec is not None:
        return "", None
    try:
        size = src_path.stat().st_size
        start = max(0, size - _FALLBACK_USER_TAIL_BYTES)
        with src_path.open("rb") as handle:
            if start > 0:
                handle.seek(start)
            raw = handle.read()
    except OSError:
        return "", None

    lines = raw.splitlines()
    if start > 0 and lines:
        # Seek into the middle of a file lands mid-line; drop the partial head.
        lines = lines[1:]

    for raw_line in reversed(lines):
        if b'"role":"user"' not in raw_line and b'"role": "user"' not in raw_line:
            continue
        try:
            row = json.loads(raw_line.decode("utf-8", errors="replace"))
        except ValueError:
            continue
        if not isinstance(row, dict) or row.get("type") != "message":
            continue
        payload = row.get("payload")
        if not isinstance(payload, dict):
            continue
        if payload.get("role") != "user" or payload.get("kind") == "custom":
            continue
        text = _extract_user_text_from_payload(payload)
        if not text:
            continue
        ts = _epoch_s(row.get("ts") or row.get("timestamp") or payload.get("timestamp"))
        return _collapse(text, 180), ts
    return "", None


def _load_checkpoints(
    root: Path,
    sid: str,
    session_dir: Path,
    *,
    need_failure: bool,
) -> dict[str, Any]:
    """Fast checkpoint lookup: index manifest first, bounded read-only fallbacks second."""
    from local_operator import resume
    from local_operator.session import compression, index_read_model, last_user

    last_user_text = ""
    last_user_ts: float | None = None
    last_comp_text = ""
    last_comp_ts: float | None = None
    last_comp_outcome = ""
    failure_summary = ""
    manifest_ready = False

    if session_dir.is_dir():
        try:
            res = index_read_model.checkpoint_manifest(root, sid, prefix_ok=True)
        except Exception:  # noqa: BLE001 — degrade cleanly to bounded readers
            res = None
        if (
            res is not None
            and res.state in {"ready", "building"}
            and isinstance(res.value, Mapping)
        ):
            manifest_ready = res.state == "ready"
            checkpoints = res.value.get("checkpoints")
            if isinstance(checkpoints, list):
                for cp in checkpoints:
                    if not isinstance(cp, Mapping):
                        continue
                    kind = str(cp.get("kind") or "")
                    if kind == "user":
                        last_user_text = _collapse(cp.get("text") or "", 180)
                        last_user_ts = _epoch_s(cp.get("ts"))
                    elif kind == "completion":
                        last_comp_text = _collapse(cp.get("text") or "", 200)
                        last_comp_ts = _epoch_s(cp.get("ts"))
                        last_comp_outcome = str(cp.get("outcome") or "")

        src_path, codec = compression.transcript_source(session_dir)
        is_archive = codec is not None
        is_plain = (not is_archive) and src_path.is_file()

        if is_archive:
            # Strictly read-only, zero-decompression archive path: read the listing
            # sidecar directly and never fall through to resume._tail_entries (which
            # decompresses the archive and calls write_listing_preview on sidecar miss).
            if (not manifest_ready and not last_comp_text) or need_failure:
                try:
                    sidecar = compression.read_listing_preview(session_dir)
                except Exception:  # noqa: BLE001
                    sidecar = None
                if isinstance(sidecar, Mapping):
                    if not last_comp_text:
                        preview = str(sidecar.get("preview") or "")
                        if preview:
                            last_comp_text = _collapse(preview, 200)
                    if need_failure:
                        failure = str(sidecar.get("failure") or "")
                        if failure:
                            failure_summary = _collapse(failure, 200)
        elif is_plain:
            if not manifest_ready:
                try:
                    lu_ts = last_user.last_user_at(session_dir)
                except Exception:  # noqa: BLE001
                    lu_ts = None
                if lu_ts is not None and (last_user_ts is None or lu_ts > last_user_ts):
                    last_user_ts = lu_ts
                fb_text, fb_ts = _fallback_last_user_text_and_ts(session_dir)
                if fb_text and (
                    not last_user_text
                    or (fb_ts is not None and (last_user_ts is None or fb_ts >= last_user_ts))
                ):
                    last_user_text = fb_text
                    if last_user_ts is None and fb_ts is not None:
                        last_user_ts = fb_ts
                if not last_comp_text:
                    try:
                        preview = resume.session_preview(
                            session_dir, max_chars=resume.PREVIEW_MAX_CHARS
                        )
                    except Exception:  # noqa: BLE001
                        preview = ""
                    if preview:
                        last_comp_text = _collapse(preview, 200)
            if need_failure:
                try:
                    failure_summary = _collapse(
                        resume.session_failure_summary(
                            session_dir, max_chars=resume.PREVIEW_MAX_CHARS
                        ),
                        200,
                    )
                except Exception:  # noqa: BLE001
                    failure_summary = ""

    return {
        "last_user_text": last_user_text,
        "last_user_ts": last_user_ts,
        "last_completion_text": last_comp_text,
        "last_completion_ts": last_comp_ts,
        "last_completion_outcome": last_comp_outcome,
        "failure_summary": failure_summary,
    }


def _load_todos(session_dir: Path, *, keep_items: bool) -> dict[str, Any] | None:
    """Count open (``pending``/``in_progress``), ``blocked``, ``done``, ``dropped`` todos.

    Reads only plain transcripts so compressed archives are NEVER unpacked into
    the shared decompression cache (strictly read-only and avoids multi-second
    eviction scans over cold archived sessions).
    """
    from local_operator.session import compression

    src_path, codec = compression.transcript_source(session_dir)
    if codec is not None or not src_path.is_file():
        return None
    from local_operator.session.transcript import read_latest_custom

    try:
        details = read_latest_custom(session_dir, "todo_snapshot", read_only=True)
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(details, Mapping):
        return None
    raw_items = details.get("items")
    if not isinstance(raw_items, list):
        return None

    open_count = 0
    blocked_count = 0
    done_count = 0
    dropped_count = 0
    total = 0
    blocked_reasons: list[str] = []
    open_items: list[dict[str, str]] = []

    def _consume(phase_name: str, item: Any) -> None:
        nonlocal open_count, blocked_count, done_count, dropped_count, total
        if not isinstance(item, Mapping):
            return
        total += 1
        status = str(item.get("status") or "pending").strip().lower()
        text = _collapse(item.get("text") or item.get("title") or "", 140)
        reason = _collapse(item.get("reason") or "", 120)
        if status in {"pending", "in_progress"}:
            open_count += 1
            if keep_items and len(open_items) < _MAX_OPEN_TODO_ITEMS:
                open_items.append(
                    {"phase": phase_name, "text": text, "status": status, "reason": ""}
                )
        elif status == "blocked":
            blocked_count += 1
            if reason and len(blocked_reasons) < 5:
                blocked_reasons.append(reason)
            if keep_items and len(open_items) < _MAX_OPEN_TODO_ITEMS:
                open_items.append(
                    {"phase": phase_name, "text": text, "status": "blocked", "reason": reason}
                )
        elif status == "done":
            done_count += 1
        elif status == "dropped":
            dropped_count += 1

    for entry in raw_items:
        if not isinstance(entry, Mapping):
            continue
        nested = entry.get("items")
        if isinstance(nested, list):
            phase_name = str(entry.get("name") or "")
            for sub in nested:
                _consume(phase_name, sub)
        else:
            # Tolerate pre-phases flat snapshots.
            _consume("", entry)

    return {
        "open": open_count,
        "blocked": blocked_count,
        "done": done_count,
        "dropped": dropped_count,
        "total": total,
        "blocked_reasons": blocked_reasons,
        "open_items": open_items,
    }


def _load_session_code_requests(
    root: Path,
    sid: str,
    stamp: float,
    *,
    entry: Mapping[str, Any] | None = None,
    max_rows: int | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Cache-only PR/MR rows for one session (ZERO network).

    Returns ``(viewed_rows, total_owned_count)``. When ``max_rows`` is set,
    only the newest ``max_rows`` owned/acted rows are merged with fetch cache
    entries so default surveys stay fast on sessions with hundreds of PRs.
    """
    from local_operator.code_requests import ledger, service

    idx = entry if entry is not None else ledger.read_index(root, sid)
    if not isinstance(idx, Mapping):
        return [], 0
    raw_rows = idx.get("rows")
    if not isinstance(raw_rows, list) or not raw_rows:
        return [], 0
    filtered = [
        raw
        for raw in raw_rows
        if isinstance(raw, Mapping) and str(raw.get("relation") or "") in _OWNED_CR_RELATIONS
    ]
    if not filtered:
        return [], 0
    total_owned = len(filtered)
    filtered.sort(key=lambda r: -(float(_epoch_s(r.get("last_at")) or 0.0)))
    if max_rows is not None and total_owned > max_rows:
        filtered = filtered[:max_rows]
    last_at_by_key = {str(r.get("key") or ""): _epoch_s(r.get("last_at")) for r in filtered}
    viewed = service.view_rows(root, filtered)
    out: list[dict[str, Any]] = []
    for row in viewed:
        summary = row.get("summary") if isinstance(row.get("summary"), Mapping) else None
        state = ""
        title = ""
        ci_status = ""
        if summary:
            state = str(summary.get("state") or "")
            if summary.get("draft") and state == "open":
                state = "draft"
            title = _collapse(summary.get("title") or "", 90)
            ci = summary.get("ci")
            if isinstance(ci, Mapping):
                ci_status = str(ci.get("status") or "")
        elif row.get("link_only"):
            state = "uncached"
        fetched_s = _epoch_s(row.get("fetched_at"))
        age_s = max(0.0, stamp - fetched_s) if fetched_s is not None else None
        key_str = str(row.get("key") or "")
        last_at_s = _epoch_s(row.get("last_at")) or last_at_by_key.get(key_str)
        out.append(
            {
                "key": key_str,
                "ref": _format_ref(row),
                "url": str(row.get("url") or (summary.get("url") if summary else "") or ""),
                "relation": str(row.get("relation") or ""),
                "state": state or "unknown",
                "ci": ci_status,
                "title": title,
                "stale": bool(row.get("stale")),
                "link_only": bool(row.get("link_only")),
                "last_at_s": last_at_s,
                "fetched_at_s": fetched_s,
                "fetched_age_s": age_s,
                "session_id": sid,
            }
        )
    out.sort(key=_cr_sort_key)
    return out, total_owned


def _classify_session(
    *,
    runtime: Mapping[str, Any] | None,
    has_open_ask: bool,
    attention: Mapping[str, Any] | None,
    wake_info: Mapping[str, Any] | None,
    monitor_info: Mapping[str, Any] | None,
    todos: Mapping[str, Any] | None,
    live_working_projects: Sequence[str],
    failed_outcome_kinds: frozenset[str],
) -> tuple[str, list[str], str, int | None]:
    """Deterministic ordered disposition, attention reasons, wake kind and next due ms."""
    state = str(runtime.get("state") or "") if runtime else ""
    is_live = state == "live"
    is_wedged = state == "wedged"
    pending_claim = str(runtime.get("pending_claim") or "") if runtime else ""

    attention_reasons: list[str] = []
    if has_open_ask:
        attention_reasons.append("open_ask")
    if pending_claim and (pending_claim != "ask" or not has_open_ask):
        attention_reasons.append(f"approval:{pending_claim}")
    if is_wedged:
        attention_reasons.append("wedged")

    wake_armed = bool(wake_info and wake_info.get("armed_count", 0) > 0)
    mon_armed = bool(monitor_info and monitor_info.get("armed_count", 0) > 0)
    any_armed = wake_armed or mon_armed
    any_automation = bool(wake_info or monitor_info)

    if wake_armed and mon_armed:
        wake_kind = "wake+monitor"
    elif wake_armed:
        wake_kind = "wake"
    elif mon_armed:
        wake_kind = "monitor"
    else:
        wake_kind = ""

    due_candidates = [
        d
        for d in (
            wake_info.get("next_due_at_ms") if wake_info and wake_armed else None,
            monitor_info.get("next_due_at_ms") if monitor_info and mon_armed else None,
        )
        if isinstance(d, int)
    ]
    next_due_ms = min(due_candidates) if due_candidates else None

    # 1. needs_attention
    if attention_reasons:
        return "needs_attention", attention_reasons, wake_kind, next_due_ms

    # 2. running
    is_busy = bool(
        is_live
        and runtime
        and (
            runtime.get("busy")
            or _pos_int(runtime.get("waiting_on")) > 0
            or _pos_int(runtime.get("subagents_running")) > 0
            or _pos_int(runtime.get("jobs_running")) > 0
        )
    )
    if is_busy:
        return "running", [], wake_kind, next_due_ms

    # 3. errored_stalled
    outcome_kind = str((attention or {}).get("kind") or "")
    outcome_cause = str((attention or {}).get("cause") or "")
    if (
        outcome_kind in failed_outcome_kinds or outcome_cause == "session_incident"
    ) and not any_armed:
        return "errored_stalled", [], wake_kind, next_due_ms

    # 4. waiting_wake
    if any_armed:
        return "waiting_wake", [], wake_kind, next_due_ms

    # 5. wake_dormant
    if any_automation:
        return "wake_dormant", [], "", None

    open_or_blocked = (
        int(todos.get("open", 0)) + int(todos.get("blocked", 0))
        if isinstance(todos, Mapping)
        else 0
    )

    # 6. stalled_idle
    if not is_live and open_or_blocked > 0:
        return "stalled_idle", [], "", None

    # 7. drift
    if not is_live and open_or_blocked == 0 and live_working_projects:
        return "drift", [], "", None

    # 8. idle_live
    if is_live:
        return "idle_live", [], "", None

    # 9. idle_clean
    return "idle_clean", [], "", None


def collect_overview(
    config_dir: Path | str,
    *,
    now: float | None = None,
    focus: str = "all",
    session: str | None = None,
    status: str | None = None,
    include_paused: bool = False,
    since_hours: int = 24,
    limit: int = 20,
    project_registry: Any | None = None,
) -> dict[str, Any]:
    """Collect one read-only, cache-only cross-session status snapshot from ``config_dir``."""
    from local_operator import projects as projects_mod
    from local_operator import resume
    from local_operator.info.collect import FAILED_OUTCOME_KINDS
    from local_operator.session import compression

    root = Path(config_dir)
    stamp = time.time() if now is None else float(now)
    now_ms = int(stamp * 1000)
    cutoff_s = stamp - max(1, int(since_hours)) * 3600.0
    errors: dict[str, str] = {}
    target_sid = (session or "").strip() or None

    # 1. Core store scans (each isolated via _safe; zero writes, zero network).
    runtimes = _scan_runtimes(root, stamp, errors)
    all_projects, page_counts, stale_window_s = _load_projects(root, project_registry, errors)
    open_asks = _load_open_asks(root, stamp, errors)
    notifications = _load_notifications(
        root, stamp, limit, errors, focus=focus, target_sid=target_sid
    )
    wakes_by_sid = _load_wakes(root, now_ms, errors)
    monitors_by_sid = _load_monitors(root, now_ms, errors)

    live_ids = {sid for sid, rt in runtimes.items() if rt["state"] == "live"}
    # Skip the extra full-store PAUSED outcome walk on non-sessions focuses:
    # recent_session_rows + batched AttentionStore state_many already cover
    # every paused/interrupted session within since_hours.
    failed_pairs, paused_pairs = _load_outcome_lists(
        root, live_ids, limit, errors, include_paused_scan=(focus == "sessions")
    )
    recent_rows = _load_recent_rows(root, limit, errors)

    # 2. Index projects by status and by session link (working vs coordination/filed).
    status_counts: dict[str, int] = {key: 0 for key in PROJECT_STATUS_ORDER}
    other_status_counts: dict[str, int] = {}
    working_projects_by_sid: dict[str, list[Any]] = {}
    live_working_keys_by_sid: dict[str, list[str]] = {}
    coord_keys_by_sid: dict[str, list[str]] = {}

    for proj in all_projects:
        st = str(proj.status or "active")
        if st in status_counts:
            status_counts[st] += 1
        else:
            other_status_counts[st] = other_status_counts.get(st, 0) + 1
        is_live_proj = st in projects_mod.PROJECT_LIVE_STATUSES
        for sid in proj.sessions:
            working_projects_by_sid.setdefault(sid, []).append(proj)
            if is_live_proj:
                live_working_keys_by_sid.setdefault(sid, []).append(proj.name)
        for sid in proj.coordination_sessions:
            coord_keys_by_sid.setdefault(sid, []).append(proj.name)

    live_project_total = sum(status_counts.get(s, 0) for s in projects_mod.PROJECT_LIVE_STATUSES)

    asks_by_sid: dict[str, list[dict[str, Any]]] = {}
    for ask in open_asks:
        if ask["session_id"]:
            asks_by_sid.setdefault(ask["session_id"], []).append(ask)

    # 3. Determine bounded candidate session set for per-session enrichment.
    #    Split into ``deep_ids`` (needs transcript/todo/PR enrichment for live
    #    rows, project flags, asks, errors, or focused views) vs lightweight
    #    candidates (gets title + batched SQLite attention outcome + wake/monitor
    #    state without reading cold transcripts on every default survey).
    candidate_ids: list[str] = []
    seen_candidates: set[str] = set()
    deep_ids: set[str] = set()

    def _add_candidate(sid: str, *, deep: bool = False) -> None:
        if not sid:
            return
        if sid not in seen_candidates:
            seen_candidates.add(sid)
            candidate_ids.append(sid)
        if deep:
            deep_ids.add(sid)

    if target_sid:
        _add_candidate(target_sid, deep=True)

    for sid in runtimes:
        _add_candidate(sid, deep=True)
    for sid in asks_by_sid:
        _add_candidate(sid, deep=True)
    for item in notifications["items"]:
        if item["session_id"]:
            _add_candidate(item["session_id"], deep=(focus in {"all", "needs"}))

    # Working sessions of live projects in scope need deep enrichment for drift flags
    # (todos, errored state, etc.). Non-live projects (paused/done/archived) do not
    # compute drift flags — skip deep-enriching their historical sessions so queries
    # like overview(focus='projects', status='done') stay fast.
    for proj in all_projects:
        if proj.status in projects_mod.PROJECT_LIVE_STATUSES:
            if focus == "projects" and status is not None and proj.status != status:
                continue
            for sid in proj.sessions:
                _add_candidate(sid, deep=True)

    # Wakes & monitors: all get title/disposition; soonest-due get deep enrichment
    # in default/sessions mode so waiting_wake rows carry context without scanning
    # 50+ dormant monitor histories on every call.
    wake_sorted = sorted(
        wakes_by_sid.items(),
        key=lambda kv: (kv[1]["armed_count"] == 0, kv[1]["next_due_at_ms"] or 10**18, kv[0]),
    )
    for idx_w, (sid, _winfo) in enumerate(wake_sorted):
        _add_candidate(sid, deep=(focus in {"all", "sessions"} and idx_w < 10))
    for sid in monitors_by_sid:
        _add_candidate(sid, deep=False)

    # Recent failed, paused and ended sessions within since_hours (bounded).
    ended_cap = max(limit * 2, 40)
    ended_added = 0
    recent_mtime_by_sid: dict[str, float] = {sid: row.mtime for sid, row in recent_rows.items()}
    for sid, mtime in failed_pairs:
        recent_mtime_by_sid.setdefault(sid, mtime)
        if mtime >= cutoff_s or sid in live_working_keys_by_sid:
            _add_candidate(sid, deep=True)
    for sid, mtime in paused_pairs:
        recent_mtime_by_sid.setdefault(sid, mtime)
        if mtime >= cutoff_s and ended_added < ended_cap:
            _add_candidate(sid, deep=(ended_added < max(limit, 25)))
            ended_added += 1
    for sid, row in recent_rows.items():
        if sid not in live_ids and row.mtime >= cutoff_s and ended_added < ended_cap:
            _add_candidate(sid, deep=(ended_added < max(limit, 25)))
            ended_added += 1

    # When focus == "code_requests", also discover any indexed PR/MR sessions.
    cr_entries_by_sid: dict[str, dict[str, Any]] = {}
    if focus == "code_requests":

        def _probe_cr_index() -> dict[str, dict[str, Any]]:
            from local_operator.code_requests import ledger

            entries, read_err = ledger.index_sessions(root)
            if read_err:
                errors["code_requests"] = "code_requests index could not be listed"
            return entries

        cr_entries_by_sid = _safe("code_requests", _probe_cr_index, {}, errors)
        # Prefer newest indexed sessions first so the enrichment stays bounded.
        cr_sorted = sorted(
            cr_entries_by_sid.items(),
            key=lambda pair: -(
                float(pair[1].get("updated_at") or 0.0) if isinstance(pair[1], Mapping) else 0.0
            ),
        )
        for sid, _entry in cr_sorted[: max(limit * 2, 60)]:
            _add_candidate(sid, deep=True)

    # 4. Batch-read attention outcomes for all candidates in one SQLite snapshot.
    attention_by_sid = _load_attention_states(root, candidate_ids, errors)

    # 5. Enrich each candidate session (purely local, read-only).
    sessions_by_sid: dict[str, dict[str, Any]] = {}
    all_code_requests: list[dict[str, Any]] = []
    seen_cr_keys: set[tuple[str, str]] = set()
    total_owned_cr_count = 0

    for sid in candidate_ids:
        rt = runtimes.get(sid)
        session_dir = root / "sessions" / sid
        dir_exists = session_dir.is_dir()
        row_meta = recent_rows.get(sid)
        is_deep = sid in deep_ids

        # Title resolution: live runtime name -> recent row name -> session_name -> sid.
        title = ""
        if rt and rt.get("conversation_name"):
            title = str(rt["conversation_name"])
        elif row_meta is not None and row_meta.name:
            title = str(row_meta.name)
        elif dir_exists:
            try:
                title = resume.session_name(session_dir) or ""
            except Exception:  # noqa: BLE001
                title = ""
        title = _collapse(title, 90) if title else sid

        att = attention_by_sid.get(sid)
        wake_info = wakes_by_sid.get(sid)
        mon_info = monitors_by_sid.get(sid)
        live_proj_keys = live_working_keys_by_sid.get(sid, [])
        all_working_keys = [p.name for p in working_projects_by_sid.get(sid, [])]

        todos = (
            _load_todos(session_dir, keep_items=(target_sid == sid))
            if (is_deep and dir_exists)
            else None
        )
        # Roster sidecar JSON parse is only needed for live sessions or explicit
        # single-session drill-down (cold sessions have no running subagents).
        subagents = (
            _safe(
                f"subagents.{sid[:8]}",
                lambda d=session_dir: projects_mod._load_subagent_summary(d),
                None,
                errors,
            )
            if dir_exists and (rt is not None or target_sid == sid)
            else None
        )

        disposition, attention_reasons, wake_kind, next_due_ms = _classify_session(
            runtime=rt,
            has_open_ask=bool(asks_by_sid.get(sid)),
            attention=att,
            wake_info=wake_info,
            monitor_info=mon_info,
            todos=todos,
            live_working_projects=live_proj_keys,
            failed_outcome_kinds=FAILED_OUTCOME_KINDS,
        )

        need_failure = (
            disposition == "errored_stalled"
            or target_sid == sid
            or (att is not None and att.get("kind") in FAILED_OUTCOME_KINDS)
        )
        if is_deep or need_failure:
            cp = _load_checkpoints(root, sid, session_dir, need_failure=need_failure)
        else:
            cp = {
                "last_user_text": "",
                "last_user_ts": None,
                "last_completion_text": "",
                "last_completion_ts": None,
                "last_completion_outcome": "",
                "failure_summary": "",
            }

        cr_rows: list[dict[str, Any]] = []
        cr_owned_n = 0
        if is_deep and focus != "automation":
            cr_cap = None if (focus == "code_requests" or target_sid == sid) else 5
            cr_rows, cr_owned_n = _safe(
                "code_requests",
                lambda s=sid, cap=cr_cap: _load_session_code_requests(
                    root, s, stamp, entry=cr_entries_by_sid.get(s), max_rows=cap
                ),
                ([], 0),
                errors,
            )
            total_owned_cr_count += cr_owned_n
            for cr in cr_rows:
                dedupe = (sid, cr["key"] or cr["ref"])
                if dedupe not in seen_cr_keys:
                    seen_cr_keys.add(dedupe)
                    all_code_requests.append(cr)

        mtime = recent_mtime_by_sid.get(sid)
        if mtime is None and dir_exists:
            src_path, _codec = compression.transcript_source(session_dir)
            try:
                mtime = (
                    os.stat(src_path).st_mtime
                    if src_path.is_file()
                    else os.stat(session_dir).st_mtime
                )
            except OSError:
                mtime = None

        last_activity_s = max(
            (
                t
                for t in (
                    mtime,
                    cp["last_user_ts"],
                    cp["last_completion_ts"],
                    rt["started_at"] if rt else None,
                )
                if t is not None
            ),
            default=None,
        )

        user_age_s = (
            max(0.0, stamp - cp["last_user_ts"]) if cp["last_user_ts"] is not None else None
        )
        age_s = max(0.0, stamp - last_activity_s) if last_activity_s is not None else None
        ended_recently = bool(
            (rt is None or rt["state"] != "live")
            and last_activity_s is not None
            and last_activity_s >= cutoff_s
        )
        outcome_kind = (
            str(att.get("kind") or "")
            if isinstance(att, Mapping) and att.get("kind")
            else (cp["last_completion_outcome"] or "unknown")
        )
        failure_reason = (
            cp["failure_summary"]
            or (str(att.get("reason") or "") if isinstance(att, Mapping) else "")
            or (str(att.get("cause") or "") if isinstance(att, Mapping) else "")
        )
        next_wake_in_s = ((next_due_ms / 1000.0) - stamp) if next_due_ms is not None else None

        sessions_by_sid[sid] = {
            "session_id": sid,
            "title": title,
            "exists": dir_exists or rt is not None,
            "disposition": disposition,
            "attention_reasons": attention_reasons,
            "runtime": rt,
            "attention": att,
            "outcome_kind": outcome_kind,
            "reason": failure_reason,
            "age_s": age_s,
            "wake_kind": wake_kind,
            "wake_armed": bool(wake_kind),
            "next_due_at_ms": next_due_ms,
            "next_wake_in_s": next_wake_in_s,
            "wakes": wake_info,
            "monitors": mon_info,
            "todos": todos,
            "subagents": subagents,
            "code_requests": cr_rows,
            "code_requests_total": cr_owned_n,
            "working_projects": all_working_keys,
            "unclosed_projects": list(live_proj_keys),
            "coordination_projects": coord_keys_by_sid.get(sid, []),
            "unlinked_live": bool(rt and rt["state"] == "live" and not live_proj_keys),
            "last_user_text": cp["last_user_text"],
            "last_user_ts": cp["last_user_ts"],
            "last_user_age_s": user_age_s,
            "last_user_within_window": bool(
                cp["last_user_ts"] is not None and cp["last_user_ts"] >= cutoff_s
            ),
            "last_completion_text": cp["last_completion_text"],
            "last_completion_ts": cp["last_completion_ts"],
            "last_completion_outcome": cp["last_completion_outcome"],
            "failure_summary": cp["failure_summary"],
            "last_activity_s": last_activity_s,
            "ended_recently": ended_recently,
        }

    # 6. Derive project records & drift flags.
    selected_projects: list[dict[str, Any]] = []
    for proj in all_projects:
        st = str(proj.status or "active")
        if status is not None:
            if st != status:
                continue
        else:
            allowed = set(projects_mod.PROJECT_LIVE_STATUSES)
            if include_paused:
                allowed.add("paused")
            if st not in allowed:
                continue

        is_live_status = st in projects_mod.PROJECT_LIVE_STATUSES
        working_sids = list(proj.sessions)
        live_sess = 0
        running_sess = 0
        wake_armed_sess = 0
        errored_sess = 0
        all_cold_clean = bool(working_sids)

        for sid in working_sids:
            srec = sessions_by_sid.get(sid)
            if srec is None:
                continue
            rt = srec["runtime"]
            is_live_rt = bool(rt and rt["state"] == "live")
            if is_live_rt:
                live_sess += 1
                all_cold_clean = False
            if srec["disposition"] == "running":
                running_sess += 1
            if srec["wake_armed"]:
                wake_armed_sess += 1
                all_cold_clean = False
            if srec["disposition"] == "needs_attention" or asks_by_sid.get(sid):
                all_cold_clean = False
            if (srec["disposition"] == "errored_stalled" and srec["exists"]) or (
                rt and rt["state"] == "wedged"
            ):
                errored_sess += 1
                all_cold_clean = False
            todos = srec["todos"]
            if todos and (todos["open"] + todos["blocked"] > 0):
                all_cold_clean = False

        wake_armed = wake_armed_sess > 0
        is_stale_raw = (
            projects_mod.progress_is_stale(proj, now=stamp, window=stale_window_s)
            if is_live_status
            else False
        )

        # Crucial rule: a wake-armed project is NEVER flagged unattended_stale / STALE.
        flags: list[str] = []
        if is_live_status:
            if errored_sess > 0:
                flags.append("errored_session")
            if is_stale_raw and not wake_armed:
                if live_sess == 0:
                    flags.append("unattended_stale")
                else:
                    flags.append("stale_while_running")
            if not working_sids:
                flags.append("no_sessions")
            elif live_sess == 0 and not wake_armed:
                flags.append("no_live_session")

            milestones = list(proj.milestones or ())
            all_ms_done = bool(milestones) and all(m.completed_at is not None for m in milestones)
            if all_ms_done or (all_cold_clean and errored_sess == 0):
                flags.append("close_candidate")

        ms_done = sum(1 for m in (proj.milestones or ()) if m.completed_at is not None)
        ms_total = len(proj.milestones or ())
        progress_age_s = (
            max(0.0, stamp - proj.progress_updated_at)
            if proj.progress and proj.progress_updated_at is not None
            else (max(0.0, stamp - proj.created_at) if proj.created_at > 0 else None)
        )
        activity_stamp = float(
            proj.progress_updated_at or proj.updated_at or proj.created_at or 0.0
        )

        selected_projects.append(
            {
                "name": proj.name,
                "title": projects_mod.display_name(proj),
                "has_distinct_title": bool(proj.title and proj.title != proj.name),
                "status": st,
                "owner": proj.owner,
                "team": proj.team,
                "target_date": proj.target_date,
                "progress": _collapse(proj.progress or "", 180),
                "progress_age_s": progress_age_s,
                "activity_stamp": activity_stamp,
                "milestones_done": ms_done,
                "milestones_total": ms_total,
                "working_sessions": working_sids,
                "coordination_sessions": list(proj.coordination_sessions),
                "live_sessions": live_sess,
                "running_sessions": running_sess,
                "wake_armed_sessions": wake_armed_sess,
                "errored_sessions": errored_sess,
                "wake_armed": wake_armed,
                "flags": flags,
                "needs_look": bool(flags),
            }
        )

    def _flag_rank(row: Mapping[str, Any]) -> int:
        row_flags = set(row["flags"])
        for idx, flag in enumerate(_PROJECT_FLAG_SEVERITY):
            if flag in row_flags:
                return idx
        return len(_PROJECT_FLAG_SEVERITY)

    needs_look_projects = sorted(
        (p for p in selected_projects if p["needs_look"]),
        key=lambda p: (_flag_rank(p), p["activity_stamp"], p["name"].casefold()),
    )
    moving_projects = sorted(
        (p for p in selected_projects if not p["needs_look"]),
        key=lambda p: (-p["activity_stamp"], p["name"].casefold()),
    )

    # 7. Assemble "Needs you now" — ALWAYS complete across open asks, pending gates,
    #    wedged runtimes, errored-stalled sessions, and actionable unread notices.
    enriched_asks: list[dict[str, Any]] = []
    for ask in open_asks:
        sid = ask["session_id"]
        srec = sessions_by_sid.get(sid)
        enriched_asks.append(
            {
                **ask,
                "session_title": srec["title"] if srec else sid,
                "projects": list(live_working_keys_by_sid.get(sid, [])),
            }
        )
    enriched_asks.sort(
        key=lambda a: (
            not a["overdue"],
            not a["urgent"],
            a["remaining_s"] if a["remaining_s"] is not None else float("inf"),
            -(a["age_s"] or 0.0),
        )
    )

    pending_approvals: list[dict[str, Any]] = []
    wedged_sessions: list[dict[str, Any]] = []
    errored_stalled_sessions: list[dict[str, Any]] = []

    for sid, srec in sessions_by_sid.items():
        rt = srec["runtime"]
        if rt and rt["state"] == "wedged":
            wedged_sessions.append(srec)
        if rt and rt["pending_claim"]:
            claim = rt["pending_claim"]
            # Avoid duplicating a queued ask already shown in open_asks.
            if claim != "ask" or not asks_by_sid.get(sid):
                pending_approvals.append(
                    {
                        "session_id": sid,
                        "session_title": srec["title"],
                        "claim": claim,
                        "projects": list(srec["unclosed_projects"]),
                        "heartbeat_age_s": rt["heartbeat_age_s"],
                    }
                )
        if srec["disposition"] == "errored_stalled" and srec["exists"]:
            errored_stalled_sessions.append(srec)

    errored_stalled_sessions.sort(key=lambda s: -(s["last_activity_s"] or 0.0))
    wedged_sessions.sort(key=lambda s: -(s["runtime"]["heartbeat_age_s"] if s["runtime"] else 0.0))

    enriched_notices: list[dict[str, Any]] = []
    for item in notifications["items"]:
        sid = item["session_id"]
        srec = sessions_by_sid.get(sid)
        enriched_notices.append(
            {
                **item,
                "session_title": srec["title"] if srec else sid,
                "projects": list(live_working_keys_by_sid.get(sid, [])),
            }
        )

    needs_total = (
        len(enriched_asks)
        + len(pending_approvals)
        + len(wedged_sessions)
        + len(errored_stalled_sessions)
        + int(notifications["actionable_unread"])
    )

    # 8. Group sessions for rendering.
    session_list = list(sessions_by_sid.values())
    unlinked_live_count = sum(1 for s in session_list if s["unlinked_live"])
    ended_recent_sessions = sorted(
        (s for s in session_list if s["ended_recently"] and s["exists"]),
        key=lambda s: -(s["last_activity_s"] or 0.0),
    )

    # 9. Automation summary.
    wake_armed_sessions_n = sum(1 for w in wakes_by_sid.values() if w["armed_count"] > 0)
    wake_dormant_rows_n = sum(w["dormant_count"] for w in wakes_by_sid.values())
    mon_armed_sessions_n = sum(1 for m in monitors_by_sid.values() if m["armed_count"] > 0)
    mon_failing_n = sum(m["failing_count"] for m in monitors_by_sid.values())
    mon_blind_n = sum(m["blind_count"] for m in monitors_by_sid.values())
    mon_deferred_n = sum(m["deferred_count"] for m in monitors_by_sid.values())
    mon_dormant_n = sum(m["dormant_count"] for m in monitors_by_sid.values())

    next_wake: dict[str, Any] | None = None
    for sid, w in wakes_by_sid.items():
        due = w["next_due_at_ms"]
        if w["armed_count"] > 0 and due is not None:
            if next_wake is None or due < next_wake["next_due_at_ms"]:
                srec = sessions_by_sid.get(sid)
                next_wake = {
                    "session_id": sid,
                    "session_title": srec["title"] if srec else sid,
                    "next_due_at_ms": due,
                    "due_in_s": (due / 1000.0) - stamp,
                }

    sample_monitor_failure: dict[str, str] | None = None
    for sid, m in monitors_by_sid.items():
        if m["first_failure"]:
            srec = sessions_by_sid.get(sid)
            sample_monitor_failure = {
                "session_id": sid,
                "session_title": srec["title"] if srec else sid,
                "detail": m["first_failure"],
            }
            break

    # 10. Sort code_requests: open/draft first, then freshest fetched/activity, then ref.
    all_code_requests.sort(key=_cr_sort_key)

    # Drill-down target resolution.
    target_record: dict[str, Any] | None = None
    if target_sid is not None:
        srec = sessions_by_sid.get(target_sid)
        target_notices = [
            {
                **item,
                "session_title": srec["title"] if srec else target_sid,
                "projects": list(live_working_keys_by_sid.get(target_sid, [])),
            }
            for item in notifications["session_items"]
        ]
        if srec is not None and (
            srec["exists"]
            or srec["working_projects"]
            or srec["coordination_projects"]
            or asks_by_sid.get(target_sid)
            or target_notices
            or wakes_by_sid.get(target_sid)
            or monitors_by_sid.get(target_sid)
        ):
            linked_project_details = [
                {
                    "name": p.name,
                    "title": projects_mod.display_name(p),
                    "status": p.status,
                    "role": "working" if target_sid in p.sessions else "filed",
                    "progress": _collapse(p.progress or "", 200),
                    "progress_age_s": (
                        max(0.0, stamp - p.progress_updated_at)
                        if p.progress and p.progress_updated_at is not None
                        else None
                    ),
                    "milestones": [
                        {
                            "name": m.name,
                            "target_date": m.target_date,
                            "completed_at": m.completed_at,
                        }
                        for m in (p.milestones or ())
                    ],
                }
                for p in all_projects
                if target_sid in p.sessions or target_sid in p.coordination_sessions
            ]
            target_record = {
                **srec,
                "asks": [a for a in enriched_asks if a["session_id"] == target_sid],
                "notices": target_notices,
                "linked_projects": linked_project_details,
            }

    generated_utc = datetime.fromtimestamp(stamp, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    return {
        "generated_at": stamp,
        "generated_utc": generated_utc,
        "focus": focus,
        "since_hours": int(since_hours),
        "limit": int(limit),
        "status_filter": status,
        "include_paused": bool(include_paused),
        "session_filter": target_sid,
        "session_detail": target_record,
        "errors": errors,
        "counts": {
            "projects_total": len(all_projects),
            "projects_live": live_project_total,
            "projects_paused": status_counts["paused"],
            "projects_done": status_counts["done"],
            "projects_archived": status_counts["archived"],
            "projects_by_status": {**status_counts, **other_status_counts},
            "projects_page": page_counts,
            "sessions_live": len(live_ids),
            "sessions_wedged": len(wedged_sessions),
            "sessions_running": sum(1 for s in session_list if s["disposition"] == "running"),
            "sessions_unlinked_live": unlinked_live_count,
            "sessions_ended_recent": len(ended_recent_sessions),
            "open_asks": len(enriched_asks),
            "pending_approvals": len(pending_approvals),
            "errored_stalled": len(errored_stalled_sessions),
            "unread_notices": int(notifications["actionable_unread"]),
            "low_unread_notices": int(notifications["low_unread"]),
            "needs_total": needs_total,
            "wake_sessions_total": len(wakes_by_sid),
            "wake_sessions_armed": wake_armed_sessions_n,
            "wake_dormant_rows": wake_dormant_rows_n,
            "monitor_sessions_total": len(monitors_by_sid),
            "monitor_sessions_armed": mon_armed_sessions_n,
            "monitors_failing": mon_failing_n,
            "monitors_blind": mon_blind_n,
            "monitors_deferred": mon_deferred_n,
            "monitors_dormant": mon_dormant_n,
            "code_requests_total": (
                len(all_code_requests) if focus == "code_requests" else total_owned_cr_count
            ),
        },
        "needs": {
            "asks": enriched_asks,
            "approvals": pending_approvals,
            "wedged": wedged_sessions,
            "errored_stalled": errored_stalled_sessions,
            "notices": enriched_notices,
            "low_unread_notices": int(notifications["low_unread"]),
        },
        "projects": {
            "needs_look": needs_look_projects,
            "moving": moving_projects,
            "total_selected": len(selected_projects),
        },
        "sessions": {
            "by_id": sessions_by_sid,
            "ended_recent": ended_recent_sessions,
        },
        "automation": {
            "wakes": wakes_by_sid,
            "monitors": monitors_by_sid,
            "next_wake": next_wake,
            "sample_monitor_failure": sample_monitor_failure,
        },
        "code_requests": all_code_requests,
    }


__all__ = ["PROJECT_STATUS_ORDER", "collect_overview"]
