"""Unit tests for ``local_operator.overview`` (read-only cross-session aggregator)."""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

import pytest

from local_operator.asks import store as ask_store
from local_operator.code_requests import cache as fetch_cache
from local_operator.code_requests import ledger as cr_ledger
from local_operator.code_requests.refs import parse_any
from local_operator.monitors import store as monitor_store
from local_operator.notifications.store import NotificationStore
from local_operator.overview import collect_overview
from local_operator.projects import ProjectEdit, ProjectMilestone, ProjectRegistry
from local_operator.session.attention import AttentionStore, conversation_identity
from local_operator.session.runtime import registry as runtime_registry
from local_operator.session.runtime.types import RUN_DIRNAME, SessionRecord
from local_operator.wakes import store as wake_store


def _make_session(
    root: Path,
    sid: str,
    *,
    user_text: str = "Fix the pipeline",
    assistant_text: str = "Investigating now.",
    user_ts: float | None = None,
    todos: list[dict[str, Any]] | None = None,
    incident_raw: str | None = None,
    mtime: float | None = None,
) -> Path:
    """Create a minimal plain-transcript session directory under ``root/sessions/<sid>``."""
    sdir = root / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    ts = time.time() if user_ts is None else user_ts
    rows: list[dict[str, Any]] = [
        {
            "id": "e1",
            "type": "message",
            "ts": ts,
            "payload": {"role": "user", "content": user_text},
        },
        {
            "id": "e2",
            "type": "message",
            "ts": ts + 1.0,
            "payload": {"role": "assistant", "content": assistant_text},
        },
    ]
    if todos is not None:
        rows.append(
            {
                "id": "e3",
                "type": "custom",
                "ts": ts + 2.0,
                "payload": {
                    "custom_type": "todo_snapshot",
                    "details": {"items": todos},
                },
            }
        )
    if incident_raw is not None:
        rows.append(
            {
                "id": "e4",
                "type": "custom",
                "ts": ts + 3.0,
                "payload": {
                    "custom_type": "session_incident",
                    "details": {"raw": incident_raw, "category": "provider"},
                },
            }
        )
    tpath = sdir / "transcript.jsonl"
    tpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    if mtime is not None:
        os.utime(tpath, (mtime, mtime))
        os.utime(sdir, (mtime, mtime))
    return sdir


def _write_runtime(
    root: Path,
    sid: str,
    *,
    pid: int | None = None,
    busy: bool = False,
    pending: str | None = None,
    waiting_on: int = 0,
    subagents_running: int | None = None,
    jobs_running: int | None = None,
    heartbeat_at: float | None = None,
    started_at: float | None = None,
    conversation_name: str = "",
) -> Path:
    now = time.time()
    rec = SessionRecord(
        pid=os.getpid() if pid is None else pid,
        kind="tui",
        session_id=sid,
        cwd=str(root),
        model_label="test/model",
        conversation_name=conversation_name or f"Session {sid[:6]}",
        started_at=now - 60 if started_at is None else started_at,
        heartbeat_at=now if heartbeat_at is None else heartbeat_at,
        control_port=0,
        control_key="",
        busy=busy,
        pending=pending,
        waiting_on=waiting_on,
        subagents_running=subagents_running,
        jobs_running=jobs_running,
    )
    run_dir = root / RUN_DIRNAME
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / f"{rec.pid}.json"
    path.write_text(json.dumps(rec.to_json()), encoding="utf-8")
    return path


def _write_ask_index(
    root: Path,
    sid: str,
    ask_id: str,
    question: str,
    *,
    created_at_ms: int,
    expires_at_ms: int,
    urgent: bool = False,
) -> None:
    asks_dir = root / "asks"
    asks_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": ask_store.INDEX_SCHEMA,
        "session_id": sid,
        "updated_at": created_at_ms,
        "asks": [
            {
                "ask_id": ask_id,
                "created_at": created_at_ms,
                "expires_at": expires_at_ms,
                "timeout_s": 3600,
                "urgent": urgent,
                "status": ask_store.STATUS_OPEN,
                "delivered": False,
                "questions": [{"question": question, "header": "Decision"}],
            }
        ],
    }
    (asks_dir / f"{sid}.json").write_text(json.dumps(payload), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Strict read-only & zero-write invariants
# ---------------------------------------------------------------------------


def test_empty_root_is_strictly_read_only_and_creates_nothing(tmp_path: Path) -> None:
    root = tmp_path / "fresh-config"
    root.mkdir()
    before = list(root.rglob("*"))

    snap = collect_overview(root, now=1_800_000_000.0)

    assert snap["errors"] == {}
    assert snap["counts"]["projects_total"] == 0
    assert snap["counts"]["sessions_live"] == 0
    assert snap["counts"]["needs_total"] == 0
    # Zero files or directories created (no notifications.db, attention.db, run/, projects/).
    assert list(root.rglob("*")) == before
    assert not (root / "notifications.db").exists()
    assert not (root / "attention.db").exists()


def test_collect_overview_never_reaps_stale_runtime_records(tmp_path: Path) -> None:
    """Hard invariant: overview scans with reap=False so dead PIDs stay intact."""
    root = tmp_path / "cfg"
    root.mkdir()
    # Dead PID record (999_999_999 is not alive)
    stale_path = _write_runtime(root, "stale0000001", pid=999_999_999, conversation_name="Dead")
    assert stale_path.is_file()

    snap = collect_overview(root)

    # Stale record file MUST NOT be deleted or moved aside.
    assert stale_path.is_file()
    assert not (root / "run" / "reaped").exists()
    assert snap["counts"]["sessions_live"] == 0
    assert "stale0000001" not in snap["sessions"]["by_id"]


def test_corrupt_stores_degrade_gracefully_per_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "cfg"
    root.mkdir()
    reg = ProjectRegistry(root)
    reg.create_project(ProjectEdit(name="healthy-stream", status="active", progress="moving"))

    # Corrupt SQLite files & unreadable wakes/monitors probes
    (root / "notifications.db").write_bytes(b"not-a-sqlite-file")
    (root / "attention.db").write_bytes(b"also-corrupt")
    monkeypatch.setattr(
        wake_store, "read_index_report", lambda _r: (_ for _ in ()).throw(OSError("boom-wakes"))
    )
    (root / "wakes").mkdir()

    snap = collect_overview(root, project_registry=reg)

    # Healthy projects still collected despite broken sibling stores.
    assert snap["counts"]["projects_live"] == 1
    assert any(p["name"] == "healthy-stream" for p in snap["projects"]["needs_look"])
    # Wake probe error recorded explicitly in errors dict.
    assert "wakes" in snap["errors"]
    assert "OSError" in snap["errors"]["wakes"]


# ---------------------------------------------------------------------------
# 2. All 9 per-session dispositions & precedence
# ---------------------------------------------------------------------------


def test_all_nine_session_dispositions_and_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "cfg"
    root.mkdir()
    now = time.time()
    now_ms = int(now * 1000)

    # Create directories for each disposition case.
    sids = {
        "ask_busy": "aaaa00000001",
        "gate": "aaaa00000002",
        "wedged": "aaaa00000003",
        "running_sub": "aaaa00000004",
        "errored": "aaaa00000005",
        "wait_both": "aaaa00000006",
        "dormant": "aaaa00000007",
        "stalled": "aaaa00000008",
        "drift": "aaaa00000009",
        "idle_live": "aaaa00000010",
        "idle_clean": "aaaa00000011",
        "internal_only": "aaaa00000012",
        "coord_only": "aaaa00000013",
    }
    for key, sid in sids.items():
        todos = None
        incident = None
        if key == "stalled":
            todos = [
                {
                    "name": "Phase 1",
                    "items": [
                        {"text": "Do active work", "status": "in_progress"},
                        {"text": "Await DNS", "status": "blocked", "reason": "waiting on IT"},
                        {"text": "Finished step", "status": "done"},
                    ],
                }
            ]
        elif key in {"drift", "idle_clean", "coord_only"}:
            todos = [{"name": "P", "items": [{"text": "All done", "status": "done"}]}]
        elif key == "errored":
            incident = "HTTP 503 upstream overloaded"
        _make_session(
            root,
            sid,
            user_text=f"User prompt for {key}",
            assistant_text=f"Closing reply for {key}",
            user_ts=now - 120,
            todos=todos,
            incident_raw=incident,
            mtime=now - 60,
        )

    # Synthetic runtime records via monkeypatched runtime_registry.scan (multiple live PIDs).
    def _fake_scan(_root: Path, reap: bool = True) -> list[tuple[SessionRecord, str]]:
        assert reap is False, "overview must ALWAYS scan runtimes with reap=False"
        return [
            (
                SessionRecord(
                    pid=1001,
                    kind="tui",
                    session_id=sids["ask_busy"],
                    cwd=str(root),
                    model_label="m",
                    conversation_name="Ask While Busy",
                    started_at=now - 300,
                    heartbeat_at=now - 2,
                    control_port=0,
                    control_key="",
                    busy=True,
                    subagents_running=1,
                ),
                "live",
            ),
            (
                SessionRecord(
                    pid=1002,
                    kind="tui",
                    session_id=sids["gate"],
                    cwd=str(root),
                    model_label="m",
                    conversation_name="Approval Gate",
                    started_at=now - 300,
                    heartbeat_at=now - 2,
                    control_port=0,
                    control_key="",
                    busy=False,
                    pending="approval",
                ),
                "live",
            ),
            (
                SessionRecord(
                    pid=1003,
                    kind="tui",
                    session_id=sids["wedged"],
                    cwd=str(root),
                    model_label="m",
                    conversation_name="Wedged Proc",
                    started_at=now - 600,
                    heartbeat_at=now - 400,
                    control_port=0,
                    control_key="",
                    busy=True,
                ),
                "wedged",
            ),
            (
                SessionRecord(
                    pid=1004,
                    kind="tui",
                    session_id=sids["running_sub"],
                    cwd=str(root),
                    model_label="m",
                    conversation_name="Running Subagents",
                    started_at=now - 200,
                    heartbeat_at=now - 1,
                    control_port=0,
                    control_key="",
                    busy=False,
                    subagents_running=2,
                ),
                "live",
            ),
            (
                SessionRecord(
                    pid=1005,
                    kind="tui",
                    session_id=sids["idle_live"],
                    cwd=str(root),
                    model_label="m",
                    conversation_name="Idle Warm",
                    started_at=now - 200,
                    heartbeat_at=now - 1,
                    control_port=0,
                    control_key="",
                    busy=False,
                ),
                "live",
            ),
        ]

    (root / RUN_DIRNAME).mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(runtime_registry, "scan", _fake_scan)

    # Open ask on ask_busy (must classify as needs_attention EVEN THOUGH busy+subagent running!).
    _write_ask_index(
        root,
        sids["ask_busy"],
        "ask-001",
        "Approve production cutover?",
        created_at_ms=now_ms - 600_000,
        expires_at_ms=now_ms + 1_800_000,
        urgent=True,
    )

    # Attention store: errored session failed with error; idle_clean completed cleanly.
    att = AttentionStore(root / "attention.db")
    att.publish(
        conversation_identity(root / "sessions" / sids["errored"]),
        token=str(uuid.uuid4()),
        anchor="e2",
        kind="error",
        reason="upstream timeout",
        cause="session_incident",
    )
    att.publish(
        conversation_identity(root / "sessions" / sids["idle_clean"]),
        token=str(uuid.uuid4()),
        anchor="e2",
        kind="complete",
    )

    # Wakes:
    # - wait_both has an armed visible wake + armed monitor -> waiting_wake (wake+monitor)
    # - dormant has a held wake -> wake_dormant
    # - internal_only has ONLY hidden patience/ask_timeout/cache_keepalive rows -> idle_clean!
    wake_store.write_entry(
        root,
        sids["wait_both"],
        cwd=str(root),
        schedules=[{"id": "w1", "message": "Check rollout", "next_due_at": now_ms + 600_000}],
    )
    wake_store.write_entry(
        root,
        sids["dormant"],
        cwd=str(root),
        schedules=[{"id": "w1", "message": "Held wake", "next_due_at": now_ms + 600_000}],
        preserve={"stopped_at": now_ms - 10_000},
    )
    wake_store.write_entry(
        root,
        sids["internal_only"],
        cwd=str(root),
        schedules=[
            {"id": "p1", "kind": "patience", "message": "wait", "next_due_at": now_ms + 60_000},
            {"id": "a1", "kind": "ask_timeout", "message": "t", "next_due_at": now_ms + 60_000},
            {"id": "c1", "kind": "cache_keepalive", "message": "k", "next_due_at": now_ms + 60_000},
        ],
    )

    # Monitor on wait_both
    monitor_store.write_entry(
        root,
        sids["wait_both"],
        cwd=str(root),
        monitors=[
            {
                "id": "m1",
                "name": "CI watch",
                "tool": "code_requests",
                "every_ms": 60_000,
                "next_due_at": now_ms + 300_000,
            }
        ],
    )

    # Projects: link drift as working, coord_only as coordination (filed only).
    reg = ProjectRegistry(root)
    p_drift = reg.create_project(ProjectEdit(name="live-drift-proj", status="active"))
    reg.link_session(p_drift.id, sids["drift"], role="work")
    reg.link_session(p_drift.id, sids["coord_only"], role="coordination")

    # Notifications: 1 high, 1 low.
    nstore = NotificationStore(root)
    nstore.notify(sids["idle_live"], title="High alert", body_md="Check billing", priority="high")
    nstore.notify(sids["idle_clean"], title="Low info", body_md="FYI only", priority="low")

    snap = collect_overview(root, now=now, project_registry=reg)
    by_id = snap["sessions"]["by_id"]

    assert by_id[sids["ask_busy"]]["disposition"] == "needs_attention"
    assert "open_ask" in by_id[sids["ask_busy"]]["attention_reasons"]
    assert by_id[sids["gate"]]["disposition"] == "needs_attention"
    assert "approval:approval" in by_id[sids["gate"]]["attention_reasons"]
    assert by_id[sids["wedged"]]["disposition"] == "needs_attention"
    assert "wedged" in by_id[sids["wedged"]]["attention_reasons"]
    assert by_id[sids["running_sub"]]["disposition"] == "running"
    assert by_id[sids["errored"]]["disposition"] == "errored_stalled"
    assert "503" in by_id[sids["errored"]]["failure_summary"]
    assert by_id[sids["wait_both"]]["disposition"] == "waiting_wake"
    assert by_id[sids["wait_both"]]["wake_kind"] == "wake+monitor"
    assert by_id[sids["dormant"]]["disposition"] == "wake_dormant"
    assert by_id[sids["stalled"]]["disposition"] == "stalled_idle"
    assert by_id[sids["stalled"]]["todos"]["open"] == 1  # in_progress counted as open
    assert by_id[sids["stalled"]]["todos"]["blocked"] == 1
    assert by_id[sids["stalled"]]["todos"]["blocked_reasons"] == ["waiting on IT"]
    assert by_id[sids["drift"]]["disposition"] == "drift"
    assert by_id[sids["drift"]]["unclosed_projects"] == ["live-drift-proj"]
    assert by_id[sids["idle_live"]]["disposition"] == "idle_live"
    assert by_id[sids["idle_clean"]]["disposition"] == "idle_clean"
    # Hidden internal timers must NOT arm a session!
    assert by_id[sids["internal_only"]]["disposition"] == "idle_clean"
    assert not by_id[sids["internal_only"]]["wake_armed"]
    # Coordination-only link must NOT flag drift!
    assert by_id[sids["coord_only"]]["disposition"] == "idle_clean"

    # Needs you now completeness
    assert len(snap["needs"]["asks"]) == 1
    assert snap["needs"]["asks"][0]["question"] == "Approve production cutover?"
    assert len(snap["needs"]["approvals"]) == 1
    assert len(snap["needs"]["wedged"]) == 1
    assert len(snap["needs"]["errored_stalled"]) == 1
    assert snap["counts"]["unread_notices"] == 1
    assert snap["counts"]["low_unread_notices"] == 1
    assert snap["counts"]["needs_total"] == 5


# ---------------------------------------------------------------------------
# 3. Project drift flags — wake-armed NEVER flagged STALE
# ---------------------------------------------------------------------------


def test_project_drift_flags_never_mark_wake_armed_as_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "cfg"
    root.mkdir()
    now = time.time()
    now_ms = int(now * 1000)
    old_stamp = now - 7 * 86400  # 7 days old -> strictly > stale_after_s

    sid_wake = "bbbb00000001"
    sid_cold_todo = "bbbb00000002"
    sid_cold_done = "bbbb00000003"
    sid_live = "bbbb00000004"
    sid_err = "bbbb00000005"

    _make_session(root, sid_wake, user_ts=old_stamp, mtime=old_stamp)
    _make_session(
        root,
        sid_cold_todo,
        user_ts=old_stamp,
        mtime=old_stamp,
        todos=[{"name": "P", "items": [{"text": "Open task", "status": "pending"}]}],
    )
    _make_session(
        root,
        sid_cold_done,
        user_ts=old_stamp,
        mtime=old_stamp,
        todos=[{"name": "P", "items": [{"text": "Done task", "status": "done"}]}],
    )
    _make_session(root, sid_live, user_ts=now - 60, mtime=now - 60)
    _make_session(root, sid_err, user_ts=now - 60, mtime=now - 60)

    # Arm a visible wake on sid_wake
    wake_store.write_entry(
        root,
        sid_wake,
        cwd=str(root),
        schedules=[{"id": "w1", "message": "Daily check", "next_due_at": now_ms + 3_600_000}],
    )
    # Mark sid_live running
    (root / RUN_DIRNAME).mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        runtime_registry,
        "scan",
        lambda _r, reap=True: [
            (
                SessionRecord(
                    pid=2001,
                    kind="tui",
                    session_id=sid_live,
                    cwd=str(root),
                    model_label="m",
                    conversation_name="Live Worker",
                    started_at=now - 100,
                    heartbeat_at=now - 1,
                    control_port=0,
                    control_key="",
                    busy=True,
                ),
                "live",
            )
        ],
    )
    # Mark sid_err errored
    att = AttentionStore(root / "attention.db")
    att.publish(
        conversation_identity(root / "sessions" / sid_err),
        token=str(uuid.uuid4()),
        anchor="e2",
        kind="error",
        reason="crash",
    )

    reg = ProjectRegistry(root)

    def _seed_project(
        name: str,
        *,
        status: str = "active",
        sessions: list[str] = (),
        milestones: list[ProjectMilestone] = (),
        progress_at: float = old_stamp,
    ) -> None:
        p = reg.create_project(
            ProjectEdit(
                name=name,
                status=status,  # type: ignore[arg-type]
                progress="recorded update",
                milestones=list(milestones),
            )
        )
        for s in sessions:
            reg.link_session(p.id, s, role="work")
        # Backdate progress_updated_at & created_at directly in the JSON row
        row_path = reg.projects_dir / f"{p.id}.json"
        data = json.loads(row_path.read_text(encoding="utf-8"))
        data["progress_updated_at"] = progress_at
        data["created_at"] = progress_at
        row_path.write_text(json.dumps(data), encoding="utf-8")

    _seed_project("wake-armed-stream", sessions=[sid_wake], progress_at=old_stamp)
    _seed_project("unattended-stale-stream", sessions=[sid_cold_todo], progress_at=old_stamp)
    _seed_project("close-by-cold-clean", sessions=[sid_cold_done], progress_at=now - 60)
    _seed_project(
        "close-by-milestones",
        sessions=[sid_live],
        milestones=[ProjectMilestone(name="Ship", completed_at="2026-12-19")],
        progress_at=now - 60,
    )
    _seed_project("stale-while-running", sessions=[sid_live], progress_at=old_stamp)
    _seed_project("no-sessions-stream", sessions=[], progress_at=now - 60)
    _seed_project("errored-stream", sessions=[sid_err], progress_at=now - 60)
    _seed_project("paused-stream", status="paused", sessions=[], progress_at=old_stamp)
    _seed_project("done-stream", status="done", sessions=[], progress_at=old_stamp)
    reg.refresh()

    snap = collect_overview(root, now=now, project_registry=reg)
    all_proj = {p["name"]: p for p in snap["projects"]["needs_look"] + snap["projects"]["moving"]}

    # #1 false alarm fix: wake-armed project with 7d-old progress is NEVER stale!
    assert "unattended_stale" not in all_proj["wake-armed-stream"]["flags"]
    assert "stale_while_running" not in all_proj["wake-armed-stream"]["flags"]
    assert "no_live_session" not in all_proj["wake-armed-stream"]["flags"]
    assert all_proj["wake-armed-stream"]["wake_armed"] is True
    assert all_proj["wake-armed-stream"]["needs_look"] is False

    # Unattended stale (with open todo so not close_candidate)
    assert "unattended_stale" in all_proj["unattended-stale-stream"]["flags"]
    assert "no_live_session" in all_proj["unattended-stale-stream"]["flags"]
    assert "close_candidate" not in all_proj["unattended-stale-stream"]["flags"]

    # Close candidates
    assert "close_candidate" in all_proj["close-by-cold-clean"]["flags"]
    assert "close_candidate" in all_proj["close-by-milestones"]["flags"]

    # Stale while running
    assert "stale_while_running" in all_proj["stale-while-running"]["flags"]
    assert "unattended_stale" not in all_proj["stale-while-running"]["flags"]

    # No sessions & errored session
    assert "no_sessions" in all_proj["no-sessions-stream"]["flags"]
    assert "errored_session" in all_proj["errored-stream"]["flags"]

    # Paused & done hidden by default, counted accurately in counts
    assert "paused-stream" not in all_proj
    assert "done-stream" not in all_proj
    assert snap["counts"]["projects_paused"] == 1
    assert snap["counts"]["projects_done"] == 1

    # include_paused=True includes paused-stream; status='done' filters to done-stream
    snap_paused = collect_overview(root, now=now, include_paused=True, project_registry=reg)
    names_paused = {
        p["name"] for p in snap_paused["projects"]["needs_look"] + snap_paused["projects"]["moving"]
    }
    assert "paused-stream" in names_paused and "done-stream" not in names_paused

    snap_done = collect_overview(root, now=now, status="done", project_registry=reg)
    names_done = {
        p["name"] for p in snap_done["projects"]["needs_look"] + snap_done["projects"]["moving"]
    }
    assert names_done == {"done-stream"}


# ---------------------------------------------------------------------------
# 4. Monitors health & strictly cache-only code_requests
# ---------------------------------------------------------------------------


def test_monitors_health_counts_and_cache_only_code_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "cfg"
    root.mkdir()
    now = time.time()
    now_ms = int(now * 1000)

    sid = "cccc00000001"
    _make_session(root, sid, user_ts=now - 300, mtime=now - 60)

    monitor_store.write_entry(
        root,
        sid,
        cwd=str(root),
        monitors=[
            {
                "id": "m_fail",
                "name": "Health check",
                "tool": "web_fetch",
                "every_ms": 60_000,
                "next_due_at": now_ms + 60_000,
                "failing": True,
                "consecutive_failures": 3,
                "last_error": "HTTP 502 Bad Gateway",
            },
            {
                "id": "m_blind",
                "name": "Slack watch",
                "tool": "mcp__slack",
                "every_ms": 60_000,
                "next_due_at": now_ms + 60_000,
                "blind": True,
                "blind_reason": "truncated output",
            },
            {
                "id": "m_defer",
                "name": "MCP watch",
                "tool": "mcp__linear",
                "every_ms": 60_000,
                "next_due_at": now_ms + 60_000,
                "unavailable_since": now_ms - 120_000,
            },
            {
                "id": "m_disabled",
                "name": "Old watch",
                "tool": "bash",
                "every_ms": 60_000,
                "next_due_at": None,
                "disabled": True,
                "disabled_reason": "5 consecutive failures",
            },
        ],
    )

    # Seed one owned PR (cached) and one mentioned PR (must be excluded).
    owned_ref = parse_any("https://github.com/acme/widget/pull/42")
    mentioned_ref = parse_any("https://github.com/acme/other/pull/99")
    assert owned_ref is not None and mentioned_ref is not None
    idx_dir = cr_ledger.index_dir(root)
    idx_dir.mkdir(parents=True, exist_ok=True)
    (idx_dir / f"{sid}.json").write_text(
        json.dumps(
            {
                "schema": cr_ledger.INDEX_SCHEMA,
                "session_id": sid,
                "updated_at": now,
                "rows": [
                    {
                        "key": owned_ref.key,
                        "relation": "opened",
                        "ref": owned_ref.to_payload(),
                        "last_at": now - 30,
                    },
                    {
                        "key": mentioned_ref.key,
                        "relation": "mentioned",
                        "ref": mentioned_ref.to_payload(),
                        "last_at": now - 10,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    fetch_cache.write_entry(
        root,
        {
            "schema": fetch_cache.ENTRY_SCHEMA,
            "key": owned_ref.key,
            "pieces": {"pr": {}},
            "summary": {"state": "open", "draft": False, "title": "Fix widget race"},
            "ci": {"status": "passing"},
            "fetched_at": now - 180,
            "stale": False,
        },
        ref=owned_ref,
    )

    # Prove ZERO network calls: blow up if service.show or httpx is ever touched.
    from local_operator.code_requests import service as cr_service

    monkeypatch.setattr(
        cr_service,
        "show",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("network fetch forbidden")),
    )

    snap = collect_overview(root, now=now, focus="code_requests")
    mon = snap["automation"]["monitors"][sid]
    assert mon["armed_count"] == 3
    assert mon["dormant_count"] == 1
    assert mon["failing_count"] == 2  # m_fail + m_disabled
    assert mon["blind_count"] == 1
    assert mon["deferred_count"] == 1
    assert "502" in mon["first_failure"]

    crs = snap["code_requests"]
    assert len(crs) == 1
    assert crs[0]["ref"] == "acme/widget#42"
    assert crs[0]["state"] == "open"
    assert crs[0]["ci"] == "passing"
    assert crs[0]["fetched_age_s"] == pytest.approx(180.0, abs=1.0)


def test_single_session_drill_down_keeps_open_todos_and_linked_projects(tmp_path: Path) -> None:
    root = tmp_path / "cfg"
    root.mkdir()
    now = time.time()
    sid = "dddd00000001"
    todo_items = [{"text": f"Task {i}", "status": "pending"} for i in range(18)]
    todo_items[0] = {"text": "Blocked item", "status": "blocked", "reason": "needs creds"}
    _make_session(
        root,
        sid,
        user_text="Build the release",
        assistant_text="Blocked on credentials.",
        user_ts=now - 60,
        todos=[{"name": "Release", "items": todo_items}],
        mtime=now - 30,
    )
    reg = ProjectRegistry(root)
    p_rel = reg.create_project(
        ProjectEdit(
            name="release-proj",
            title="Release Stream",
            status="qa",
            progress="Waiting on creds",
            milestones=[
                ProjectMilestone(name="Build", completed_at="2026-12-19"),
                ProjectMilestone(name="Ship", target_date="2026-12-20"),
            ],
        )
    )
    reg.link_session(p_rel.id, sid, role="work")

    snap = collect_overview(root, now=now, session=sid, project_registry=reg)
    detail = snap["session_detail"]
    assert detail is not None
    assert detail["session_id"] == sid
    assert detail["disposition"] == "stalled_idle"
    assert detail["todos"]["open"] == 17
    assert detail["todos"]["blocked"] == 1
    assert len(detail["todos"]["open_items"]) == 15  # capped at 15
    assert detail["todos"]["open_items"][0]["reason"] == "needs creds"
    assert len(detail["linked_projects"]) == 1
    assert detail["linked_projects"][0]["name"] == "release-proj"
    assert len(detail["linked_projects"][0]["milestones"]) == 2
