"""Unit tests for the deferred read-only ``overview`` tool & renderer."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

import pytest

from local_operator.asks import store as ask_store
from local_operator.code_requests import cache as fetch_cache
from local_operator.code_requests import ledger as cr_ledger
from local_operator.code_requests.refs import parse_any
from local_operator.harness.types import ToolContext, ToolResult
from local_operator.monitors import store as monitor_store
from local_operator.monitors.readonly import monitor_call_verdict
from local_operator.notifications.store import NotificationStore
from local_operator.projects import ProjectEdit, ProjectMilestone, ProjectRegistry
from local_operator.session.attention import AttentionStore, conversation_identity
from local_operator.session.runtime import registry as runtime_registry
from local_operator.session.runtime.types import RUN_DIRNAME, SessionRecord
from local_operator.tools.builtin import TOOL_OUTPUT_LIMIT_CHARS
from local_operator.tools.overview_tool import (
    build_overview_tool,
    execute_overview,
    overview_available,
)
from local_operator.wakes import store as wake_store


async def _call_overview(tool_call_id: str, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    """Invoke ``execute_overview`` with all 5 positional args required by ``@_guard``."""
    return await execute_overview(tool_call_id, args, None, None, ctx)


def _text_of(res: Any) -> str:
    return "".join(getattr(part, "text", "") for part in res.content)


def _seed_plain_session(root: Path, sid: str, user_text: str, reply: str) -> None:
    sdir = root / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    now = time.time()
    rows = [
        {
            "id": "u1",
            "type": "message",
            "ts": now - 120,
            "payload": {"role": "user", "content": user_text},
        },
        {
            "id": "a1",
            "type": "message",
            "ts": now - 60,
            "payload": {"role": "assistant", "content": reply},
        },
    ]
    (sdir / "transcript.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )


def test_build_overview_tool_metadata_and_monitorability(tmp_path: Path) -> None:
    ctx = ToolContext(cwd=str(tmp_path))
    assert overview_available(ctx) is True
    tool = build_overview_tool(ctx)
    assert tool is not None
    assert tool.name == "overview"
    assert tool.approval_tier == "read"
    assert tool.concurrency == "shared"
    assert tool.interruptible is True
    # Strictly read-only, non-verb tool -> monitorable unattended.
    assert monitor_call_verdict(tool, {}) is None
    assert monitor_call_verdict(tool, {"focus": "needs"}) is None


@pytest.mark.asyncio
async def test_overview_parameter_validation_refuses_contradictory_combos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    ctx = ToolContext(cwd=str(tmp_path))

    # Unknown field rejected (extra='forbid')
    bad_extra = await _call_overview("t1", {"bogus": 1}, ctx)
    assert bad_extra.is_error

    # session combined with non-default focus / status / include_paused refused clearly
    bad_combo1 = await _call_overview("t2", {"session": "abc123", "focus": "projects"}, ctx)
    assert bad_combo1.is_error
    assert "cannot be combined" in _text_of(bad_combo1)

    bad_combo2 = await _call_overview("t3", {"session": "abc123", "status": "active"}, ctx)
    assert bad_combo2.is_error

    bad_combo3 = await _call_overview("t4", {"session": "abc123", "include_paused": True}, ctx)
    assert bad_combo3.is_error

    # status / include_paused with non-project focus refused
    bad_status = await _call_overview("t5", {"focus": "asks", "status": "active"}, ctx)
    assert bad_status.is_error
    assert "focus is 'all' or 'projects'" in _text_of(bad_status)

    bad_paused = await _call_overview("t6", {"focus": "automation", "include_paused": True}, ctx)
    assert bad_paused.is_error

    # Nonexistent session drill-down returns helpful error
    missing = await _call_overview("t7", {"session": "doesnotexist99"}, ctx)
    assert missing.is_error
    assert "not found" in _text_of(missing)


@pytest.mark.asyncio
async def test_default_overview_section_order_honesty_and_no_stale_for_wake_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    now = time.time()
    now_ms = int(now * 1000)
    old_stamp = now - 5 * 86400

    sid_wake = "aa0000000001"
    _seed_plain_session(tmp_path, sid_wake, "Monitor rollout", "Armed daily wake.")
    wake_store.write_entry(
        tmp_path,
        sid_wake,
        cwd=str(tmp_path),
        schedules=[{"id": "w1", "message": "Check rollout", "next_due_at": now_ms + 900_000}],
    )

    reg = ProjectRegistry(tmp_path)
    p = reg.create_project(
        ProjectEdit(
            name="very-long-project-key-never-truncated-2026",
            title="A Very Long Display Title That May Safely Ellipsize In Compact Rows",
            status="active",
            progress="Waiting on 72h soak window",
            milestones=[ProjectMilestone(name="M1", completed_at="2026-12-19")],
        )
    )
    reg.link_session(p.id, sid_wake, role="work")
    row_path = reg.projects_dir / f"{p.id}.json"
    data = json.loads(row_path.read_text(encoding="utf-8"))
    data["progress_updated_at"] = old_stamp
    data["created_at"] = old_stamp
    row_path.write_text(json.dumps(data), encoding="utf-8")
    reg.refresh()

    ctx = ToolContext(cwd=str(tmp_path), project_registry=reg)
    res = await _call_overview("t-all", {}, ctx)
    assert not res.is_error
    text = _text_of(res)

    # Fixed section order for focus="all"
    headings = [
        "## Overview —",
        "## Needs you now",
        "## In-flight projects",
        "## Sessions & recent requests",
        "## Automation",
        "## Next",
    ]
    positions = [text.index(h) for h in headings]
    assert positions == sorted(positions), f"headings out of order: {positions}"

    # Honesty boundaries & claim check present
    assert "local store only" in text
    assert "verify live with code_requests(op='show', ref=...)" in text
    assert "Team Bridge/Slack/email are not scanned here" in text
    assert "Claim check:" in text

    # Full project key & full session id preserved verbatim (never truncated!)
    assert "very-long-project-key-never-truncated-2026" in text
    assert sid_wake in text
    # Wake-armed project shows '1 wake' and is NEVER marked STALE
    proj_line = next(
        line for line in text.splitlines() if "very-long-project-key-never-truncated-2026" in line
    )
    assert "1 wake" in proj_line
    assert "STALE" not in proj_line

    # MAJOR-3: compact bounded receipt in ToolResult.details (no full snapshot dump)
    details = res.details or {}
    assert set(details.keys()) == {"focus", "session", "generated_at", "counts", "errors"}
    assert "overview" not in details
    assert isinstance(details["counts"], dict)
    assert len(json.dumps(details)) < 4096


@pytest.mark.asyncio
async def test_default_overview_stays_strictly_under_8kib_without_spill_on_large_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stress test: 60 live projects + 250 done projects + 25 sessions -> < 8 KiB, ZERO spill."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    now = time.time()
    reg = ProjectRegistry(tmp_path)
    reg.projects_dir.mkdir(parents=True, exist_ok=True)

    # Write 60 live projects + 250 done projects directly as fast JSON fixtures
    for i in range(60):
        pid = f"{i + 1:032x}"
        row = {
            "schema": 2,
            "id": pid,
            "name": f"live-project-stream-{i:03d}",
            "title": f"Live Workstream Number {i:03d} With Descriptive Title",
            "status": "active" if i % 2 == 0 else "validation",
            "progress": (
                f"2026-12-19: Detailed progress update number {i} covering rollout and checks."
            ),
            "progress_updated_at": now - (i * 600),
            "created_at": now - 86400,
            "updated_at": now - (i * 600),
            "sessions": [f"bb000000{i:04x}"] if i < 25 else [],
            "coordination_sessions": [],
            "milestones": [{"name": "M1", "completed_at": "2026-12-19"}],
        }
        (reg.projects_dir / f"{pid}.json").write_text(json.dumps(row), encoding="utf-8")

    for i in range(250):
        pid = f"{1000 + i:032x}"
        row = {
            "schema": 2,
            "id": pid,
            "name": f"done-project-{i:03d}",
            "status": "done",
            "progress": "Shipped",
            "progress_updated_at": now - 864000,
            "created_at": now - 864000,
            "updated_at": now - 864000,
            "sessions": [],
            "coordination_sessions": [],
        }
        (reg.projects_dir / f"{pid}.json").write_text(json.dumps(row), encoding="utf-8")

    for i in range(25):
        _seed_plain_session(
            tmp_path,
            f"bb000000{i:04x}",
            f"Work on live stream {i} with long user request text explaining the goal",
            f"Completed step {i} and verified output.",
        )

    reg.refresh()
    ctx = ToolContext(cwd=str(tmp_path), project_registry=reg)
    res = await _call_overview("t-stress", {}, ctx)
    assert not res.is_error
    text = _text_of(res)

    assert len(text) < 8000, f"default overview exceeded 8000 chars ({len(text)})"
    assert len(text) < TOOL_OUTPUT_LIMIT_CHARS
    assert "spill://" not in text
    assert not (res.details or {}).get("spill_id")
    assert len(json.dumps(res.details or {})) < 4096
    assert "overview" not in (res.details or {})
    assert "60 live" in text
    assert "250 done/archived hidden" in text
    assert "overview(focus='projects', limit=60)" in text


@pytest.mark.asyncio
async def test_all_focus_modes_and_session_detail_render_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    sid = "eeee00000001"
    _seed_plain_session(tmp_path, sid, "Check focus modes", "All green.")
    reg = ProjectRegistry(tmp_path)
    p = reg.create_project(ProjectEdit(name="focus-proj", status="qa", progress="Testing"))
    reg.link_session(p.id, sid, role="work")
    ctx = ToolContext(cwd=str(tmp_path), project_registry=reg)

    for focus in ("needs", "projects", "sessions", "asks", "automation", "code_requests"):
        res = await _call_overview(f"t-{focus}", {"focus": focus}, ctx)
        assert not res.is_error, f"focus={focus} failed: {_text_of(res)}"
        assert "## Overview —" in _text_of(res)

    detail = await _call_overview("t-sess", {"session": sid}, ctx)
    assert not detail.is_error
    dtext = _text_of(detail)
    assert "## Session overview —" in dtext
    assert sid in dtext
    assert "focus-proj" in dtext
    assert "Check focus modes" in dtext


@pytest.mark.asyncio
async def test_session_detail_renders_all_monitor_states_without_keyerror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BLOCKER-1: overview(session=...) renders armed, failing, blind, and disabled monitors."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    now_ms = int(time.time() * 1000)
    sid = "ff0000000001"
    _seed_plain_session(tmp_path, sid, "Watch services", "Monitors configured.")

    monitor_store.write_entry(
        tmp_path,
        sid,
        cwd=str(tmp_path),
        monitors=[
            {
                "id": "mon_armed",
                "name": "Deploy watch",
                "tool": "web_fetch",
                "every_ms": 60_000,
                "next_due_at": now_ms + 60_000,
                "checks": 2,
                "created_at": now_ms - 60_000,
            },
            {
                "id": "mon_fail",
                "name": "API health",
                "tool": "web_fetch",
                "every_ms": 60_000,
                "next_due_at": now_ms + 60_000,
                "failing": True,
                "consecutive_failures": 3,
                "last_error": "HTTP 502 Bad Gateway",
            },
            {
                "id": "mon_blind",
                "name": "Slack watch",
                "tool": "mcp__slack",
                "every_ms": 60_000,
                "next_due_at": now_ms + 60_000,
                "blind": True,
                "blind_reason": "truncated payload",
            },
            {
                "id": "mon_off",
                "name": "Retired watch",
                "tool": "bash",
                "every_ms": 60_000,
                "next_due_at": None,
                "disabled": True,
                "disabled_reason": "5 consecutive failures",
            },
        ],
    )

    ctx = ToolContext(cwd=str(tmp_path))
    res = await _call_overview("t-mon-detail", {"session": sid}, ctx)
    assert not res.is_error, _text_of(res)
    text = _text_of(res)
    assert "[mon_armed] Deploy watch (armed)" in text
    assert "[mon_fail] API health (failing)" in text
    assert "502" in text
    assert "[mon_blind] Slack watch (blind)" in text
    assert "truncated payload" in text
    assert "[mon_off] Retired watch (disabled)" in text
    assert "5 consecutive failures" in text


@pytest.mark.asyncio
async def test_default_overview_surfaces_high_priority_notices_ahead_of_normal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BLOCKER-2: default overview() shows all 3 high notices ahead of 25 normal notices."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    nstore = NotificationStore(tmp_path)
    for i in range(25):
        nstore.notify(
            f"33000000{i:04x}",
            title=f"Routine update {i:02d}",
            body_md="normal body",
            priority="normal",
        )
    for i in range(3):
        nstore.notify(
            f"44000000{i:04x}",
            title=f"CRITICAL alert {i}",
            body_md="immediate attention",
            priority="high",
        )

    ctx = ToolContext(cwd=str(tmp_path))
    res = await _call_overview("t-prio", {}, ctx)
    assert not res.is_error
    text = _text_of(res)
    for i in range(3):
        assert "NOTICE [high]" in text
        assert f"CRITICAL alert {i}" in text


@pytest.mark.asyncio
async def test_deleted_orphan_session_excluded_from_needs_and_sessions_sections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR-1: orphan session (exists=False) never contradicts Needs you now (0)."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    now_ms = int(time.time() * 1000)
    orphan_sid = "dead00000001"

    # Seed stale attention error + dormant monitor WITHOUT creating sessions/<orphan_sid>.
    att = AttentionStore(tmp_path / "attention.db")
    att.publish(
        conversation_identity(tmp_path / "sessions" / orphan_sid),
        token=str(uuid.uuid4()),
        anchor="e1",
        kind="error",
        reason="stale crash",
    )
    monitor_store.write_entry(
        tmp_path,
        orphan_sid,
        cwd=str(tmp_path),
        monitors=[
            {
                "id": "m1",
                "name": "Dormant",
                "tool": "bash",
                "every_ms": 60_000,
                "next_due_at": None,
                "disabled": True,
            }
        ],
        preserve={"stopped_at": now_ms - 60_000},
    )

    ctx = ToolContext(cwd=str(tmp_path))
    res_all = await _call_overview("t-orphan-all", {}, ctx)
    assert not res_all.is_error
    text_all = _text_of(res_all)
    assert "## Needs you now (0)" in text_all
    assert "### Needs attention / errored" not in text_all
    assert orphan_sid not in text_all.split("## Automation")[0]

    res_sess = await _call_overview("t-orphan-sess", {"focus": "sessions"}, ctx)
    assert not res_sess.is_error
    text_sess = _text_of(res_sess)
    assert "## Active & notable sessions (0)" in text_sess
    assert orphan_sid not in text_sess


@pytest.mark.asyncio
async def test_project_stale_idle_live_and_open_ask_badges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR-2: idle-live project renders STALE · 1 live; open-ask project never shows CLOSE?."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    now = time.time()
    now_ms = int(now * 1000)
    old_stamp = now - 5 * 86400

    sid_idle = "550000000001"
    sid_ask = "550000000002"
    _seed_plain_session(tmp_path, sid_idle, "Idle live work", "Waiting.")
    _seed_plain_session(tmp_path, sid_ask, "Ask work", "Need your call.")

    (tmp_path / RUN_DIRNAME).mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        runtime_registry,
        "scan",
        lambda _r, reap=True: [
            (
                SessionRecord(
                    pid=3001,
                    kind="tui",
                    session_id=sid_idle,
                    cwd=str(tmp_path),
                    model_label="m",
                    conversation_name="Idle Live",
                    started_at=now - 300,
                    heartbeat_at=now - 1,
                    control_port=0,
                    control_key="",
                    busy=False,
                ),
                "live",
            )
        ],
    )

    asks_dir = tmp_path / "asks"
    asks_dir.mkdir(parents=True, exist_ok=True)
    (asks_dir / f"{sid_ask}.json").write_text(
        json.dumps(
            {
                "schema": ask_store.INDEX_SCHEMA,
                "session_id": sid_ask,
                "updated_at": now_ms,
                "asks": [
                    {
                        "ask_id": "ask-proj-1",
                        "created_at": now_ms - 60_000,
                        "expires_at": now_ms + 3_600_000,
                        "timeout_s": 3600,
                        "urgent": False,
                        "status": ask_store.STATUS_OPEN,
                        "delivered": False,
                        "questions": [{"question": "Ship today?"}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    reg = ProjectRegistry(tmp_path)
    p_idle = reg.create_project(ProjectEdit(name="proj-idle-live", status="active", progress="Old"))
    reg.link_session(p_idle.id, sid_idle, role="work")
    p_ask = reg.create_project(
        ProjectEdit(name="proj-with-open-ask", status="active", progress="Asking")
    )
    reg.link_session(p_ask.id, sid_ask, role="work")
    # Backdate proj-idle-live so it trips stale_while_running
    row_path = reg.projects_dir / f"{p_idle.id}.json"
    data = json.loads(row_path.read_text(encoding="utf-8"))
    data["progress_updated_at"] = old_stamp
    data["created_at"] = old_stamp
    row_path.write_text(json.dumps(data), encoding="utf-8")
    reg.refresh()

    ctx = ToolContext(cwd=str(tmp_path), project_registry=reg)
    res = await _call_overview("t-drift-badges", {}, ctx)
    assert not res.is_error
    text = _text_of(res)

    idle_line = next(line for line in text.splitlines() if "proj-idle-live" in line)
    assert "STALE · 1 live" in idle_line
    assert "1 running" not in idle_line

    ask_line = next(line for line in text.splitlines() if "proj-with-open-ask" in line)
    assert "CLOSE?" not in ask_line


@pytest.mark.asyncio
async def test_session_row_pr_badge_picks_open_pr_over_older_merged_pr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR-4: rendered session PR badge displays active open PR #2 (+1), not merged PR #1."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    now = time.time()
    sid = "660000000001"
    _seed_plain_session(tmp_path, sid, "Ship PR #2", "Opening PR #2.")

    # Mark live so it renders prominently under Sessions & recent requests
    (tmp_path / RUN_DIRNAME).mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        runtime_registry,
        "scan",
        lambda _r, reap=True: [
            (
                SessionRecord(
                    pid=4001,
                    kind="tui",
                    session_id=sid,
                    cwd=str(tmp_path),
                    model_label="m",
                    conversation_name="PR Worker",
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

    pr1 = parse_any("https://github.com/acme/repo/pull/1")
    pr2 = parse_any("https://github.com/acme/repo/pull/2")
    assert pr1 is not None and pr2 is not None
    idx_dir = cr_ledger.index_dir(tmp_path)
    idx_dir.mkdir(parents=True, exist_ok=True)
    (idx_dir / f"{sid}.json").write_text(
        json.dumps(
            {
                "schema": cr_ledger.INDEX_SCHEMA,
                "session_id": sid,
                "updated_at": now,
                "rows": [
                    {
                        "key": pr1.key,
                        "relation": "opened",
                        "ref": pr1.to_payload(),
                        "last_at": now - 600,
                    },
                    {
                        "key": pr2.key,
                        "relation": "opened",
                        "ref": pr2.to_payload(),
                        "last_at": now - 10,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    fetch_cache.write_entry(
        tmp_path,
        {
            "schema": fetch_cache.ENTRY_SCHEMA,
            "key": pr1.key,
            "pieces": {"pr": {}},
            "summary": {"state": "merged", "draft": False, "title": "Old PR"},
            "fetched_at": now - 60,
            "stale": False,
        },
        ref=pr1,
    )
    fetch_cache.write_entry(
        tmp_path,
        {
            "schema": fetch_cache.ENTRY_SCHEMA,
            "key": pr2.key,
            "pieces": {"pr": {}},
            "summary": {"state": "open", "draft": False, "title": "New PR"},
            "fetched_at": now - 60,
            "stale": False,
        },
        ref=pr2,
    )

    ctx = ToolContext(cwd=str(tmp_path))
    res = await _call_overview("t-pr-badge", {}, ctx)
    assert not res.is_error
    text = _text_of(res)
    sess_line = next(
        line for line in text.splitlines() if f"({sid})" in line and "[running]" in line
    )
    assert "PR acme/repo#2 open" in sess_line
    assert "(+1)" in sess_line


@pytest.mark.asyncio
async def test_focus_needs_limit_50_session_notice_past_25_and_done_project_footer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR-5: focus='needs' honors limit>25 with no self-pointer; session= finds rank>25;
    status='done' overflow footer never says 'live projects'."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    now = time.time()
    nstore = NotificationStore(tmp_path)

    # Seed target session notice FIRST (oldest -> past rank 25 globally), then 30 newer notices.
    target_sid = "770000000001"
    _seed_plain_session(tmp_path, target_sid, "Old session", "Done.")
    nstore.notify(
        target_sid,
        title="Target session buried notice",
        body_md="Must still show in drill-down",
        priority="normal",
    )
    for i in range(30):
        nstore.notify(
            f"78000000{i:04x}",
            title=f"Global notice {i:02d}",
            body_md="recent item",
            priority="normal",
        )

    # Seed 25 done projects for status='done' footer test.
    reg = ProjectRegistry(tmp_path)
    reg.projects_dir.mkdir(parents=True, exist_ok=True)
    for i in range(25):
        pid = f"{5000 + i:032x}"
        (reg.projects_dir / f"{pid}.json").write_text(
            json.dumps(
                {
                    "schema": 2,
                    "id": pid,
                    "name": f"finished-proj-{i:02d}",
                    "status": "done",
                    "progress": "Shipped",
                    "progress_updated_at": now - 86400,
                    "created_at": now - 86400,
                    "updated_at": now - 86400,
                    "sessions": [],
                    "coordination_sessions": [],
                }
            ),
            encoding="utf-8",
        )
    reg.refresh()

    ctx = ToolContext(cwd=str(tmp_path), project_registry=reg)

    # 1. focus='needs', limit=50 shows all 31 notices with no self-pointer
    res_needs50 = await _call_overview("t-needs-50", {"focus": "needs", "limit": 50}, ctx)
    assert not res_needs50.is_error
    needs_text = _text_of(res_needs50)
    needs_section = needs_text.split("## Needs you now")[1].split("## Next")[0]
    assert needs_section.count("- NOTICE [") == 31
    assert "overview(focus='needs')" not in needs_section

    # 1b. focus='needs', limit=20 shows overflow hint without self-pointer
    res_needs20 = await _call_overview("t-needs-20", {"focus": "needs", "limit": 20}, ctx)
    assert not res_needs20.is_error
    needs20_section = _text_of(res_needs20).split("## Needs you now")[1].split("## Next")[0]
    assert "+11 more unread (raise limit up to 100)" in needs20_section
    assert "overview(focus='needs')" not in needs20_section

    # 2. session=target_sid finds its notice even though it sits past rank 25 globally
    res_detail = await _call_overview("t-sess-buried", {"session": target_sid}, ctx)
    assert not res_detail.is_error
    assert "Target session buried notice" in _text_of(res_detail)

    # 3. focus='all', status='done' footer never says 'live projects'
    res_done = await _call_overview("t-done-footer", {"focus": "all", "status": "done"}, ctx)
    assert not res_done.is_error
    done_text = _text_of(res_done)
    assert "more live projects" not in done_text
    assert "more done projects" in done_text
    assert "status='done'" in done_text


@pytest.mark.asyncio
async def test_heavy_needs_budget_stays_under_8kib_and_shows_overflow_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MINOR-2 & MINOR-4: simultaneous heavy asks/gates/wedged/errored/notices stays < 8 KiB
    without spilling, includes wedged in Attention header, and prints gate/wedged overflows."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    now = time.time()
    now_ms = int(now * 1000)

    # Seed 10 asks, 10 pending approval gates, 10 wedged sessions, 10 errored sessions, 15 notices.
    asks_dir = tmp_path / "asks"
    asks_dir.mkdir(parents=True, exist_ok=True)
    att = AttentionStore(tmp_path / "attention.db")
    nstore = NotificationStore(tmp_path)
    fake_runtimes: list[tuple[SessionRecord, str]] = []

    for i in range(10):
        sid_ask = f"81000000{i:04x}"
        _seed_plain_session(tmp_path, sid_ask, f"Ask session {i}", "Awaiting reply.")
        (asks_dir / f"{sid_ask}.json").write_text(
            json.dumps(
                {
                    "schema": ask_store.INDEX_SCHEMA,
                    "session_id": sid_ask,
                    "updated_at": now_ms,
                    "asks": [
                        {
                            "ask_id": f"ask-{i:02d}",
                            "created_at": now_ms - 60_000,
                            "expires_at": now_ms + 3_600_000,
                            "timeout_s": 3600,
                            "urgent": True,
                            "status": ask_store.STATUS_OPEN,
                            "delivered": False,
                            "questions": [
                                {
                                    "question": (
                                        f"Approve production deployment step {i} with detailed "
                                        "verification context for rollout?"
                                    )
                                }
                            ],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

        sid_gate = f"82000000{i:04x}"
        _seed_plain_session(tmp_path, sid_gate, f"Gate session {i}", "Waiting approval.")
        fake_runtimes.append(
            (
                SessionRecord(
                    pid=5100 + i,
                    kind="tui",
                    session_id=sid_gate,
                    cwd=str(tmp_path),
                    model_label="m",
                    conversation_name=f"Approval Worker {i}",
                    started_at=now - 300,
                    heartbeat_at=now - 2,
                    control_port=0,
                    control_key="",
                    busy=False,
                    pending="approval",
                ),
                "live",
            )
        )

        sid_wedged = f"83000000{i:04x}"
        _seed_plain_session(tmp_path, sid_wedged, f"Wedged session {i}", "Stuck.")
        fake_runtimes.append(
            (
                SessionRecord(
                    pid=5200 + i,
                    kind="tui",
                    session_id=sid_wedged,
                    cwd=str(tmp_path),
                    model_label="m",
                    conversation_name=f"Wedged Worker {i}",
                    started_at=now - 600,
                    heartbeat_at=now - 400,
                    control_port=0,
                    control_key="",
                    busy=True,
                ),
                "wedged",
            )
        )

        sid_err = f"84000000{i:04x}"
        _seed_plain_session(tmp_path, sid_err, f"Error session {i}", "Failed.")
        att.publish(
            conversation_identity(tmp_path / "sessions" / sid_err),
            token=str(uuid.uuid4()),
            anchor="a1",
            kind="error",
            reason=f"HTTP 503 upstream provider overloaded during batch job {i}",
        )

    for i in range(15):
        nstore.notify(
            f"85000000{i:04x}",
            title=f"Alert number {i:02d} requiring review",
            body_md=f"Detailed alert body explaining anomaly {i} in the worker pipeline.",
            priority="high" if i < 5 else "normal",
        )

    (tmp_path / RUN_DIRNAME).mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(runtime_registry, "scan", lambda _r, reap=True: fake_runtimes)

    reg = ProjectRegistry(tmp_path)
    reg.projects_dir.mkdir(parents=True, exist_ok=True)
    for i in range(30):
        pid = f"{7000 + i:032x}"
        (reg.projects_dir / f"{pid}.json").write_text(
            json.dumps(
                {
                    "schema": 2,
                    "id": pid,
                    "name": f"heavy-live-proj-{i:02d}",
                    "status": "active",
                    "progress": f"Workstream {i} actively running validation checks.",
                    "progress_updated_at": now - 600,
                    "created_at": now - 3600,
                    "updated_at": now - 600,
                    "sessions": [],
                    "coordination_sessions": [],
                }
            ),
            encoding="utf-8",
        )
    reg.refresh()

    ctx = ToolContext(cwd=str(tmp_path), project_registry=reg)
    res = await _call_overview("t-heavy-needs", {}, ctx)
    assert not res.is_error
    text = _text_of(res)

    assert len(text) <= TOOL_OUTPUT_LIMIT_CHARS, f"heavy needs overflowed: {len(text)} chars"
    assert "spill://" not in text
    assert not (res.details or {}).get("spill_id")
    # MINOR-2 checks: wedged in Attention header + overflow lines for approvals & wedged
    assert "10 wedged" in text
    assert "more pending gates" in text
    assert "more wedged" in text
