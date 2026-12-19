"""Unit tests for the deferred read-only ``overview`` tool & renderer."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.types import ToolContext
from local_operator.monitors.readonly import monitor_call_verdict
from local_operator.projects import ProjectEdit, ProjectMilestone, ProjectRegistry
from local_operator.tools.builtin import TOOL_OUTPUT_LIMIT_CHARS
from local_operator.tools.overview_tool import (
    build_overview_tool,
    execute_overview,
    overview_available,
)
from local_operator.wakes import store as wake_store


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
    bad_extra = await execute_overview("t1", {"bogus": 1}, context=ctx)
    assert bad_extra.is_error

    # session combined with non-default focus / status / include_paused refused clearly
    bad_combo1 = await execute_overview(
        "t2", {"session": "abc123", "focus": "projects"}, context=ctx
    )
    assert bad_combo1.is_error
    assert "cannot be combined" in _text_of(bad_combo1)

    bad_combo2 = await execute_overview(
        "t3", {"session": "abc123", "status": "active"}, context=ctx
    )
    assert bad_combo2.is_error

    bad_combo3 = await execute_overview(
        "t4", {"session": "abc123", "include_paused": True}, context=ctx
    )
    assert bad_combo3.is_error

    # status / include_paused with non-project focus refused
    bad_status = await execute_overview("t5", {"focus": "asks", "status": "active"}, context=ctx)
    assert bad_status.is_error
    assert "focus is 'all' or 'projects'" in _text_of(bad_status)

    bad_paused = await execute_overview(
        "t6", {"focus": "automation", "include_paused": True}, context=ctx
    )
    assert bad_paused.is_error

    # Nonexistent session drill-down returns helpful error
    missing = await execute_overview("t7", {"session": "doesnotexist99"}, context=ctx)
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
    res = await execute_overview("t-all", {}, context=ctx)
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

    # Details include structured snapshot
    assert isinstance((res.details or {}).get("overview"), dict)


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
    res = await execute_overview("t-stress", {}, context=ctx)
    assert not res.is_error
    text = _text_of(res)

    assert len(text) < 8000, f"default overview exceeded 8000 chars ({len(text)})"
    assert len(text) < TOOL_OUTPUT_LIMIT_CHARS
    assert "spill://" not in text
    assert not (res.details or {}).get("spill_id")
    assert "60 live" in text
    assert "250 done/archived hidden" in text
    assert "overview(focus='projects', limit=100)" in text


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
        res = await execute_overview(f"t-{focus}", {"focus": focus}, context=ctx)
        assert not res.is_error, f"focus={focus} failed: {_text_of(res)}"
        assert "## Overview —" in _text_of(res)

    detail = await execute_overview("t-sess", {"session": sid}, context=ctx)
    assert not detail.is_error
    dtext = _text_of(detail)
    assert "## Session overview —" in dtext
    assert sid in dtext
    assert "focus-proj" in dtext
    assert "Check focus modes" in dtext
