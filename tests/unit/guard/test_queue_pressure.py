"""The native Guard queue read uses only bounded local evidence, never identities."""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path

import pytest

from local_operator import heavy_audit
from local_operator.guard import queue_pressure as queue
from local_operator.guard import surface
from local_operator.harness.types import ToolContext
from local_operator.tools import guard_tool


@pytest.fixture
def live(tmp_path: Path) -> Path:
    directory = tmp_path / "run" / "heavy-jobs"
    directory.mkdir(parents=True)
    return heavy_audit.audit_path(directory)


def _row(event: str, ts: object, **fields: object) -> bytes:
    return (json.dumps(dict(event=event, ts=ts, **fields)) + "\n").encode()


def test_rotations_count_distinct_attempts_and_half_open_peak(tmp_path: Path, live: Path) -> None:
    # Equal endpoints and waits are independent attempts, not one lost interval.
    # 10.3 - 0.2 also exposes binary float drift at the inclusive start.
    attempt = _row("timeout", 10.1, waited_s=3, pid=1)
    live.write_bytes(
        _row("release", 10.3, held_s=0.2, exit=0)
        + _row("timeout", 10.3, waited_s=7)
        + attempt
        + _row("release", 11, held_s=1, exit=1)
        + _row("release", 12, held_s=2, exit=None)
    )
    Path(f"{live}.1").write_bytes(
        _row("timeout", 10.1, pid=1, waited_s=3) + _row("timeout", 10.1, waited_s=3, pid=2)
    )
    Path(f"{live}.2").write_bytes(_row("release", 10.35, held_s=0.1, exit=0))
    Path(f"{live}.3").write_bytes(_row("timeout", 10, waited_s=1) + _row("take", 9, waited_s=8))
    Path(f"{live}.4").write_bytes(_row("timeout", 1, waited_s=999))
    assert queue.diagnose_queue(tmp_path) == queue.QueuePressure(
        "retained", "1970-01-01T00:00:09Z", "1970-01-01T00:00:12Z", 4, 3, 2
    )


def test_unavailable_is_not_zero_and_long_success_alone_is_not_pressure(
    tmp_path: Path, live: Path
) -> None:
    missing = queue.QueuePressure("unavailable")
    assert queue.diagnose_queue(tmp_path) == missing
    live.write_bytes(b"")
    assert queue.diagnose_queue(tmp_path) == missing
    live.write_bytes(b"broken\n[]\n")
    assert queue.diagnose_queue(tmp_path) == missing
    live.write_bytes(_row("release", 90000, held_s=86400, exit=0))
    report = queue.diagnose_queue(tmp_path)
    assert report.coverage == "retained" and report.timeout_count == 0
    assert report.median_waited_s is None and report.peak_timeouts_during_successful_hold == 0
    assert "split" not in report.render()
    live.write_bytes(_row("timeout", 1000, waited_s=0) + _row("release", 1100, held_s=300, exit=1))
    report = queue.diagnose_queue(tmp_path)
    assert report.timeout_count == 1 and report.median_waited_s == 0
    assert report.peak_timeouts_during_successful_hold is None
    assert "unknown" in report.render()


def test_invalid_and_unfinished_rows_cannot_supply_metrics(tmp_path: Path, live: Path) -> None:
    bad = [True, -1, None, "123", [], float("nan"), float("inf"), 1e300, 10**500]
    live.write_bytes(
        b"\xff\n"
        + b"[" * 2000
        + b"]" * 2000
        + b"\n"
        + _row("timeout", 60, waited_s=1.25)
        + _row("timeout", 80, waited_s=3.5)
        + _row("release", 91, held_s=90, exit=False)
        + _row("release", 92, held_s=90, exit="0")
        + b"".join(_row("timeout", value, waited_s=2) for value in bad)
        + b"".join(_row("release", 94, held_s=value, exit=0) for value in bad)
        + _row("timeout", 100, waited_s=30).rstrip()
    )
    report = queue.diagnose_queue(tmp_path)
    assert report == queue.QueuePressure(
        "partial", "1970-01-01T00:01:00Z", "1970-01-01T00:01:20Z", 2, 2.375, None
    )
    assert "partial" in report.render()


def test_bad_waits_do_not_hide_timeouts_or_bias_median(tmp_path: Path, live: Path) -> None:
    release = _row("release", 90, held_s=50, exit=0)
    live.write_bytes(release + _row("timeout", 60))
    result = queue.diagnose_queue(tmp_path)
    assert result.coverage == "partial" and result.timeout_count == 1
    assert result.peak_timeouts_during_successful_hold == 1
    assert result.median_waited_s is None and "Median wait unavailable" in result.render()
    bad = [True, -1, None, "123", [], float("nan"), float("inf"), 1e300, 10**500]
    live.write_bytes(
        release
        + _row("timeout", 61, waited_s=30)
        + b"".join(_row("timeout", 62, waited_s=value) for value in bad)
    )
    result = queue.diagnose_queue(tmp_path)
    assert result.coverage == "partial" and result.timeout_count == 1 + len(bad)
    assert result.median_waited_s is None


def test_complete_rows_past_rotation_target_and_clipped_probe(
    tmp_path: Path, live: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    line = _row("timeout", 120, waited_s=5)
    padded = b" " * heavy_audit.AUDIT_MAX_BYTES + line
    live.write_bytes(padded)
    assert queue.diagnose_queue(tmp_path).timeout_count == 1
    monkeypatch.setattr(queue, "MAX_ASKS_LOG_BYTES", len(line))
    live.write_bytes(line)
    assert queue.diagnose_queue(tmp_path).coverage == "retained"
    for extra in (b" ", _row("timeout", 121, waited_s=6)):
        live.write_bytes(line + extra)
        result = queue.diagnose_queue(tmp_path)
        assert result.coverage == "partial" and result.timeout_count == 1
    monkeypatch.setattr(queue, "MAX_ASKS_LOG_BYTES", len(line) - 1)
    assert queue.diagnose_queue(tmp_path).coverage == "unavailable"


@pytest.mark.parametrize("problem", ["gap", "hardlink", "symlink", "directory", "fifo"])
def test_unusable_generations_do_not_masquerade_as_full_history(
    tmp_path: Path, live: Path, problem: str
) -> None:
    live.write_bytes(_row("timeout", 100, waited_s=1))
    older = Path(f"{live}.1")
    if problem == "gap":
        Path(f"{live}.2").write_bytes(_row("take", 10, waited_s=3))
    elif problem == "hardlink":
        older.hardlink_to(live)
    elif problem == "symlink":
        other = tmp_path / "other"
        other.write_bytes(_row("timeout", 101, waited_s=80))
        older.symlink_to(other)
    elif problem == "directory":
        older.mkdir()
    else:
        os.mkfifo(older)
    report = queue.diagnose_queue(tmp_path)
    assert report.coverage == "partial" and report.timeout_count == 1


@pytest.mark.parametrize("component", ["run", "run/heavy-jobs"])
def test_refuses_symlink_parents(tmp_path: Path, live: Path, component: str) -> None:
    live.write_bytes(_row("timeout", 100, waited_s=1))
    root = tmp_path / "separate"
    link = root / component
    link.parent.mkdir(parents=True)
    link.symlink_to(tmp_path / component, target_is_directory=True)
    assert queue.diagnose_queue(root) == queue.QueuePressure("unavailable")


@pytest.mark.asyncio
@pytest.mark.parametrize("admin", [False, True])
async def test_native_action_is_read_only_offline_and_aggregate_only(
    tmp_path: Path, live: Path, monkeypatch: pytest.MonkeyPatch, admin: bool
) -> None:
    def offline(*args: object, **kwargs: object) -> None:
        pytest.fail("unexpected network access")

    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setattr(socket, "getaddrinfo", offline)
    monkeypatch.setattr(guard_tool, "_config_dir", lambda: tmp_path)
    monkeypatch.setattr(surface, "guard_available", lambda root: True)
    monkeypatch.setattr(
        surface, "guard_insights_tenants", lambda root: [("t", "T")] if admin else []
    )
    ctx = ToolContext(cwd=str(tmp_path))
    tool = guard_tool.build_guard_tool(ctx)
    assert tool is not None
    assert "diagnose_queue" in tool.parameters["properties"]["action"]["enum"]
    args = {"action": "diagnose_queue"}
    assert tool.call_approval_tier and tool.call_approval_tier(args) == "read"
    live.write_bytes(
        _row(
            "timeout",
            1000,
            waited_s=900.003,
            pid=678943,
            session="private-session",
            label="private-label",
            command="private-command",
            path="/private-path",
            prompt="private-prompt",
            holders=[754321],
        )
        + _row("release", 1100, held_s=200, exit=0)
    )
    before = live.read_bytes(), live.stat().st_mtime_ns, set(tmp_path.rglob("*"))
    result = await tool.execute("queue", args, None, None, ctx)
    assert not result.is_error
    assert result.details == {
        "action": "diagnose_queue",
        "coverage": "retained",
        "first_event_utc": "1970-01-01T00:16:40Z",
        "last_event_utc": "1970-01-01T00:18:20Z",
        "timeout_count": 1,
        "median_waited_s": 900.003,
        "peak_timeouts_during_successful_hold": 1,
    }
    text = "".join(getattr(part, "text", "") for part in result.content)
    for private in ("private-", "678943", "754321", str(tmp_path)):
        assert private not in text
    for fact in (
        "900.003",
        "overlap",
        "not time lost",
        "status",
        "split",
        "duplicate",
        "interrupt",
    ):
        assert fact in text
    assert (live.read_bytes(), live.stat().st_mtime_ns, set(tmp_path.rglob("*"))) == before

    # Availability can disappear after the tool was built. No fallback to an org endpoint.
    monkeypatch.setattr(surface, "guard_available", lambda root: False)
    assert guard_tool.build_guard_tool(ctx) is None
    assert (await tool.execute("gated", args, None, None, ctx)).is_error


@pytest.mark.asyncio
async def test_confined_or_filtered_calls_fail_before_config_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(guard_tool, "_config_dir", lambda: pytest.fail("host config accessed"))
    args = {"action": "diagnose_queue"}
    confined = ToolContext(cwd=str(tmp_path), confinement_root=str(tmp_path))
    denied = await guard_tool.execute_guard("confined", args, context=confined)
    assert denied.is_error and denied.details and denied.details["code"] == "guard_confined_session"
    for extra in ({"days": 7}, {"repo_path": "."}, {"team": "x"}, {"limit": None}, {"foo": 1}):
        assert (await guard_tool.execute_guard("invalid", {**args, **extra})).is_error
