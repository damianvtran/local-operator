"""Bash detach handoffs bound oversized inline text via ``spill://`` and leave small ones intact.

``_detach_to_job`` backs ``background=True``, foreground auto-backgrounding, and
scoped service handoffs. A multi-KB heredoc command plus partial output used to be
returned verbatim with no length bound and no spill handle; these tests run the
real ``bash`` tool and job manager to pin both sides of that contract.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import sys
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.jobs import AsyncJobManager
from local_operator.harness.types import ToolContext, ToolResult
from local_operator.tools import builtin, spill
from local_operator.tools.registry import create_tools

_SMALL_BG_HEADLINE = (
    "started in the background. Use jobs(op='peek', job_id=..., "
    "since=<seq>) for new output and jobs(op='cancel') to stop it; "
    "its result auto-delivers when it finishes."
)
_SCOPED_BG_HEADLINE = (
    "scoped group stays open after shell exit. Check jobs(op='peek'); "
    "stop with jobs(op='cancel', job_id=<full id>) before timeout."
)
_EMPTY_PARTIAL = "--- stdout ---\n(empty)\n--- stderr ---\n(empty)"


@pytest.fixture(autouse=True)
def isolated_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep every spill write inside this test's tmp config dir."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv(spill.SPILL_MAX_BYTES_ENV, raising=False)
    return tmp_path


@contextlib.asynccontextmanager
async def _bash_session(tmp_path: Path, session_id: str):
    """Real bash tool + job manager with guaranteed job/process teardown."""
    manager = AsyncJobManager()
    ctx = ToolContext(cwd=str(tmp_path), session_id=session_id, jobs=manager)
    tool = builtin.build_bash_tool()
    try:
        yield manager, ctx, tool
    finally:
        for record in list(manager.list()):
            if record.status == "running":
                await manager.cancel(record.id)
        await manager.dispose()
        # Let pipe transports deliver child-exit EOF callbacks before the test ends.
        await asyncio.sleep(0.1)


def _expected_auto_headline(threshold: float) -> str:
    return (
        f"still running after {threshold:g}s; moved to background. "
        "Its result will auto-deliver when it finishes — do not sleep/poll "
        "or arm wakes; use jobs(op='peek') only if needed."
    )


def _heredoc_command(target_command_chars: int, marker: str) -> tuple[str, list[str]]:
    """Valid Python heredoc of roughly ``target_command_chars`` with distinctive rows."""
    prologue = "python3 -u - <<'PY'\n"
    epilogue = (
        "import time\n"
        "for i in range(90):\n"
        '    print(f"PARTIAL-OUT-{i:03d} " + "z" * 20)\n'
        'print("PARTIAL-START-MARKER")\n'
        "time.sleep(2)\n"
        "PY"
    )
    filler_budget = target_command_chars - len(prologue) - len(epilogue)
    rows: list[str] = []
    total = 0
    index = 0
    while total < filler_budget - 80:
        index += 1
        row = f"# HEREDOC-ROW-{index:05d} " + "q" * 50
        rows.append(row)
        total += len(row) + 1
    # Distinctive numbered rows deep in the command body (past the inline head
    # clip, before the inline tail clip) plus two neighbouring numbered rows.
    mid = len(rows) // 2
    rows[mid] = f"# HEREDOC-ROW-{mid + 1:05d} {marker} " + "Q" * 24
    prev_row = f"# HEREDOC-ROW-{mid:05d} " + "q" * 50
    next_row = f"# HEREDOC-ROW-{mid + 2:05d} " + "q" * 50
    second_mid = int(len(rows) * 0.62)
    rows[second_mid] = f"# HEREDOC-ROW-{second_mid + 1:05d} {marker}-B " + "R" * 24
    command = prologue + "\n".join(rows) + "\n" + epilogue
    return command, [prev_row, rows[mid], next_row]


def _expected_stdout_text() -> str:
    stdout = "".join(f"PARTIAL-OUT-{i:03d} " + "z" * 20 + "\n" for i in range(90))
    return stdout + "PARTIAL-START-MARKER\n"


async def _reconstruct_via_read_tool(context: ToolContext, handle: str) -> str:
    """Page the spill handle through the real ``read`` tool and rebuild its text."""
    read_tool = {tool.name: tool for tool in create_tools(context)}["read"]
    store = spill.get_store()
    meta = store.stat(handle)
    assert meta is not None
    total = meta.lines
    page_size = 50  # ~3 KiB per page, well below READ_OUTPUT_LIMIT_CHARS
    collected: list[str] = []
    for start in range(1, total + 1, page_size):
        end = min(start + page_size - 1, total)
        page = await read_tool.execute(  # type: ignore[operator]
            "read-spill", {"path": handle, "range": f"{start}-{end}"}, None, None, context
        )
        assert page.is_error is False, page.text
        lines = page.text.split("\n")
        header = lines[0]
        assert header.startswith(f"{handle} — lines {start}-") and header.endswith(
            f" of {total}"
        ), header
        assert builtin.BASH_TRUNCATION_MARKER.strip() not in page.text
        body = lines[1:]
        assert len(body) == end - start + 1
        for offset, raw in enumerate(body):
            num_str, sep, content = raw.partition("| ")
            assert sep == "| " and int(num_str) == start + offset, raw
            collected.append(content)
    return "\n".join(collected)


async def _assert_oversized_handoff(
    result: ToolResult,
    ctx: ToolContext,
    command: str,
    expected_headline: str,
    elided_rows: list[str],
    marker: str,
    *,
    extra_details: dict[str, Any] | None = None,
) -> str:
    assert result.is_error is False
    details = result.details or {}
    job_id = details.get("job_id")
    assert isinstance(job_id, str) and job_id
    assert details["backgrounded"] is True
    for key, value in (extra_details or {}).items():
        assert details.get(key) == value
    spill_detail = details.get("spill")
    assert isinstance(spill_detail, dict) and spill_detail.get("handle"), details
    handle = spill_detail["handle"]
    assert isinstance(handle, str) and handle.startswith("spill://")

    # Inline result is bounded near TOOL_OUTPUT_LIMIT_CHARS (8192 clip + footer),
    # and keeps the job id, headline, and command identity at the head.
    assert len(result.text) <= builtin.TOOL_OUTPUT_LIMIT_CHARS + 1024
    assert handle in result.text
    assert f"job {job_id}:" in result.text
    assert expected_headline in result.text
    assert "moved to background" in result.text or "stays open after shell exit" in result.text
    assert "command: python3 -u - <<'PY'" in result.text

    # Non-vacuous elision: distinctive middle-of-heredoc content is NOT inline.
    for row in elided_rows:
        assert row not in result.text, f"expected elided row to be absent inline: {row[:40]}"
    assert marker not in result.text

    # Store-level lossless recovery: the exact stored full text matches the
    # unbounded handoff string byte-for-byte (job line + headline + whole command
    # + closing delimiter + complete partial stdout/stderr summary).
    store = spill.get_store()
    read_back = store.read_lines(handle, 1, None)
    assert read_back is not None
    stored_lines, total_lines = read_back
    assert total_lines == len(stored_lines) and total_lines > 100
    stored = "\n".join(stored_lines)
    # The _PipeRedactor deferral window legitimately holds an unterminated/recent
    # stdout tail at the detach instant, so assert the partial section is stored
    # whole and unaltered rather than predicting how much drained before detach.
    expected_prefix = f"job {job_id}: {expected_headline}\ncommand: {command}\n"
    assert stored.startswith(expected_prefix)
    partial_section = stored[len(expected_prefix) :]
    suffix = "\n--- stderr ---\n(empty)"
    assert partial_section.startswith("--- stdout ---\n") and partial_section.endswith(suffix)
    s_out = partial_section[len("--- stdout ---\n") : -len(suffix)]
    if s_out == "(empty)":
        assert partial_section == _EMPTY_PARTIAL
    else:
        assert builtin._bash_output_summary(s_out, "") == partial_section
        assert _expected_stdout_text().startswith(s_out)
    assert "--- stderr ---\n(empty)" in result.text
    assert len(stored) > len(result.text)
    assert len(stored.encode("utf-8")) == spill_detail["bytes"]

    # Real ``read`` tool paging reconstructs the stored body losslessly, and the
    # concrete read() call printed in the footer resolves to omitted content.
    reconstructed = await _reconstruct_via_read_tool(ctx, handle)
    assert reconstructed == stored
    assert f"read(path=\"{handle}\", range=\"" in result.text
    footer_match = re.search(
        r'read\(path="(spill://[0-9a-f]{32})", range="(\d+-\d+)"\)', result.text
    )
    assert footer_match is not None, result.text[-500:]
    assert footer_match.group(1) == handle
    read_tool = {tool.name: tool for tool in create_tools(ctx)}["read"]
    expanded = await read_tool.execute(  # type: ignore[operator]
        "read-footer",
        {"path": footer_match.group(1), "range": footer_match.group(2)},
        None,
        None,
        ctx,
    )
    assert expanded.is_error is False
    first_elided, last_elided = (int(n) for n in footer_match.group(2).split("-"))
    expected_window = stored_lines[first_elided - 1 : last_elided]
    omitted = [line for line in expected_window if line not in result.text]
    assert omitted, "footer window must contain lines omitted from inline display"
    # The footer's suggested range itself is bounded to READ_OUTPUT_LIMIT_CHARS by
    # `read`, so verify its opening omitted rows are served verbatim (not every
    # line of a multi-page range fitting in one page).
    hidden_rows = [line for line in omitted if line.startswith("# HEREDOC-ROW-")]
    assert hidden_rows and hidden_rows[0] in expanded.text
    return stored


@pytest.mark.asyncio
async def test_small_explicit_background_handoff_is_byte_identical(tmp_path: Path) -> None:
    command = "sleep 2"
    async with _bash_session(tmp_path, "small-bg") as (manager, ctx, tool):
        result = await tool.execute(  # type: ignore[operator]
            "call-bg", {"command": command, "background": True}, None, None, ctx
        )
        job_id = (result.details or {}).get("job_id")
        assert isinstance(job_id, str) and job_id
        record = manager.get(job_id)
        assert record is not None and record.status == "running"
    assert result.is_error is False
    expected_text = f"job {job_id}: {_SMALL_BG_HEADLINE}\ncommand: {command}\n{_EMPTY_PARTIAL}"
    assert result.text == expected_text
    assert result.details == {"job_id": job_id, "backgrounded": True}
    assert "spill" not in (result.details or {})


@pytest.mark.asyncio
async def test_small_auto_background_handoff_is_byte_identical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    threshold = 0.15
    monkeypatch.setattr(builtin, "BASH_AUTO_BACKGROUND_SECONDS", threshold)
    command = "sleep 2"
    async with _bash_session(tmp_path, "small-autobg") as (manager, ctx, tool):
        result = await tool.execute(  # type: ignore[operator]
            "call-autobg", {"command": command}, None, None, ctx
        )
        job_id = (result.details or {}).get("job_id")
        assert isinstance(job_id, str) and job_id
        record = manager.get(job_id)
        assert record is not None and record.status == "running"
    assert result.is_error is False
    expected_text = (
        f"job {job_id}: {_expected_auto_headline(threshold)}\ncommand: {command}\n{_EMPTY_PARTIAL}"
    )
    assert result.text == expected_text
    assert result.details == {"job_id": job_id, "backgrounded": True}
    assert "spill" not in (result.details or {})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "target_command_chars,enforce_half",
    [
        (11_700, False),  # fleet failure size: ~11.7K heredoc + ~3.4K partial ≈ 15.3K total
        (19_500, True),   # ~23K unbounded handoff: inline is < half of unbounded
    ],
    ids=["fleet-15kb", "large-23kb"],
)
async def test_oversized_auto_background_heredoc_spills_losslessly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target_command_chars: int,
    enforce_half: bool,
) -> None:
    threshold = 0.3
    monkeypatch.setattr(builtin, "BASH_AUTO_BACKGROUND_SECONDS", threshold)
    marker = f"MIDDLE-HEREDOC-MARKER-{target_command_chars}"
    command, elided_rows = _heredoc_command(target_command_chars, marker)
    assert 11_000 < len(command) < 21_000

    async with _bash_session(tmp_path, f"big-{target_command_chars}") as (manager, ctx, tool):
        result = await tool.execute(  # type: ignore[operator]
            "call-big", {"command": command}, None, None, ctx
        )
        stored = await _assert_oversized_handoff(
            result,
            ctx,
            command,
            _expected_auto_headline(threshold),
            elided_rows,
            marker,
        )
        # Explicit ceiling from AC3 (< unbounded_len // 2) whenever the unbounded
        # text is >2x the 8 KiB inline budget; `enforce_half` marks the ~23K case.
        assert len(result.text) < len(stored)
        if enforce_half:
            assert len(result.text) < len(stored) // 2
        else:
            # Measured ratio on the 15.3K fleet-size reproduction with the
            # default 8 KiB `spill_truncate` limit is ~0.55 (~8,435 / ~15,232).
            assert len(result.text) < int(0.6 * len(stored))


@pytest.mark.skipif(
    os.name != "posix" or sys.platform not in {"darwin", "linux"},
    reason="scoped bash handoff needs native jobs on macOS/Linux",
)
@pytest.mark.asyncio
async def test_small_scoped_handoff_is_byte_identical(tmp_path: Path) -> None:
    """Scoped handoff runs the real Lease keeper on macOS/Linux (no stub needed)."""
    command = "sleep 2"
    async with _bash_session(tmp_path, "small-scoped") as (manager, ctx, tool):
        result = await tool.execute(  # type: ignore[operator]
            "call-scoped",
            {"command": command, "background": True, "scoped": True, "memory_mb": 0},
            None,
            None,
            ctx,
        )
        job_id = (result.details or {}).get("job_id")
        assert isinstance(job_id, str) and job_id
    assert result.is_error is False
    expected_text = f"job {job_id}: {_SCOPED_BG_HEADLINE}\ncommand: {command}\n{_EMPTY_PARTIAL}"
    assert result.text == expected_text
    assert result.details == {"job_id": job_id, "backgrounded": True, "scoped": True}
    assert "spill" not in (result.details or {})


@pytest.mark.skipif(
    os.name != "posix" or sys.platform not in {"darwin", "linux"},
    reason="scoped bash handoff needs native jobs on macOS/Linux",
)
@pytest.mark.asyncio
async def test_oversized_scoped_handoff_spills_and_preserves_scoped_detail(
    tmp_path: Path,
) -> None:
    marker = "MIDDLE-HEREDOC-MARKER-SCOPED"
    command, elided_rows = _heredoc_command(19_500, marker)
    async with _bash_session(tmp_path, "big-scoped") as (manager, ctx, tool):
        result = await tool.execute(  # type: ignore[operator]
            "call-big-scoped",
            {
                "command": command,
                "background": True,
                "scoped": True,
                "memory_mb": 0,
            },
            None,
            None,
            ctx,
        )
        stored = await _assert_oversized_handoff(
            result,
            ctx,
            command,
            _SCOPED_BG_HEADLINE,
            elided_rows,
            marker,
            extra_details={"scoped": True},
        )
        assert result.details is not None
        assert set(result.details) == {"job_id", "backgrounded", "scoped", "spill"}
        assert len(result.text) < len(stored) // 2
