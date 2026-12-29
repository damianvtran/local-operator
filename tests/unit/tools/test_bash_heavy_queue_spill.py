"""Bash heavy-queue handoffs bound oversized commands via ``spill://``; small ones stay intact.

``_queue_as_job`` answers a heavy call waiting in the heavy-job line with the
"job N: QUEUED, not started yet" notice, which echoes the whole command. A
queued multi-KB heredoc used to be returned verbatim with no length bound and
no spill handle (a 10,349-char result with a ~9.6K-char command echo was
observed); these tests run the real ``bash`` tool and job manager to pin both
sides of the contract.
"""

from __future__ import annotations

import asyncio
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

import pytest

from local_operator import heavy_lease
from local_operator.harness.jobs import AsyncJobManager
from local_operator.harness.types import ToolContext, ToolResult
from local_operator.tools import builtin, spill
from local_operator.tools.registry import create_tools

if sys.platform == "win32":  # pragma: no cover
    pytest.skip("the heavy-job lease needs flock", allow_module_level=True)

SMALL = heavy_lease.SMALL_JOB_MB


class Host:
    """The memory the lane sees: free megabytes and each group's RSS."""

    def __init__(self) -> None:
        self.free: int | None = 64_000
        self.rss: dict[int, int] = {}


@pytest.fixture
def host(monkeypatch: pytest.MonkeyPatch) -> Host:
    fake = Host()
    monkeypatch.setattr(heavy_lease, "_free_memory_mb", lambda: fake.free)
    monkeypatch.setattr(heavy_lease, "_group_rss_mb", lambda pgid: fake.rss.get(pgid))
    return fake


@pytest.fixture
def lease_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, host: Host) -> Path:
    """Isolated config/spill store + a one-slot heavy line this test holds on purpose."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv(spill.SPILL_MAX_BYTES_ENV, raising=False)
    monkeypatch.setenv(heavy_lease.HEAVY_JOBS_SLOTS_ENV, "1")
    monkeypatch.setattr(builtin, "HEAVY_QUEUE_FOREGROUND_SECONDS", 0.2)
    directory = heavy_lease.lease_dir()
    directory.mkdir(parents=True)
    return directory


def _large(directory: Path, memory_mb: int | None = 4000) -> heavy_lease.Lease:
    lease = heavy_lease.try_acquire(directory, 1, command="pnpm build", memory_mb=memory_mb)
    assert lease is not None
    return lease


async def _until(check: Callable[[], object], timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.02)


def _text(result: ToolResult) -> str:
    return "\n".join(getattr(part, "text", "") for part in result.content)


async def _queued_handoff(
    lease_env: Path,
    tmp_path: Path,
    args: dict[str, Any],
    session_id: str,
) -> tuple[ToolResult, str, str]:
    """Run one heavy call behind a held slot, capture it, and leave nothing behind.

    Returns the queued result, the waiting ticket id, and the rendered holder
    description. The job manager is disposed while the job is still queued, so
    the command never runs, and the held lease is released before returning.
    """
    jobs = AsyncJobManager()
    context = ToolContext(cwd=str(tmp_path), session_id=session_id, jobs=jobs)
    held = _large(lease_env)
    try:
        result = await builtin.execute_bash("t", args, None, None, context)
        assert result.details is not None
        job = jobs.get(result.details["job_id"])
        assert job is not None and job.status == "running" and not job.output_tail
        await _until(lambda: len(heavy_lease.waiting_line(lease_env)) == 1)
        (waiting,) = heavy_lease.waiting_line(lease_env)
        holders_desc = heavy_lease.describe_holders(heavy_lease.read_holders(lease_env))
        return result, waiting.id, holders_desc
    finally:
        await jobs.dispose()  # still queued, so nothing is ever built
        held.release()
        await _until(lambda: not heavy_lease.read_holders(lease_env))
        await _until(lambda: os.listdir(lease_env / "queue") == [])


def _expected_notice(
    job_id: str,
    command: str,
    *,
    reason: str,
    place: str,
    holders_desc: str,
    limit_text: str,
    hint: str,
    ticket_id: str,
) -> str:
    """The exact pre-spill queued notice: small notices must stay byte-identical."""
    return (
        f"job {job_id}: QUEUED, not started yet. It is a heavy job ({reason}): {place}"
        f"behind {holders_desc}. It starts by itself when "
        "admitted, on the files as they are then, and its result auto-delivers. Do other "
        "work; do not run it again, unless this session is cut off or restarted before "
        "the result: then it may not have run. "
        f"jobs(op='cancel') withdraws it. {limit_text}Only for a production fix or incident, "
        f'`lop services heavy first {ticket_id} "<reason>"` puts it first in line.'
        f"{hint}\ncommand: {command}"
    )


def _heredoc_command(target_command_chars: int, marker: str) -> tuple[str, list[str]]:
    """A heavy-on-its-own shell command of roughly ``target_command_chars``.

    A heredoc body (the observed fleet shape) followed by ``pnpm build``, so the
    call classifies as heavy without a declared memory cap and earns the
    small-cap hint.
    """
    prologue = "cat > payload.py <<'PY'\n"
    epilogue = 'print("TAIL-COMMAND-MARKER")\nPY\npnpm build'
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
    second_mid = int(len(rows) * 0.55)
    rows[second_mid] = f"# HEREDOC-ROW-{second_mid + 1:05d} {marker}-B " + "R" * 24
    command = prologue + "\n".join(rows) + "\n" + epilogue
    return command, [prev_row, rows[mid], next_row]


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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "args, reason, hint",
    [
        pytest.param(
            {"command": "echo ran; exit 3", "memory_mb": 2048},
            "memory_mb=2048",
            "",
            id="declared-memory",
        ),
        pytest.param(
            {"command": "pnpm build", "background": True},
            "pnpm build",
            f"\nA command that needs at most {SMALL} MB can start sooner: "
            f"cancel this and pass memory_mb={SMALL} (enforced).",
            id="small-cap-hint",
        ),
    ],
)
async def test_small_queued_notice_is_byte_identical(
    lease_env: Path,
    tmp_path: Path,
    args: dict[str, Any],
    reason: str,
    hint: str,
) -> None:
    result, ticket_id, holders_desc = await _queued_handoff(
        lease_env, tmp_path, args, "small-queued"
    )
    assert result.is_error is False
    details = result.details or {}
    job_id = details.get("job_id")
    assert isinstance(job_id, str) and job_id
    assert details == {"job_id": job_id, "backgrounded": True, "heavy_job_queued": True}
    assert "spill" not in details
    expected = _expected_notice(
        job_id,
        args["command"],
        reason=reason,
        place="number 1 of 1 in line, ",
        holders_desc=holders_desc,
        limit_text="It gives up in 59m if not started. ",
        hint=hint,
        ticket_id=ticket_id,
    )
    assert _text(result) == expected
    assert result.text == expected


@pytest.mark.asyncio
async def test_oversized_queued_heredoc_spills_losslessly(
    lease_env: Path, tmp_path: Path
) -> None:
    marker = "MIDDLE-HEREDOC-MARKER-QUEUED"
    command, elided_rows = _heredoc_command(9_650, marker)
    assert 9_000 < len(command) < 10_500
    result, ticket_id, holders_desc = await _queued_handoff(
        lease_env, tmp_path, {"command": command}, "big-queued"
    )
    assert result.is_error is False
    details = result.details or {}
    job_id = details.get("job_id")
    assert isinstance(job_id, str) and job_id
    assert details["backgrounded"] is True
    assert details["heavy_job_queued"] is True
    assert set(details) == {"job_id", "backgrounded", "heavy_job_queued", "spill"}
    spill_detail = details["spill"]
    assert isinstance(spill_detail, dict) and spill_detail.get("handle")
    handle = spill_detail["handle"]
    assert isinstance(handle, str) and handle.startswith("spill://")

    # Inline result is bounded near TOOL_OUTPUT_LIMIT_CHARS (8192 clip + footer).
    assert len(result.text) <= builtin.TOOL_OUTPUT_LIMIT_CHARS + 1024
    assert handle in result.text
    # The notice identity survives inline: job id, heavy reason + place, the
    # small-cap hint, the `heavy first` route, and command head/tail.
    assert f"job {job_id}:" in result.text
    assert "QUEUED, not started yet." in result.text
    assert "It is a heavy job (pnpm build): number 1 of 1 in line, behind " in result.text
    assert holders_desc in result.text
    assert "jobs(op='cancel') withdraws it." in result.text
    assert "It gives up in 59m if not started." in result.text
    assert f'`lop services heavy first {ticket_id} "<reason>"`' in result.text
    assert f"A command that needs at most {SMALL} MB can start sooner" in result.text
    assert "command: cat > payload.py <<'PY'" in result.text
    assert "\nPY\npnpm build\n[Full output (" in result.text

    # Non-vacuous elision: distinctive middle-of-heredoc content is NOT inline.
    for row in elided_rows:
        assert row not in result.text, f"expected elided row to be absent inline: {row[:40]}"
    assert marker not in result.text

    # Store-level lossless recovery: the stored full text is the complete
    # pre-spill notice — exact wording plus the whole command byte-for-byte.
    store = spill.get_store()
    read_back = store.read_lines(handle, 1, None)
    assert read_back is not None
    stored_lines, total_lines = read_back
    assert total_lines == len(stored_lines) and total_lines > 100
    stored = "\n".join(stored_lines)
    expected_full = _expected_notice(
        job_id,
        command,
        reason="pnpm build",
        place="number 1 of 1 in line, ",
        holders_desc=holders_desc,
        limit_text="It gives up in 59m if not started. ",
        hint=(
            f"\nA command that needs at most {SMALL} MB can start sooner: "
            f"cancel this and pass memory_mb={SMALL} (enforced)."
        ),
        ticket_id=ticket_id,
    )
    assert stored == expected_full
    assert stored.endswith(f"\ncommand: {command}")
    assert len(stored) > len(result.text)
    assert len(stored.encode("utf-8")) == spill_detail["bytes"]

    # Real ``read`` tool paging reconstructs the stored body losslessly, and the
    # concrete read() call printed in the footer resolves to omitted content.
    reconstructed = await _reconstruct_via_read_tool(
        ToolContext(cwd=str(tmp_path), session_id="reader"), handle
    )
    assert reconstructed == stored
    assert f'read(path="{handle}", range="' in result.text
    footer_match = re.search(
        r'read\(path="(spill://[0-9a-f]{32})", range="(\d+-\d+)"\)', result.text
    )
    assert footer_match is not None, result.text[-500:]
    assert footer_match.group(1) == handle
    read_tool = {
        tool.name: tool
        for tool in create_tools(ToolContext(cwd=str(tmp_path), session_id="reader"))
    }["read"]
    expanded = await read_tool.execute(  # type: ignore[operator]
        "read-footer",
        {"path": footer_match.group(1), "range": footer_match.group(2)},
        None,
        None,
        ToolContext(cwd=str(tmp_path), session_id="reader"),
    )
    assert expanded.is_error is False
    first_elided, last_elided = (int(n) for n in footer_match.group(2).split("-"))
    expected_window = stored_lines[first_elided - 1 : last_elided]
    omitted = [line for line in expected_window if line not in result.text]
    assert omitted, "footer window must contain lines omitted from inline display"
    hidden_rows = [line for line in omitted if line.startswith("# HEREDOC-ROW-")]
    assert hidden_rows and hidden_rows[0] in expanded.text

    # No jobs, processes or tickets outlive the assertions.
    assert os.listdir(lease_env / "queue") == []
    assert not heavy_lease.read_holders(lease_env)
