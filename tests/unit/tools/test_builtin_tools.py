"""End-to-end tests for the builtin tools against a temp working directory.

Covers the review findings RT-27..RT-32 explicitly: subprocess lifecycle
(abort/timeout/pre-abort), the ToolResult invariant sweep, pydantic
ValidationError containment, truncation shape, unexpected-exception safety,
and range-beyond-EOF.
"""

from __future__ import annotations

import asyncio
import base64
import io
import os
import random
import re
import shlex
import shutil
import struct
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image
from rich.cells import cell_len

from local_operator import imaging, procstate
from local_operator.harness.replay_bound import (
    READ_REPLAY_BOUND_CHARS,
    REPLAY_RESULT_HEADROOM_CHARS,
    bound_replay_payloads,
)
from local_operator.harness.types import (
    FAULT_KEY,
    AbortSignal,
    AgentTool,
    ImageContent,
    Message,
    TextContent,
    ToolContext,
    ToolResult,
)
from local_operator.scratchpad import (
    SCRATCHPAD_ELSEWHERE,
    SCRATCHPAD_ELSEWHERE_ARTEFACT_SHORT,
    SCRATCHPAD_ELSEWHERE_SHORT,
    SCRATCHPAD_MAX_WRITE_BYTES,
    SCRATCHPAD_PATH_ENV,
)
from local_operator.tools import builtin
from local_operator.tools.registry import create_tools


@pytest.fixture
def context(tmp_path: Path) -> ToolContext:
    return ToolContext(cwd=str(tmp_path), session_id="unit-test")


@pytest.fixture(autouse=True)
def _clean_todo_store():
    """The todo store is MODULE state keyed by session id, so a list left behind
    here is visible to every later test in the process — including a session
    test whose turn the continuation guardrail would then refuse to end."""
    yield
    builtin.TODO_STORE.pop("unit-test", None)


@pytest.fixture
def tools(context: ToolContext) -> dict[str, AgentTool]:
    return {tool.name: tool for tool in create_tools(context)}


async def _call(
    tools: dict[str, AgentTool], name: str, args: dict[str, Any], context: ToolContext
) -> ToolResult:
    tool = tools[name]
    return await tool.execute("call-1", args, None, None, context)  # type: ignore[operator]


class RecordingApproval:
    """Records every approval request; configurable grant/deny."""

    def __init__(self, approve: bool = True) -> None:
        self.approve = approve
        self.requests: list[tuple[str, str]] = []

    async def __call__(self, tier: str, description: str) -> bool:
        self.requests.append((tier, description))
        return self.approve


class _RecordingContext(ToolContext):
    """ToolContext with the approval recorder DECLARED so tests can read it back."""

    recorder: RecordingApproval


def _context_with_approval(tmp_path: Path, approve: bool = True) -> _RecordingContext:
    approval = RecordingApproval(approve)
    return _RecordingContext(
        cwd=str(tmp_path),
        session_id="unit-test",
        request_approval=approval,
        recorder=approval,
    )


# ---------------------------------------------------------------------------
# bash
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bash_echo_and_streams(tools, context) -> None:
    result = await _call(tools, "bash", {"command": "echo hello && echo bad 1>&2"}, context)
    assert result.is_error is False
    assert "hello" in result.text
    assert "bad" in result.text
    assert "exit code: 0" in result.text


#: BSD sed's real stderr for GNU's ``sed -i 's/a/b/' f``, captured on macOS:
#: the quoted script carries sed's appended newline, so it spans two lines.
_BSD_SED_STDERR = 'sed: 1: "f\n": invalid command code f\n'


_GNU_SED = "sed -i 's/a/b/' f"


@pytest.mark.parametrize(
    ("platform", "command", "stderr", "expected"),
    [
        ("darwin", _GNU_SED, _BSD_SED_STDERR, builtin.BSD_SED_INPLACE_HINT),
        (
            "darwin",
            _GNU_SED,
            'sed: 1: "x\n": extra characters at the end of x command\n',
            builtin.BSD_SED_INPLACE_HINT,
        ),
        ("darwin", _GNU_SED, 'sed: 1: "f": invalid command code f\n', builtin.BSD_SED_INPLACE_HINT),
        ("darwin", "sed -Ei 's/a/b/' f", _BSD_SED_STDERR, builtin.BSD_SED_INPLACE_HINT),
        # GNU sed words it differently; Linux never gets BSD advice.
        ("darwin", _GNU_SED, "sed: -e expression #1, char 1: unknown command: `f'\n", None),
        ("darwin", _GNU_SED, "grep: invalid command code\n", None),
        ("darwin", _GNU_SED, "", None),
        ("linux", _GNU_SED, _BSD_SED_STDERR, None),
        # The same BSD complaint without a GNU-form -i is a different mistake
        # (round 1, m2): no -i at all, an empty suffix, or an attached suffix.
        ("darwin", "echo a | sed 'foo'", 'sed: 1: "foo\n": invalid command code f\n', None),
        ("darwin", "sed -i '' 's/a' f", 'sed: 1: "s/a\n": unterminated substitute pattern\n', None),
        (
            "darwin",
            "sed -i.bak 's/a' f",
            'sed: 1: "s/a\n": unterminated substitute pattern\n',
            None,
        ),
        (
            "darwin",
            "sed 's/a' f; grep -i x y",
            'sed: 1: "s/a\n": unterminated substitute pattern\n',
            None,
        ),
        # A ` -i ` inside the script text is not a flag: BSD getopt stops at
        # the first operand (round 2, n1).
        (
            "darwin",
            "sed 's/a -i b' f",
            'sed: 1: "s/a -i b\n": unterminated substitute pattern\n',
            None,
        ),
        (
            "darwin",
            "sed -e 's/a -i b' f",
            'sed: 1: "s/a -i b\n": unterminated substitute pattern\n',
            None,
        ),
        # `-i` here is `-e`'s script, so BSD complains about the script `-`,
        # not about in-place (round 3, M1).
        ("darwin", "sed -e -i f", 'sed: 1: "-i\n": invalid command code -\n', None),
        # Flags around `-i` that must keep hinting under the M1 lookahead.
        ("darwin", "sed -E -i 's/a/b/' f", _BSD_SED_STDERR, builtin.BSD_SED_INPLACE_HINT),
        ("darwin", "sed -n -e p -i f", _BSD_SED_STDERR, builtin.BSD_SED_INPLACE_HINT),
        ("darwin", "sed -f s.sed -i f", _BSD_SED_STDERR, builtin.BSD_SED_INPLACE_HINT),
        # Past the length cap the hint is skipped rather than risk the loop.
        ("darwin", _GNU_SED + " " * builtin._SED_HINT_MAX_COMMAND, _BSD_SED_STDERR, None),
    ],
)
def test_bsd_sed_hint_matches_only_bsd_sed_on_darwin(
    monkeypatch, platform, command, stderr, expected
) -> None:
    monkeypatch.setattr(builtin.sys, "platform", platform)
    assert builtin._bsd_sed_hint(command, stderr) == expected


@pytest.mark.parametrize(
    "command",
    [
        # Round 3 (M1): overlapping option branches made these 2^n -- >1 s,
        # >20 s and >100 s respectively -- synchronously on the event loop.
        "sed" + " -e" * 30 + " x",
        "sed" + " -e -n" * 24 + " x",
        "sed" + " -e" * 3333,
        "sed" + " -e -n" * 1600 + " x",
    ],
    ids=["e-x30", "e-n-x24", "e-10KB", "e-n-x1600"],
)
def test_gnu_sed_inplace_regex_is_linear_on_option_runs(monkeypatch, command) -> None:
    # The regex itself, not via _bsd_sed_hint: the hint's length cap would
    # short-circuit the 10 KB rows and hide a regressed regex.
    started = time.perf_counter()
    matched = builtin._GNU_SED_INPLACE_CMD_RE.search(command)
    elapsed = time.perf_counter() - started
    assert matched is None
    assert elapsed < 0.05, f"{elapsed * 1000:.1f} ms on a {len(command)}-char command"
    monkeypatch.setattr(builtin.sys, "platform", "darwin")
    started = time.perf_counter()
    hint = builtin._bsd_sed_hint(command, 'sed: 1: "-e\n": invalid command code -\n')
    assert hint is None
    assert time.perf_counter() - started < 0.05


@pytest.mark.skipif(sys.platform != "darwin", reason="needs the real BSD sed")
@pytest.mark.parametrize(
    "name",
    # One file per distinct BSD message: BSD parses FILE as the script, so its
    # first character picks the complaint (round 1, m1).
    [
        "f",
        "x.py",
        "src/main.py",
        "app.py",
        "config.py",
        "index.ts",
        "tests/x.py",
        "yarn.lock",
        "README.md",
        "./x.py",
        "lib/a.py",
        "requirements.txt",
        ":x.py",
    ],
)
def test_bsd_sed_hint_matches_real_failures_for_every_first_letter(tmp_path, name) -> None:
    target = tmp_path / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("a\n")
    command = f"sed -i 's/a/b/' {name}"
    ran = subprocess.run(
        ["/bin/sh", "-c", command], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert ran.returncode != 0, ran
    assert builtin._bsd_sed_hint(command, ran.stderr) == builtin.BSD_SED_INPLACE_HINT, ran.stderr


@pytest.mark.skipif(sys.platform != "darwin", reason="needs the real BSD sed")
@pytest.mark.parametrize(
    ("command", "expected"),
    [
        # GNU-form spellings the first prefix missed (round 2, m2): the shell
        # drops `''`/`""`, so `-i''` reaches sed as a bare `-i`; a path-qualified
        # sed; a sed inside a nested shell's quoted script; `-i` after `-e SCRIPT`.
        ("sed -i'' 's/a/b/' f", builtin.BSD_SED_INPLACE_HINT),
        ("sed -i\"\" 's/a/b/' f", builtin.BSD_SED_INPLACE_HINT),
        ("/usr/bin/sed -i 's/a/b/' f", builtin.BSD_SED_INPLACE_HINT),
        ("bash -c \"sed -i 's/a/b/' f\"", builtin.BSD_SED_INPLACE_HINT),
        ("sed -e 's/a/b/' -i f", builtin.BSD_SED_INPLACE_HINT),
        # ` -i ` only inside the script text: a bad script, not GNU's -i (n1).
        ("sed 's/a -i b' f", None),
        ("sed -i '' 's/a -i b' f", None),
    ],
)
def test_bsd_sed_hint_on_real_sed_spellings(tmp_path, command, expected) -> None:
    (tmp_path / "f").write_text("a\n")
    ran = subprocess.run(
        ["/bin/sh", "-c", command],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        stdin=subprocess.DEVNULL,
    )
    assert ran.returncode != 0, ran
    assert builtin._bsd_sed_hint(command, ran.stderr) == expected, ran.stderr


@pytest.mark.skipif(sys.platform != "darwin", reason="the hint is Darwin-only by design")
@pytest.mark.asyncio
async def test_bash_result_carries_the_bsd_sed_hint_once(tools, context, tmp_path) -> None:
    # The REAL failure, not a fabricated stderr: the fabricated one-line form
    # once passed while macOS's two-line rendering never matched.
    (tmp_path / "f").write_text("a\n")
    command = "echo out; sed -i 's/a/b/' f"
    result = await _call(tools, "bash", {"command": command}, context)
    assert "invalid command code f" in result.text
    assert result.text.count(builtin.BSD_SED_INPLACE_HINT) == 1
    # Its own line under the exit code; both stream bodies untouched.
    assert result.text.splitlines()[1] == builtin.BSD_SED_INPLACE_HINT
    assert "--- stdout ---\nout\n" in result.text
    assert f"--- stderr ---\n{_BSD_SED_STDERR}" in result.text


@pytest.mark.asyncio
async def test_bash_result_without_sed_failure_has_no_hint(tools, context) -> None:
    result = await _call(tools, "bash", {"command": "echo 'sed: fine' >&2; exit 1"}, context)
    assert builtin.BSD_SED_INPLACE_HINT not in result.text


@pytest.mark.asyncio
async def test_bash_nonzero_exit_reported(tools, context) -> None:
    result = await _call(tools, "bash", {"command": "exit 3"}, context)
    assert "exit code: 3" in result.text


@pytest.mark.asyncio
async def test_bash_non_interactive_env_applied(tools, context) -> None:
    result = await _call(tools, "bash", {"command": 'echo "$CI:$NO_COLOR:$TERM"'}, context)
    assert "1:1:dumb" in result.text


@pytest.mark.asyncio
async def test_bash_timeout_kills_and_marks(tools, context) -> None:
    result = await _call(tools, "bash", {"command": "sleep 5", "timeout": 0.2}, context)
    assert "TIMEOUT" in result.text
    assert result.is_error is False


@pytest.mark.asyncio
async def test_bash_background_returns_a_job_id_without_waiting(tmp_path) -> None:
    """`background=True` hands the command to a job instead of blocking a turn.

    The command sleeps far longer than this call may take, so returning fast
    is only possible if it really was detached rather than awaited.
    """
    from local_operator.harness.jobs import AsyncJobManager

    manager = AsyncJobManager()
    ctx = ToolContext(cwd=str(tmp_path), session_id="bgbash", jobs=manager)
    tool = builtin.build_bash_tool()
    loop = asyncio.get_running_loop()
    started = loop.time()
    result = await tool.execute(  # type: ignore[operator]
        "c1",
        {"command": "echo starting; sleep 30", "background": True, "timeout": 120},
        None,
        None,
        ctx,
    )
    elapsed = loop.time() - started
    assert result.is_error is False
    assert elapsed < 5.0, f"background bash blocked for {elapsed:.1f}s"
    details = result.details or {}
    job_id = str(details["job_id"])
    assert details["backgrounded"] is True

    # Output reaches the peek buffer while the command is still running.
    deadline = loop.time() + 10
    seen = ""
    while loop.time() < deadline:
        window = manager.read_output(job_id)
        assert window is not None
        seen = window[0]
        if "starting" in seen:
            break
        await asyncio.sleep(0.05)
    assert "starting" in seen
    running = manager.get(job_id)
    assert running is not None and running.status == "running"

    await manager.cancel(job_id)
    await manager.dispose()


@pytest.mark.asyncio
async def test_bash_background_cancelled_before_start_kills_the_process_group(tmp_path) -> None:
    """Cancel with ZERO intervening awaits must still kill the child.

    `register` only schedules the runner, so a cancel in the same event-loop
    turn never enters `_detached` and never reaches its cleanup — the process
    was spawned before `register` and would survive, reparented to init. The
    existing process-group test misses this because it sleeps before
    cancelling, which lets the runner start.
    """
    from local_operator.harness.jobs import AsyncJobManager

    manager = AsyncJobManager()
    ctx = ToolContext(cwd=str(tmp_path), session_id="bgleak", jobs=manager)
    tool = builtin.build_bash_tool()
    marker = f"sleep {random.randint(700, 899)}"
    result = await tool.execute(  # type: ignore[operator]
        "c1", {"command": marker, "background": True, "timeout": 900}, None, None, ctx
    )
    job_id = str((result.details or {})["job_id"])

    def _alive() -> int:
        found = subprocess.run(["pgrep", "-f", marker], capture_output=True, text=True)
        return len([pid for pid in found.stdout.split() if pid])

    assert _alive() >= 1, "precondition: the command should be running"
    await manager.cancel(job_id)  # no awaits in between
    await asyncio.sleep(1.0)
    assert _alive() == 0, "process survived a cancel that landed before the runner started"
    await manager.dispose()


@pytest.mark.asyncio
async def test_bash_background_survives_dispose_without_leaking(tmp_path) -> None:
    """Session teardown right after backgrounding must not orphan the child."""
    from local_operator.harness.jobs import AsyncJobManager

    manager = AsyncJobManager()
    ctx = ToolContext(cwd=str(tmp_path), session_id="bgdisp", jobs=manager)
    tool = builtin.build_bash_tool()
    marker = f"sleep {random.randint(900, 1099)}"
    await tool.execute(  # type: ignore[operator]
        "c1", {"command": marker, "background": True, "timeout": 1200}, None, None, ctx
    )
    await manager.dispose()  # no awaits in between
    await asyncio.sleep(1.0)
    found = subprocess.run(["pgrep", "-f", marker], capture_output=True, text=True)
    assert [pid for pid in found.stdout.split() if pid] == [], "dispose orphaned the child"


@pytest.mark.asyncio
async def test_bash_background_without_a_job_manager_is_refused(tools, context) -> None:
    """Refused, not silently run in the foreground: a caller that asked not to
    block must never be handed a call that blocks for the whole timeout."""
    result = await _call(tools, "bash", {"command": "echo hi", "background": True}, context)
    assert result.is_error is True
    assert "job manager" in result.text


@pytest.mark.asyncio
async def test_bash_timeout_rejects_zero_and_huge(tools, context) -> None:
    zero = await _call(tools, "bash", {"command": "echo hi", "timeout": 0}, context)
    assert zero.is_error is True
    assert "invalid arguments" in zero.text
    huge = await _call(tools, "bash", {"command": "echo hi", "timeout": 99999}, context)
    assert huge.is_error is True
    assert "invalid arguments" in huge.text


@pytest.mark.asyncio
async def test_bash_timeout_kills_descendants_and_keeps_partial_output(tools, context) -> None:
    # RT-27: the timeout must kill the whole process group (the background
    # child included) and still return the output produced before the kill.
    marker = context.cwd + "/timeout-child.pid"
    cmd = f"(sleep 30 & echo $! > {marker}; echo started; sleep 30) & wait"
    result = await _call(tools, "bash", {"command": cmd, "timeout": 0.6}, context)
    assert "TIMEOUT" in result.text
    assert "started" in result.text  # partial output preserved

    # The descendant must be gone: its pid must not be alive anymore.
    await asyncio.sleep(0.1)
    pid = int(Path(marker).read_text().strip())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@pytest.mark.asyncio
async def test_bash_abort_kills_process_group(tools, context) -> None:
    # RT-27: a mid-run abort kills the session group, descendants included.
    marker = context.cwd + "/abort-child.pid"
    cmd = f"sleep 30 & echo $! > {marker}; sleep 30"
    signal = AbortSignal()

    async def abort_soon() -> None:
        await asyncio.sleep(0.5)
        signal.abort("stop")

    abort_task = asyncio.create_task(abort_soon())
    result = await tools["bash"].execute("c", {"command": cmd}, signal, None, context)
    await abort_task

    assert result.is_error is True
    assert "aborted" in result.text and "stop" in result.text
    # The abort receipt is MARKED, and that marker is what the frontends route
    # on (dim ⊘, not a red failure) and what keeps the ledger's
    # execution-fault rate clean of the user's own stop. Unmarked, the same
    # turn reads as a tool failure on every surface that does not parse text.
    assert (result.details or {}).get(FAULT_KEY) == "aborted"

    await asyncio.sleep(0.1)
    pid = int(Path(marker).read_text().strip())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@pytest.mark.asyncio
async def test_bash_pre_aborted_signal_spawns_no_child(tools, context) -> None:
    # RT-27/RT-01: an already-aborted signal returns immediately and leaves
    # no child process behind.
    signal = AbortSignal()
    signal.abort("early")
    marker = context.cwd + "/should-not-exist.pid"
    cmd = f"sleep 30 & echo $! > {marker}; sleep 30"
    result = await tools["bash"].execute("c", {"command": cmd}, signal, None, context)
    assert result.is_error is True
    assert "aborted" in result.text
    assert not Path(marker).exists()  # the command never ran
    # Pre-aborted and mid-run aborts are the same class: one spelling for the
    # ledger and both frontends, whichever arm produced the receipt.
    assert (result.details or {}).get(FAULT_KEY) == "aborted"


@pytest.mark.asyncio
async def test_bash_streams_updates_while_running(tools, context) -> None:
    # RT-19: accumulated output reaches on_update while the command runs.
    updates: list[str] = []

    def on_update(update) -> None:
        from local_operator.harness.types import TextContent

        updates.append("".join(b.text for b in update.content if isinstance(b, TextContent)))

    cmd = "echo part-one; sleep 0.7; echo part-two; sleep 0.7"
    result = await tools["bash"].execute("c", {"command": cmd}, None, on_update, context)
    assert result.is_error is False
    assert updates, "expected at least one tool_execution_update payload"
    assert any("part-one" in u for u in updates)


@pytest.mark.asyncio
async def test_bash_live_view_says_a_terraform_plan_is_held(tools, context) -> None:
    # PR #3756 round 2 (R2-1 (c)): a plan held whole for the sensitive-value
    # check kept the card at "no output yet"; it now says why, live only.
    script = (
        "import sys, time\n"
        'sys.stdout.write(\'before\\n{\\n  "format_version": "1.2",\\n'
        '  "terraform_version": "1.9.5",\\n  "resource_changes": [\\n\')\n'
        "sys.stdout.flush(); time.sleep(1.2)\n"
        "sys.stdout.write('  ],\\n  \"planned_values\": {}\\n}\\nafter\\n')\n"
    )
    script_path = Path(context.cwd) / "plan.py"
    script_path.write_text(script)
    updates: list[str] = []

    def on_update(update) -> None:
        from local_operator.harness.types import TextContent

        updates.append("".join(b.text for b in update.content if isinstance(b, TextContent)))

    cmd = f"python3 {script_path}"
    result = await tools["bash"].execute("c", {"command": cmd}, None, on_update, context)
    assert result.is_error is False
    assert any(builtin._LIVE_HELD_TEXT in u for u in updates)
    assert builtin._LIVE_HELD_TEXT not in result.text
    assert '"resource_changes"' in result.text and "after" in result.text


@pytest.mark.asyncio
async def test_bash_large_output_truncated(tools, context) -> None:
    # RT-12/RT-30: one combined budget, head+tail survive, marker present,
    # result never exceeds the limit.
    cmd = "python3 -c \"import sys; sys.stdout.write('A' * 60000)\""
    result = await _call(tools, "bash", {"command": cmd}, context)
    assert "truncated" in result.text.lower()
    assert builtin.BASH_TRUNCATION_MARKER.strip() in result.text
    stdout_section = result.text.split("--- stdout ---\n", 1)[1].split("\n--- stderr ---")[0]
    assert stdout_section.startswith("A" * 1000)  # head prefix survives
    assert stdout_section.rstrip().endswith("A" * 1000)  # tail suffix survives
    assert result.text.count("A") < 60000
    # The single combined budget holds across both streams.
    assert len(stdout_section) <= builtin.BASH_OUTPUT_LIMIT_CHARS


@pytest.mark.asyncio
async def test_bash_empty_command_is_error(tools, context) -> None:
    result = await _call(tools, "bash", {"command": "   "}, context)
    assert result.is_error is True


# -- interpreter resolution (#629) ------------------------------------------
#
# The tool is NAMED bash, so models write bash; /bin/sh on macOS is bash 3.2 in
# POSIX mode and rejects `<(...)` at parse time. These pin the resolution order
# and prove the real spawn path runs bash syntax.


def test_resolve_bash_shell_prefers_the_configured_value(monkeypatch) -> None:
    monkeypatch.setattr(builtin.shutil, "which", lambda name, *args, **kwargs: "/path/which/bash")
    assert builtin.resolve_bash_shell("/opt/custom/bash") == "/opt/custom/bash"
    # Surrounding whitespace is a typo, not an interpreter.
    assert builtin.resolve_bash_shell("  /opt/custom/bash \n") == "/opt/custom/bash"


def test_resolve_bash_shell_falls_back_to_bash_on_path(monkeypatch) -> None:
    monkeypatch.setattr(builtin.shutil, "which", lambda name, *args, **kwargs: "/path/which/bash")
    assert builtin.resolve_bash_shell(None) == "/path/which/bash"
    # Empty and blank both mean "unset": the registry's empty_unsets row and a
    # hand-edited `shell: "  "` must resolve the same way.
    assert builtin.resolve_bash_shell("") == "/path/which/bash"
    assert builtin.resolve_bash_shell("   ") == "/path/which/bash"


def test_resolve_bash_shell_last_resort_is_sh(monkeypatch) -> None:
    monkeypatch.setattr(builtin.shutil, "which", lambda name, *args, **kwargs: None)
    assert builtin.resolve_bash_shell(None) == builtin.BASH_SHELL_FALLBACK == "/bin/sh"


def test_resolve_bash_shell_expands_a_tilde(monkeypatch) -> None:
    """`~/bin/bash` is a plausible thing to type into the Kind.TEXT settings
    row, and nothing else on the read path expands it — unexpanded it would
    reach execve verbatim and fail every call."""
    monkeypatch.setenv("HOME", "/home/tester")
    assert builtin.resolve_bash_shell("~/bin/bash") == "/home/tester/bin/bash"
    assert builtin.resolve_bash_shell("  ~/bin/bash  ") == "/home/tester/bin/bash"


# -- Windows: there is no /bin/sh, so the last resort must be found or refused --


def _as_windows_without_bash(monkeypatch, tmp_path, *, program_files: Path | None = None) -> None:
    """A Windows host with no ``bash`` on PATH and no OTHER source of one."""
    # ``*args, **kwargs``: the real ``shutil.which`` takes ``path=``, and the
    # bash tool now asks it about ``lop`` with an explicit PATH (the launcher
    # injection). A double that accepts only the name turns that call into a
    # TypeError inside the tool, which this file then reports as a tool failure
    # rather than as the Windows refusal it is testing.
    monkeypatch.setattr(builtin.shutil, "which", lambda name, *args, **kwargs: None)
    # The platform fact has one home (`procstate._PLATFORM`), which every
    # Windows branch in the package — this module's included — reads.
    monkeypatch.setattr(procstate, "_PLATFORM", "win32")
    monkeypatch.setenv("ProgramFiles", str(program_files if program_files else tmp_path / "pf"))
    monkeypatch.delenv("ProgramFiles(x86)", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)


def test_resolve_bash_shell_finds_git_bash_where_which_cannot(monkeypatch, tmp_path) -> None:
    r"""A Windows host that HAS bash still missed `shutil.which`.

    Git for Windows' default PATH option installs ``...\Git\cmd``, which has no
    ``bash.exe`` inside it — so the resolver has to look in the install tree
    itself, or a machine with a perfectly good bash falls through to a Unix path
    Windows cannot execute.
    """
    program_files = tmp_path / "pf"
    git_bash = program_files / "Git" / "bin" / "bash.exe"
    git_bash.parent.mkdir(parents=True)
    git_bash.write_text("", encoding="utf-8")
    _as_windows_without_bash(monkeypatch, tmp_path, program_files=program_files)

    assert builtin.resolve_bash_shell(None) == str(git_bash)
    # The configured override still wins over the search, on every platform.
    assert builtin.resolve_bash_shell("C:/other/bash.exe") == "C:/other/bash.exe"


def test_resolve_bash_shell_last_resort_on_windows_is_the_posix_sentinel(
    monkeypatch, tmp_path
) -> None:
    """With no bash anywhere it returns `/bin/sh` as a SENTINEL, not as a plan.

    The spawn path refuses on it (see the tool-level test below): guessing
    ``cmd.exe`` here would make this tool execute every command in a language it
    does not advertise, which is the silent wrong answer the refusal replaces.
    """
    _as_windows_without_bash(monkeypatch, tmp_path)
    assert builtin.resolve_bash_shell(None) == builtin.BASH_SHELL_FALLBACK


@pytest.mark.asyncio
async def test_bash_refuses_legibly_when_windows_has_no_bash(
    tools, context, tmp_path, monkeypatch
) -> None:
    """Before this, every call on such a host failed with `cannot execute
    '/bin/sh'` under a ``FileNotFoundError`` — naming a path the user never
    chose and prescribing `clear it to auto-resolve bash on PATH`, which on
    Windows is the thing that just failed."""
    _as_windows_without_bash(monkeypatch, tmp_path)
    # `bash.shell` unset: this is the auto-resolve path a fresh install takes.
    from local_operator.config import ConfigManager

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    ConfigManager(tmp_path / "config").set_config_value("bash", {"shell": ""})

    spawns: list[tuple[object, ...]] = []

    async def _never_spawn(*args, **kwargs):
        spawns.append(args)
        raise AssertionError("the refusal must come before any spawn")

    monkeypatch.setattr(builtin.asyncio, "create_subprocess_exec", _never_spawn)

    result = await _call(tools, "bash", {"command": "echo hi"}, context)

    assert result.is_error is True
    assert "no bash on this Windows host" in result.text
    assert "Git for Windows" in result.text
    assert "bash.shell" in result.text  # names the key that changes the answer
    assert spawns == []


#: The painted width of the tool card's output lane at 80x24. ``_append_output``
#: computes it as ``width - 2 - tool_card.OUTPUT_INDENT`` (the frame and the
#: indent), so at 80 columns it is 76 — and anything longer is CUT with a
#: trailing ``…`` rather than wrapped. Duplicated here rather than imported
#: because ``tool_card`` pulls Textual in and this module is not a TUI test.
_CARD_LANE_CELLS = 76


def _split_like_cmd_exe(line: str) -> list[str]:
    """The argv ``cmd.exe`` + ``CommandLineToArgvW`` produce for ``line``.

    Spelled out rather than approximated with ``shlex``: ``shlex.split(posix=False)``
    KEEPS the quote characters in the token, so it reports one token for the
    broken single-quoted spelling too and would pass the defect. The rule that
    matters is the one this reproduces — a double quote protects a run that may
    contain spaces, and a single quote is an ordinary character.
    """
    args: list[str] = []
    current: list[str] = []
    in_double_quotes = False
    for char in line:
        if char == '"':
            in_double_quotes = not in_double_quotes
            continue
        if char.isspace() and not in_double_quotes:
            if current:
                args.append("".join(current))
                current = []
            continue
        current.append(char)
    if current:
        args.append("".join(current))
    return args


class TestTheWindowsBashRefusalCopy:
    """D2/D3: this message is copy an operator PASTES, so it is checked as such.

    Two properties, neither of them visible to a tool-level assertion about the
    text's content: the card truncates PER LINE, so a sentence one cell too long
    is silently cut; and the remedy is a command line, which the shell it is
    pasted into — ``cmd.exe``, the default Windows shell and the one whose
    missing bash this message is about — splits by its own quoting rules.
    """

    def test_every_line_fits_the_card_lane(self) -> None:
        """The clipped line was line 5, at 84 cells (86 painted) against 76.

        It was the sentence explaining WHY ``cmd.exe`` is not silently used —
        the answer to the first thing a user asks — and it ended at `…must be…`
        in the only failing state, 80x24.
        """
        budget = _CARD_LANE_CELLS - 2  # OUTPUT_INDENT
        for line in builtin.WINDOWS_NO_BASH_MESSAGE.splitlines():
            assert cell_len(line) <= budget, f"{cell_len(line)} cells: {line!r}"

    def test_the_remedy_survives_cmd_exe_splitting(self) -> None:
        """Single quotes are not quoting in ``cmd.exe``, so the path was split.

        The single-quoted spelling yields six arguments there (the path broken
        at its space, with the stray quote left inside), which argparse answers
        with `unrecognized arguments: Files\\Git\\bin\\bash.exe'`. Double quotes
        are the one spelling ``cmd.exe`` and PowerShell both honour.
        """
        remedy = next(
            line
            for line in builtin.WINDOWS_NO_BASH_MESSAGE.splitlines()
            if line.startswith("lop config edit")
        )
        assert _split_like_cmd_exe(remedy) == [
            "lop",
            "config",
            "edit",
            "bash.shell",
            r"C:\Program Files\Git\bin\bash.exe",
        ], remedy
        # The same check against the spelling this replaced, so the test is
        # about the quoting and not about the sentence around it.
        broken = remedy.replace('bash.shell "', "bash.shell '").replace('bash.exe"', "bash.exe'")
        assert len(_split_like_cmd_exe(broken)) == 6, broken

    def test_no_other_line_offers_a_single_quoted_remedy(self) -> None:
        """The sibling message carried the same mistake, for a different verb.

        `lop config edit bash.shell ''` is not an empty argument in ``cmd.exe``:
        it arrives as the two-character value ``''``, which the row's own
        validator treats as a real path. `""` is empty in every shell this can
        be pasted into.
        """
        assert "''" not in builtin.WINDOWS_NO_BASH_MESSAGE
        source = Path(builtin.__file__).read_text(encoding="utf-8")
        assert "config edit bash.shell ''" not in source
        assert 'config edit bash.shell ""' in source


@pytest.mark.asyncio
async def test_bash_kill_path_goes_through_the_shared_platform_helper(
    tools, context, monkeypatch
) -> None:
    """The timeout/abort teardown must not name `os.killpg`/`signal.SIGKILL`.

    Neither exists on Windows, so the first attribute lookup raised
    ``AttributeError`` out of the tool — on the stop paths, with the spawned tree
    still alive. ``procstate.terminate_process_tree`` is the one implementation;
    on POSIX it is the ``killpg(getpgid(pid), SIGKILL)`` this used to do inline
    (pinned by the descendant tests above).
    """
    calls: list[tuple[int, bool]] = []

    def _record(pid: int, *, force: bool = False) -> bool:
        calls.append((pid, force))
        return True

    monkeypatch.setattr(builtin, "terminate_process_tree", _record)

    result = await _call(tools, "bash", {"command": "sleep 5", "timeout": 0.2}, context)

    assert "TIMEOUT" in result.text
    assert calls, "the timeout path never reached the kill helper"
    assert all(force is True for _pid, force in calls)


def _set_configured_shell(monkeypatch, tmp_path, value: str):
    """Point `bash.shell` at `value` in an isolated config dir."""
    from local_operator.config import ConfigManager

    config_home = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_home))
    ConfigManager(config_home).set_config_value("bash", {"shell": value})


@pytest.mark.asyncio
async def test_bash_reports_a_missing_configured_shell_as_a_tool_error(
    tools, context, tmp_path, monkeypatch
) -> None:
    """A `bash.shell` that does not exist must be a normal error result naming
    the path and the key — not the generic boundary's `failed unexpectedly`
    plus a traceback tail, which never said which key broke every call."""
    _set_configured_shell(monkeypatch, tmp_path, "/nonexistent/qa-shell")

    result = await _call(tools, "bash", {"command": "echo hi"}, context)

    assert result.is_error is True
    assert "bash.shell" in result.text
    assert "/nonexistent/qa-shell" in result.text
    assert "failed unexpectedly" not in result.text


@pytest.mark.asyncio
async def test_bash_reports_a_non_executable_configured_shell_as_a_tool_error(
    tools, context, tmp_path, monkeypatch
) -> None:
    """The same misconfiguration arrives as PermissionError rather than
    FileNotFoundError when the path exists but has no exec bit, which is why
    the handler catches OSError rather than one subclass."""
    not_executable = tmp_path / "not-executable"
    not_executable.write_text("#!/bin/sh\necho nope\n")
    not_executable.chmod(0o644)
    _set_configured_shell(monkeypatch, tmp_path, str(not_executable))

    result = await _call(tools, "bash", {"command": "echo hi"}, context)

    assert result.is_error is True
    assert "bash.shell" in result.text
    assert str(not_executable) in result.text
    # `Traceback` cannot discriminate here: the boundary emits only the last
    # 2000 chars of the formatted traceback, which cuts the header off, so the
    # literal string is absent from the pre-fix output too.
    assert "failed unexpectedly" not in result.text


@pytest.mark.asyncio
async def test_bash_blames_the_working_directory_not_bash_shell(tmp_path, monkeypatch) -> None:
    """`create_subprocess_exec` raises the same OSError family for a deleted
    `cwd=` as for a bad argv[0], so the handler must discriminate on
    `exc.filename`. With `bash.shell` unset and the session directory gone —
    an ordinary condition after a removed worktree or a reclaimed tmpdir — the
    error must name the directory and never mention a key the operator never
    set, whose two prescribed fixes cannot repair a missing directory."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "empty-config"))
    gone = tmp_path / "deleted-cwd"
    gone.mkdir()
    gone_context = ToolContext(cwd=str(gone), session_id="unit-test")
    gone_tools = {tool.name: tool for tool in create_tools(gone_context)}
    gone.rmdir()

    result = await _call(gone_tools, "bash", {"command": "echo hi"}, gone_context)

    assert result.is_error is True
    assert str(gone) in result.text
    assert "bash.shell" not in result.text
    assert "failed unexpectedly" not in result.text


_HOST_BASH = builtin.shutil.which("bash")


@pytest.mark.asyncio
@pytest.mark.skipif(_HOST_BASH is None, reason="no bash on this host")
async def test_bash_runs_process_substitution(tools, context) -> None:
    """The issue's own reproduction: `comm -12 <(echo a) <(echo a)` must print
    `a` and exit 0 under the default (auto-resolved) interpreter."""
    result = await _call(tools, "bash", {"command": "comm -12 <(echo a) <(echo a)"}, context)
    assert result.is_error is False
    assert "exit code: 0" in result.text
    assert "--- stdout ---\na\n" in result.text
    assert "syntax error" not in result.text


@pytest.mark.asyncio
async def test_bash_honours_configured_shell(tools, context, tmp_path, monkeypatch) -> None:
    """`bash.shell` from config is what gets spawned, read at CALL time.

    Pointed at a tiny script rather than /bin/sh so the assertion is a
    positive marker rather than "process substitution failed", which would
    also be true of a broken default."""
    from local_operator.config import ConfigManager

    marker = tmp_path / "marker-shell"
    marker.write_text('#!/bin/sh\necho MARKER-SHELL "$@"\n')
    marker.chmod(0o755)
    config_home = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_home))
    ConfigManager(config_home).set_config_value("bash", {"shell": str(marker)})

    result = await _call(tools, "bash", {"command": "ignored"}, context)
    assert result.is_error is False
    assert "MARKER-SHELL -c ignored" in result.text

    # Clearing the key on disk takes effect on the very next call: no cache.
    ConfigManager(config_home).set_config_value("bash", {"shell": ""})
    result = await _call(tools, "bash", {"command": "echo plain"}, context)
    assert "MARKER-SHELL" not in result.text
    assert "plain" in result.text


@pytest.mark.asyncio
async def test_bash_executes_without_tool_level_prompt(tmp_path) -> None:
    # The write/exec approval gate is the LOOP's (it fires after
    # tool_execution_start and sees the pending call). The tool itself must
    # NOT prompt a second time: one gate per action, no tier-named prompt.
    context = _context_with_approval(tmp_path, approve=True)
    tools = {t.name: t for t in create_tools(context)}
    result = await _call(tools, "bash", {"command": "echo ok"}, context)
    assert result.is_error is False
    assert context.recorder.requests == []


# ---------------------------------------------------------------------------
# read / write / edit roundtrip
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_write_read_edit_roundtrip(tools, context, tmp_path) -> None:
    target = tmp_path / "doc.txt"

    wrote = await _call(
        tools, "write", {"path": "doc.txt", "content": "line one\nline two\n"}, context
    )
    assert wrote.is_error is False
    assert target.read_text() == "line one\nline two\n"

    read = await _call(tools, "read", {"path": "doc.txt"}, context)
    assert "line one" in read.text and "line two" in read.text

    edited = await _call(
        tools,
        "edit",
        {"path": "doc.txt", "old_text": "line two", "new_text": "LINE 2"},
        context,
    )
    assert edited.is_error is False
    assert target.read_text() == "line one\nLINE 2\n"


@pytest.mark.asyncio
async def test_write_creates_parents(tools, context, tmp_path) -> None:
    await _call(tools, "write", {"path": "a/b/c.txt", "content": "deep"}, context)
    assert (tmp_path / "a" / "b" / "c.txt").read_text() == "deep"


@pytest.mark.asyncio
async def test_edit_missing_text_is_error(tools, context) -> None:
    await _call(tools, "write", {"path": "f.txt", "content": "abc"}, context)
    result = await _call(
        tools,
        "edit",
        {"path": "f.txt", "old_text": "nothere", "new_text": "x"},
        context,
    )
    assert result.is_error is True


@pytest.mark.asyncio
async def test_edit_ambiguous_requires_replace_all(tools, context, tmp_path) -> None:
    await _call(tools, "write", {"path": "dup.txt", "content": "foo\nfoo\n"}, context)

    ambiguous = await _call(
        tools,
        "edit",
        {"path": "dup.txt", "old_text": "foo", "new_text": "bar"},
        context,
    )
    assert ambiguous.is_error is True
    assert (tmp_path / "dup.txt").read_text() == "foo\nfoo\n"  # untouched

    all_replaced = await _call(
        tools,
        "edit",
        {"path": "dup.txt", "old_text": "foo", "new_text": "bar", "replace_all": True},
        context,
    )
    assert all_replaced.is_error is False
    assert (tmp_path / "dup.txt").read_text() == "bar\nbar\n"


@pytest.mark.asyncio
async def test_read_missing_path_is_error(tools, context) -> None:
    result = await _call(tools, "read", {"path": "ghost.txt"}, context)
    assert result.is_error is True


@pytest.mark.asyncio
async def test_read_line_range(tools, context) -> None:
    await _call(tools, "write", {"path": "r.txt", "content": "a\nb\nc\n"}, context)
    result = await _call(tools, "read", {"path": "r.txt", "range": "2-3"}, context)
    assert "2" in result.text and "b" in result.text and "c" in result.text
    assert "a\n" not in result.text


@pytest.mark.parametrize(
    ("spec", "expected"),
    [("76", (76, None)), (" 76 ", (76, None)), ("76-", (76, None)), ("2-3", (2, 3))],
)
def test_parse_line_range_accepts_a_bare_start(spec, expected) -> None:
    # A bare start is "start-": the superset reading, so it never costs the
    # model a retry call the way the old rejection did.
    assert builtin._parse_line_range(spec) == expected


@pytest.mark.parametrize("spec", ["0", "0-5", '"270-330"', "abc", "5-3", "-5", ""])
def test_parse_line_range_still_rejects_malformed_specs(spec) -> None:
    with pytest.raises(builtin.InvalidToolArgumentsError):
        builtin._parse_line_range(spec)


@pytest.mark.asyncio
async def test_read_bare_start_line_reads_to_the_end(tools, context) -> None:
    await _call(tools, "write", {"path": "r.txt", "content": "a\nb\nc\n"}, context)
    result = await _call(tools, "read", {"path": "r.txt", "range": "2"}, context)
    assert result.is_error is False
    assert result.text.splitlines() == ["2| b", "3| c"]


@pytest.mark.asyncio
async def test_read_range_beyond_eof_is_useless(tools, context) -> None:
    # RT-32: a range past the last line is useless, not an error.
    await _call(tools, "write", {"path": "short.txt", "content": "a\nb\n"}, context)
    result = await _call(tools, "read", {"path": "short.txt", "range": "50-60"}, context)
    assert result.useless is True
    assert result.is_error is False
    assert result.details is not None
    assert result.details.get("useless") is True


@pytest.mark.asyncio
async def test_read_large_file_capped_with_footer(tools, context, tmp_path) -> None:
    # RT-06: files over the budget render the head plus a footer naming the
    # exact call that continues. The binding cap is now CHARS, not the 2,000-
    # line cap: 2,000 lines of source is ~80 KB, which measured at ~20k tokens
    # for a single read — the line cap was never a context budget.
    lines = [f"line {i}" for i in range(1, 2501)]
    (tmp_path / "big.txt").write_text("\n".join(lines))
    result = await _call(tools, "read", {"path": "big.txt"}, context)
    assert result.is_error is False
    assert "line 1" in result.text
    assert "line 2500" not in result.text
    assert len(result.text) <= builtin.READ_OUTPUT_LIMIT_CHARS + 400  # body + footer
    # The footer must name a concrete, usable continuation, not just report a
    # loss: an agent that cannot tell how to get the rest re-reads or guesses.
    assert "read(path=" in result.text and 'range="' in result.text

    # The range genuinely continues past wherever the cap landed.
    more = await _call(tools, "read", {"path": "big.txt", "range": "2001-2500"}, context)
    assert "line 2500" in more.text


def _source_lines(count: int) -> list[str]:
    """~60-char source-like lines, so a span's rendered size is predictable."""
    return [
        f"    value_{i:05d} = compute(alpha, beta, gamma)  # note {i:05d}"
        for i in range(1, count + 1)
    ]


def _on_the_wire(result: ToolResult) -> str:
    """``result`` as the model receives it: through the replay bound that
    ``harness/loop.py`` applies to every request, the current turn included."""
    row = Message(
        role="tool",
        content=[TextContent(text=result.text)],
        tool_call_id="c1",
        tool_name="read",
    )
    (sent,) = bound_replay_payloads([row])
    block = sent.content[0]
    assert isinstance(block, TextContent)
    return block.text


def test_the_ranged_read_budget_fits_the_read_replay_bound() -> None:
    # harness must not import tools, so the two literals are pinned here: a
    # ranged result (body + clamp footer) larger than the read replay bound is
    # middle-elided before the model sees it (PR #4566 round 1, M1).
    assert (
        builtin.READ_RANGE_OUTPUT_LIMIT_CHARS + REPLAY_RESULT_HEADROOM_CHARS
        <= READ_REPLAY_BOUND_CHARS
    )


@pytest.mark.asyncio
async def test_read_explicit_range_returns_a_15k_span_whole(tools, context, tmp_path) -> None:
    # An explicit range is an explicit request: a span over the 8 KiB whole-
    # file clamp but under READ_RANGE_OUTPUT_LIMIT_CHARS comes back whole, with
    # no continuation footer to page on, and reaches the model uncut.
    lines = _source_lines(2000)
    (tmp_path / "mod.txt").write_text("\n".join(lines))
    result = await _call(tools, "read", {"path": "mod.txt", "range": "1-230"}, context)
    assert result.is_error is False
    assert 14 * 1024 < len(result.text) < builtin.READ_RANGE_OUTPUT_LIMIT_CHARS
    assert "truncated at" not in result.text
    wire = _on_the_wire(result)
    assert wire == result.text
    assert "elided on replay" not in wire
    assert wire.splitlines()[-1].endswith(lines[229])


@pytest.mark.asyncio
async def test_read_explicit_range_clamps_a_40k_span_consistently(tools, context, tmp_path) -> None:
    # The ~40 KiB case was worse than base at 32 KiB: the replay bound cut a
    # gap mid-body while the footer pointed past it. Now the tool clamp is the
    # only cut, so the delivered lines run contiguously from the start and the
    # footer resumes at exactly the next undelivered line.
    lines = _source_lines(2000)
    (tmp_path / "mod.txt").write_text("\n".join(lines))
    result = await _call(tools, "read", {"path": "mod.txt", "range": "1-620"}, context)
    assert result.is_error is False
    wire = _on_the_wire(result)
    assert wire == result.text
    assert "elided on replay" not in wire
    body, _, footer = wire.partition("\n\n[truncated at ")
    assert footer.startswith(f"{builtin.READ_RANGE_OUTPUT_LIMIT_CHARS} chars;")
    assert 8 * 1024 < len(body) <= builtin.READ_RANGE_OUTPUT_LIMIT_CHARS
    numbers = [int(line.split("|", 1)[0]) for line in body.splitlines()]
    assert numbers == list(range(1, len(numbers) + 1))
    next_line = numbers[-1] + 1
    assert f'range="{next_line}-{next_line + 200}"' in footer
    assert f"{2000 - next_line + 1} of 2000 lines not shown" in footer


@pytest.mark.asyncio
async def test_read_without_range_keeps_the_8k_clamp(tools, context, tmp_path) -> None:
    # The ranged budget is range-only; a whole-file read is still 8 KiB.
    (tmp_path / "mod.txt").write_text("\n".join(_source_lines(2000)))
    result = await _call(tools, "read", {"path": "mod.txt"}, context)
    assert f"[truncated at {builtin.READ_OUTPUT_LIMIT_CHARS} chars;" in result.text
    assert builtin.READ_OUTPUT_LIMIT_CHARS == builtin.BASH_OUTPUT_LIMIT_CHARS == 8 * 1024


@pytest.mark.asyncio
async def test_read_refuses_oversized_file(tools, context, tmp_path) -> None:
    # RT-06: stat-first refusal above 2MB with an actionable message.
    big = tmp_path / "huge.bin"
    with big.open("wb") as fh:
        fh.write(b"x" * (builtin.READ_FILE_LIMIT_BYTES + 1))
    result = await _call(tools, "read", {"path": "huge.bin"}, context)
    assert result.is_error is True
    assert "too large" in result.text.lower()
    assert "bash" in result.text


# ---------------------------------------------------------------------------
# read: images
# ---------------------------------------------------------------------------


def _write_png(
    path: Path, size: tuple[int, int], noise: str | None = None, colours: int = 0
) -> Path:
    """A real PNG on disk.

    ``noise`` defeats PNG compression, which is what drives the file over the
    byte budget and reaches the lossy rung — a flat fill never gets close.
    ``smooth`` noise is photographic and compresses better as JPEG; ``sharp``
    noise over a small ``colours`` palette is the inverse, the case where PNG
    wins and the lossy rung must decline itself.

    Saved with maximum compression on purpose: PIL's default settings
    round-trip an image it wrote itself to BYTE-IDENTICAL output, which would
    silently make any "was this forwarded verbatim?" assertion vacuous. Real
    PNGs on disk come from other encoders, so this is also the honest fixture.
    """
    image = Image.new("RGB", size, (10, 60, 120))
    if noise:
        rng = random.Random(1234)
        pixels = image.load()
        assert pixels is not None
        palette = [
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (255, 255, 0),
            (0, 255, 255),
            (255, 0, 255),
            (255, 255, 255),
            (0, 0, 0),
        ][:colours]
        for y in range(size[1]):
            if noise == "sharp":
                for x in range(size[0]):
                    pixels[x, y] = rng.choice(palette)
                continue
            for x in range(0, size[0], 4):
                value = rng.randint(0, 255)
                for offset in range(4):
                    pixels[x + offset, y] = (value, (value * 3) % 256, (value + 77) % 256)
    image.save(path, format="PNG", compress_level=3)
    return path


def _image_blocks(result: ToolResult) -> list[ImageContent]:
    return [block for block in result.content if isinstance(block, ImageContent)]


@pytest.mark.asyncio
async def test_read_png_returns_caption_then_image_block(tools, context, tmp_path) -> None:
    # The whole point of the feature: the model receives the pixels, not
    # "Binary file not readable as text". The caption leads because every
    # text-only consumer (ToolResult.text, compaction, the TUI row) sees that
    # and nothing else, and a bare image says neither what nor whether.
    source = _write_png(tmp_path / "shot.png", (320, 200))
    result = await _call(tools, "read", {"path": "shot.png"}, context)

    assert result.is_error is False
    assert [type(block) for block in result.content] == [TextContent, ImageContent]
    caption, image = result.content
    assert isinstance(caption, TextContent) and isinstance(image, ImageContent)
    assert "shot.png" in caption.text
    assert "image/png" in caption.text and "320x200" in caption.text
    assert image.mime_type == "image/png"
    # In-bounds images go over the wire byte-for-byte: a re-encode can only
    # lose fidelity for an image the model sees at its original size.
    assert base64.b64decode(image.data) == source.read_bytes()


@pytest.mark.asyncio
async def test_read_png_over_the_edge_cap_is_resized(tools, context, tmp_path) -> None:
    # Pixels, not bytes, are what an image costs in context (~w*h/750 tokens),
    # so anything above the ingest cap is upload the model never benefits from.
    # The cap is IMAGE_INGEST_MAX_EDGE (1024), below the 1568 correctness
    # ceiling: the band between them is billed pixel area that measured no
    # legibility gain on document content (see imaging.IMAGE_INGEST_MAX_EDGE).
    _write_png(tmp_path / "wide.png", (3000, 1500))
    result = await _call(tools, "read", {"path": "wide.png"}, context)

    assert result.is_error is False
    (image,) = _image_blocks(result)
    with Image.open(io.BytesIO(base64.b64decode(image.data))) as delivered:
        assert max(delivered.size) == builtin.READ_IMAGE_MAX_EDGE
        assert delivered.size == (1024, 512)
    # What the model sees and what is on disk now differ; the caption must say
    # so or a later `ls -l` looks like it contradicts the read.
    assert "1024x512" in result.text
    assert "source 3000x1500 image/png" in result.text


@pytest.mark.asyncio
async def test_read_photographic_png_falls_back_to_jpeg(tools, context, tmp_path) -> None:
    # PNG is the right default (screenshots of small text are what this tool
    # reads), but it is a bad photographic codec: the lossy rung exists so an
    # image PNG cannot compress does not ride to the provider at several MB.
    _write_png(tmp_path / "photo.png", (2000, 1500), noise="smooth")
    result = await _call(tools, "read", {"path": "photo.png"}, context)

    assert result.is_error is False
    (image,) = _image_blocks(result)
    assert image.mime_type == "image/jpeg"
    # The rung is only allowed to fire when it wins; taking a lossy encode
    # that is also bigger would be strictly worse on both axes.
    lossless = io.BytesIO()
    with Image.open(tmp_path / "photo.png") as original:
        original.resize((1024, 768), Image.Resampling.LANCZOS).save(lossless, format="PNG")
    assert len(base64.b64decode(image.data)) < len(lossless.getvalue())
    # base64 inflates by 4/3 and Anthropic rejects an image block over 5 MB.
    assert len(image.data) < 5_000_000


@pytest.mark.asyncio
async def test_read_stays_inside_the_byte_budget_on_incompressible_input(
    tools, context, tmp_path
) -> None:
    # The PNG-wins-over-budget rung (an image PNG compresses better than JPEG
    # AND that still blows IMAGE_MAX_BYTES) is no longer reachable through
    # `read`: bounding to IMAGE_INGEST_MAX_EDGE caps the delivered area at
    # 1024x1024, where the rung's two conditions never hold together: PNG is
    # never BOTH the smaller encode AND over the budget. Figures deliberately
    # not restated (they were wrong three times); run
    # scripts/measure_ingest_lossy_rung.py for the sweep.
    # It is still live on the REPAIR path at 1568 and is covered there by
    # tests/unit/test_imaging.py::test_a_repair_keeps_png_when_jpeg_would_be_bigger.
    #
    # What `read` must still guarantee is this: the hardest-to-compress input
    # lands inside the budget rather than riding to the provider at several MB.
    _write_png(tmp_path / "sharp.png", (1568, 1176), noise="sharp", colours=8)
    result = await _call(tools, "read", {"path": "sharp.png"}, context)

    assert result.is_error is False
    (image,) = _image_blocks(result)
    assert len(base64.b64decode(image.data)) <= builtin.READ_IMAGE_MAX_BYTES
    with Image.open(io.BytesIO(base64.b64decode(image.data))) as delivered:
        assert max(delivered.size) <= builtin.READ_IMAGE_MAX_EDGE


@pytest.mark.asyncio
async def test_read_image_without_pillow_is_forwarded_verbatim(
    tools, context, tmp_path, monkeypatch
) -> None:
    # Pillow reaches a default install only as a pillow-heif dependency, and
    # that is the most platform-fragile wheel here. With no decoder there is
    # no resize and no validation, but a screenshot the model can look at
    # still beats a paragraph explaining why it cannot.
    source = _write_png(tmp_path / "shot.png", (320, 200))
    monkeypatch.setattr(imaging, "pillow_image_module", lambda: None)
    result = await _call(tools, "read", {"path": "shot.png"}, context)

    assert result.is_error is False
    (image,) = _image_blocks(result)
    assert base64.b64decode(image.data) == source.read_bytes()
    assert "without resizing" in result.text


@pytest.mark.asyncio
async def test_read_large_image_without_pillow_is_refused(
    tools, context, tmp_path, monkeypatch
) -> None:
    # The byte cap is the only bound still enforceable with no decoder, so it
    # becomes the line. Forwarding an unbounded unvalidated blob is how a
    # session ends up wedged behind a provider that refuses it.
    _write_png(tmp_path / "fat.png", (2400, 1800), noise="smooth")
    monkeypatch.setattr(imaging, "pillow_image_module", lambda: None)
    result = await _call(tools, "read", {"path": "fat.png"}, context)

    assert result.is_error is True
    assert _image_blocks(result) == []
    assert str(builtin.READ_IMAGE_MAX_BYTES) in result.text


@pytest.mark.asyncio
async def test_read_heic_without_pillow_heif_refuses_rather_than_forwarding(
    tools, context, tmp_path, monkeypatch
) -> None:
    # No provider accepts HEIC, so forwarding it verbatim would GUARANTEE the
    # refusal rather than risk it. Transcoding is the only way to send one,
    # and transcoding is exactly what is unavailable here.
    (tmp_path / "pic.heic").write_bytes(b"\x00\x00\x00\x1cftypheic" + b"\x00" * 64)
    monkeypatch.setattr(imaging, "heif_image_module", lambda: None)
    result = await _call(tools, "read", {"path": "pic.heic"}, context)

    assert result.is_error is True
    assert _image_blocks(result) == []
    assert "images" in result.text


@pytest.mark.asyncio
async def test_read_refuses_a_decompression_bomb_from_the_header(tools, context, tmp_path) -> None:
    # A bomb is small on disk by construction, so the byte cap cannot see it
    # coming and only the dimensions can. media.sniff_image reads those from
    # the IHDR, which is what lets the refusal land BEFORE a decode allocates
    # 3.6 GB of RGBA — hence a forged header rather than a real 30000px file.
    small = _write_png(tmp_path / "seed.png", (8, 8)).read_bytes()
    forged = bytearray(small)
    struct.pack_into(">II", forged, 16, 30000, 30000)
    struct.pack_into(">I", forged, 29, zlib.crc32(bytes(forged[12:29])) & 0xFFFFFFFF)
    (tmp_path / "bomb.png").write_bytes(bytes(forged))

    result = await _call(tools, "read", {"path": "bomb.png"}, context)
    assert result.is_error is True
    assert _image_blocks(result) == []
    assert "30000x30000" in result.text


@pytest.mark.asyncio
async def test_read_non_image_binary_is_unchanged(tools, context, tmp_path) -> None:
    # The image branch must not swallow the binary refusal it sits in front of.
    (tmp_path / "blob.bin").write_bytes(b"\x00\x01\x02payload")
    result = await _call(tools, "read", {"path": "blob.bin"}, context)
    assert result.is_error is True
    assert "Binary file not readable as text" in result.text
    assert _image_blocks(result) == []


@pytest.mark.asyncio
async def test_read_corrupt_image_errors_without_an_image_block(tools, context, tmp_path) -> None:
    # Load-bearing, not defensive: Anthropic answers an undecodable image with
    # `Could not process image`, and the bad block is already in the
    # transcript by then, so every later request in the session dies on it
    # too. The decode here is the only place that failure is still recoverable.
    intact = _write_png(tmp_path / "shot.png", (320, 200)).read_bytes()
    (tmp_path / "truncated.png").write_bytes(intact[: len(intact) // 2])
    result = await _call(tools, "read", {"path": "truncated.png"}, context)

    assert result.is_error is True
    assert _image_blocks(result) == []
    assert "truncated.png" in result.text and "as an image" in result.text


@pytest.mark.asyncio
async def test_read_classifies_by_magic_bytes_not_extension(tools, context, tmp_path) -> None:
    # A `.png` holding an HTML error page is the realistic version of this: it
    # is readable text and must never be shipped as an image. An extensionless
    # screenshot is the mirror case — still a screenshot.
    (tmp_path / "fake.png").write_text("<html><body>404 not found</body></html>\n")
    fake = await _call(tools, "read", {"path": "fake.png"}, context)
    assert fake.is_error is False
    assert _image_blocks(fake) == []
    assert "404 not found" in fake.text

    _write_png(tmp_path / "screenshot", (64, 48))
    bare = await _call(tools, "read", {"path": "screenshot"}, context)
    assert bare.is_error is False
    assert len(_image_blocks(bare)) == 1


@pytest.mark.asyncio
async def test_read_unsupported_image_format_names_it(tools, context, tmp_path) -> None:
    # No provider takes BMP, so the extension is the only evidence left once
    # the sniff declines. "Binary file not readable as text" reads as a bug in
    # read to a caller who can plainly see a .bmp.
    Image.new("RGB", (32, 32), (0, 0, 0)).save(tmp_path / "pic.bmp")
    result = await _call(tools, "read", {"path": "pic.bmp"}, context)
    assert result.is_error is True
    assert _image_blocks(result) == []
    assert "image/bmp" in result.text


@pytest.mark.asyncio
async def test_read_image_above_the_text_cap_is_still_read(tools, context, tmp_path) -> None:
    # The 2 MB text cap exists because bytes become context; an image's cost
    # is its pixels and is already bounded by the resize. Refusing a 2 MB
    # screenshot with "use bash (head/tail)" helped nobody.
    _write_png(tmp_path / "fat.png", (2400, 1800), noise="smooth")
    assert (tmp_path / "fat.png").stat().st_size > builtin.READ_FILE_LIMIT_BYTES
    result = await _call(tools, "read", {"path": "fat.png"}, context)
    assert result.is_error is False
    assert len(_image_blocks(result)) == 1


@pytest.mark.asyncio
async def test_read_image_reports_that_range_was_ignored(tools, context, tmp_path) -> None:
    # Dropping the argument silently would leave the model believing it read a
    # slice of something.
    _write_png(tmp_path / "shot.png", (64, 48))
    result = await _call(tools, "read", {"path": "shot.png", "range": "1-10"}, context)
    assert result.is_error is False
    assert len(_image_blocks(result)) == 1
    assert "'range' does not apply" in result.text


@pytest.mark.asyncio
async def test_read_opaque_png_at_or_above_64kib_compresses_to_jpeg_with_honest_caption(
    tools, context, tmp_path
) -> None:
    """In-bounds and resized opaque PNGs >= 64 KiB compress to quality-88 JPEG
    on the ``read`` wire path while preserving dimensions and reporting honest
    wire MIME, byte size, and on-disk source metadata."""
    from PIL import ImageFilter

    def make_screenshot_png(dest: Path, width: int, height: int) -> bytes:
        rng = random.Random(42)
        canvas = Image.new("RGB", (width, height), (245, 246, 248))
        patch_w, patch_h = min(800, width), min(480, height)
        small = Image.frombytes(
            "RGB",
            (max(1, patch_w // 4), max(1, patch_h // 4)),
            rng.randbytes(max(1, patch_w // 4) * max(1, patch_h // 4) * 3),
        )
        patch = small.resize((patch_w, patch_h), Image.Resampling.BICUBIC).filter(
            ImageFilter.GaussianBlur(radius=2.0)
        )
        canvas.paste(patch, ((width - patch_w) // 2, (height - patch_h) // 2))
        canvas.save(dest, format="PNG")
        return dest.read_bytes()

    # Case 1: In-bounds 800x500 opaque PNG (>= 64 KiB, < 1 MiB) -> JPEG at 800x500.
    in_bounds = tmp_path / "screen.png"
    raw_in_bounds = make_screenshot_png(in_bounds, 800, 500)
    assert imaging.PNG_WIRE_COMPRESS_MIN_BYTES <= len(raw_in_bounds) <= imaging.IMAGE_MAX_BYTES

    res = await _call(tools, "read", {"path": "screen.png"}, context)
    assert res.is_error is False
    (img_block,) = _image_blocks(res)
    assert img_block.mime_type == "image/jpeg"
    assert res.details is not None
    assert res.details["mime_type"] == "image/jpeg"
    jpeg_bytes = base64.b64decode(img_block.data)
    assert len(jpeg_bytes) * 2 <= len(raw_in_bounds)
    with Image.open(io.BytesIO(jpeg_bytes)) as delivered:
        assert delivered.format == "JPEG"
        assert delivered.size == (800, 500)
    assert f"image/jpeg, 800x500, {len(jpeg_bytes)} bytes; source 800x500 image/png" in res.text

    # Case 2: Oversize 2048x1152 opaque PNG -> resized to 1024x576 AND compressed
    # to JPEG without duplicating the "; source ..." clause.
    large = tmp_path / "large.png"
    make_screenshot_png(large, 2048, 1152)
    res_large = await _call(tools, "read", {"path": "large.png"}, context)
    assert res_large.is_error is False
    (large_block,) = _image_blocks(res_large)
    assert large_block.mime_type == "image/jpeg"
    large_jpeg = base64.b64decode(large_block.data)
    with Image.open(io.BytesIO(large_jpeg)) as delivered:
        assert delivered.format == "JPEG"
        assert delivered.size == (1024, 576)
    assert (
        f"image/jpeg, 1024x576, {len(large_jpeg)} bytes; source 2048x1152 image/png"
        in res_large.text
    )
    assert res_large.text.count("source ") == 1


@pytest.mark.asyncio
async def test_read_transparent_and_rgb_line_art_pngs_stay_lossless_png(
    tools, context, tmp_path
) -> None:
    """Transparent RGBA PNGs and RGB-expanded low-color line art stay lossless PNG
    even when >= 64 KiB."""
    from PIL import ImageDraw, ImageFilter

    # Transparent RGBA >= 64 KiB stays verbatim PNG.
    rng = random.Random(42)
    canvas = Image.new("RGB", (640, 360), (245, 246, 248))
    small = Image.frombytes("RGB", (160, 90), rng.randbytes(160 * 90 * 3))
    patch = small.resize((640, 360), Image.Resampling.BICUBIC).filter(
        ImageFilter.GaussianBlur(radius=2.0)
    )
    canvas.paste(patch, (0, 0))
    rgba = canvas.convert("RGBA")
    rgba.putpixel((0, 0), (10, 20, 30, 128))
    trans_path = tmp_path / "transparent.png"
    rgba.save(trans_path, format="PNG")
    assert trans_path.stat().st_size >= imaging.PNG_WIRE_COMPRESS_MIN_BYTES

    res_trans = await _call(tools, "read", {"path": "transparent.png"}, context)
    assert res_trans.is_error is False
    (trans_block,) = _image_blocks(res_trans)
    assert trans_block.mime_type == "image/png"
    assert base64.b64decode(trans_block.data) == trans_path.read_bytes()

    # RGB-expanded low-color line art (>= 64 KiB uncompressed PNG) stays lossless PNG.
    cad = Image.new("RGB", (600, 450), (255, 255, 255))
    draw = ImageDraw.Draw(cad)
    for y in range(16, 434, 18):
        draw.line([(16, y), (584, y)], fill=(220, 225, 230), width=1)
    for i in range(0, 360, 40):
        draw.rectangle([24 + i, 24 + i // 2, 120 + i, 80 + i // 2], outline=(0, 0, 0), width=2)
        draw.line([(24 + i, 24 + i // 2), (120 + i, 80 + i // 2)], fill=(180, 20, 20), width=1)
    cad_path = tmp_path / "diagram.png"
    cad.save(cad_path, format="PNG", compress_level=0)
    assert cad_path.stat().st_size >= imaging.PNG_WIRE_COMPRESS_MIN_BYTES

    res_cad = await _call(tools, "read", {"path": "diagram.png"}, context)
    assert res_cad.is_error is False
    (cad_block,) = _image_blocks(res_cad)
    assert cad_block.mime_type == "image/png"
    assert base64.b64decode(cad_block.data) == cad_path.read_bytes()


@pytest.mark.asyncio
async def test_read_directory_listing(tools, context, tmp_path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "file.txt").write_text("x")
    result = await _call(tools, "read", {"path": "."}, context)
    assert result.is_error is False
    assert "Directory listing" in result.text
    assert "sub/" in result.text and "file.txt" in result.text


@pytest.mark.asyncio
async def test_read_skill_url_via_resolver(tmp_path) -> None:
    def resolver(url: str) -> str | None:
        if url == "skill://demo":
            return "SKILL MARKDOWN BODY"
        return None

    context = ToolContext(cwd=str(tmp_path), session_id="s", resolve_internal_url=resolver)
    tools = {t.name: t for t in create_tools(context)}

    hit = await tools["read"].execute("c", {"path": "skill://demo"}, None, None, context)
    assert hit.is_error is False
    assert "SKILL MARKDOWN BODY" in hit.text

    miss = await tools["read"].execute("c", {"path": "skill://nope"}, None, None, context)
    assert miss.is_error is True


@pytest.mark.asyncio
async def test_read_missing_skill_path_suggests_protocol(tools, context, tmp_path) -> None:
    result = await _call(
        tools,
        "read",
        {"path": "/tmp/custom/skills/team-workflow/SKILL.md"},
        context,
    )
    assert result.is_error is True
    assert "Path does not exist" in result.text
    assert "Skills are virtual resources loaded via `skill://`" in result.text
    assert "`skill://team-workflow`" in result.text


@pytest.mark.asyncio
async def test_read_missing_plain_path_keeps_plain_error(tools, context, tmp_path) -> None:
    result = await _call(
        tools,
        "read",
        {"path": "nonexistent.txt"},
        context,
    )
    assert result.is_error is True
    assert "Path does not exist" in result.text
    assert "skill://" not in result.text


@pytest.mark.asyncio
async def test_read_skill_url_without_resolver(tmp_path) -> None:
    context = ToolContext(cwd=str(tmp_path), session_id="s")  # no resolver installed
    tools = {t.name: t for t in create_tools(context)}
    result = await tools["read"].execute("c", {"path": "skill://x"}, None, None, context)
    assert result.is_error is True


# ---------------------------------------------------------------------------
# scratchpad://: the session's own scratch area
# ---------------------------------------------------------------------------


def _scratchpad_context(
    tmp_path: Path, *, approval: RecordingApproval | None = None
) -> tuple[_RecordingContext, Path, dict[str, AgentTool]]:
    """A working directory, a session store with a scratchpad root, and a wired context."""
    workspace = tmp_path / "ws"
    workspace.mkdir(exist_ok=True)
    pad = tmp_path / "sessions" / "sess-pad" / "scratchpad"
    recorder = approval or RecordingApproval(True)
    context = _RecordingContext(
        cwd=str(workspace),
        session_id="scratchpad-test",
        scratchpad_dir=str(pad),
        request_approval=recorder,
        recorder=recorder,
    )
    return context, pad, {tool.name: tool for tool in create_tools(context)}


@pytest.mark.asyncio
async def test_scratchpad_roundtrip_write_list_read_range_edit(tmp_path) -> None:
    """The whole protocol through the real tools, asserting the exact result
    text: every operation has to print the RESOLVED ABSOLUTE PATH, which is the
    only thing a shell (and the desktop Files panel) can act on."""
    context, pad, tools = _scratchpad_context(tmp_path)

    created = await tools["write"].execute(
        "c",
        {"path": "scratchpad://perf.md", "content": "alpha\nbeta\ngamma\n"},
        None,
        None,
        context,
    )
    assert created.is_error is False
    # The create receipt also states the LIFETIME: it is the moment a person
    # watching the transcript (or the Files panel) learns a file appeared, and
    # the store is session-scoped, so every file in it was created in this
    # session and this one clause covers all of them. It says the pad SURVIVES
    # RESTARTS and never "deleted with the session": the old wording was read by a
    # measured session as "ephemeral, like a temp directory", and this receipt is
    # the surface that phrase was repeated on most (round 1, R3/Q1).
    assert created.text == (
        f"Created scratchpad://perf.md -> {pad / 'perf.md'} (17 chars)"
        " — kept for this session (survives restarts)."
    )
    # ``details['path']`` and never ``details['url']``: the ``url`` key means
    # "an internal URL the resolver served", which is what compaction's pruning
    # exemption reads.
    assert created.details is not None
    assert created.details["path"] == str(pad / "perf.md")
    assert "url" not in created.details

    listed = await tools["read"].execute("c", {"path": "scratchpad://"}, None, None, context)
    assert listed.is_error is False
    assert listed.text == f"scratchpad:// -> {pad} (1 entry):\nperf.md"
    assert listed.details is not None and listed.details["path"] == str(pad)

    read = await tools["read"].execute("c", {"path": "scratchpad://perf.md"}, None, None, context)
    assert read.is_error is False
    assert read.text == f"scratchpad://perf.md -> {pad / 'perf.md'}\n1| alpha\n2| beta\n3| gamma"
    assert read.details is not None and read.details["path"] == str(pad / "perf.md")

    ranged = await tools["read"].execute(
        "c", {"path": "scratchpad://perf.md", "range": "2-3"}, None, None, context
    )
    assert ranged.is_error is False
    assert ranged.text == f"scratchpad://perf.md -> {pad / 'perf.md'}\n2| beta\n3| gamma"
    assert ranged.details is not None and ranged.details["range"] == "2-3"

    edited = await tools["edit"].execute(
        "c",
        {"path": "scratchpad://perf.md", "old_text": "beta", "new_text": "BETA"},
        None,
        None,
        context,
    )
    assert edited.is_error is False
    assert edited.text == (
        f"Edited scratchpad://perf.md -> {pad / 'perf.md'}: 1 hunk(s), 1 replacement(s) applied."
    )
    assert (pad / "perf.md").read_text(encoding="utf-8") == "alpha\nBETA\ngamma\n"

    # A nested note: the write creates the parent directory, no special case.
    nested = await tools["write"].execute(
        "c", {"path": "scratchpad://run/deep.csv", "content": "a,b\n"}, None, None, context
    )
    assert nested.is_error is False
    assert (
        nested.text == f"Created scratchpad://run/deep.csv -> {pad / 'run' / 'deep.csv'} (4 chars)"
        " — kept for this session (survives restarts)."
    )
    assert (pad / "run" / "deep.csv").read_text(encoding="utf-8") == "a,b\n"

    sub = await tools["read"].execute("c", {"path": "scratchpad://run/"}, None, None, context)
    assert sub.is_error is False
    assert sub.text == f"scratchpad://run/ -> {pad / 'run'} (1 entry):\ndeep.csv"


@pytest.mark.asyncio
async def test_a_scratch_script_is_a_first_class_citizen_of_the_store(tmp_path) -> None:
    """The store holds any TEXT file, not just prose: a one-off script the agent
    writes belongs here as much as a note does. Nothing in the read path may
    assume markdown — the file ladder classifies by content and extension, and a
    shell script arrives as its own numbered body."""
    context, pad, tools = _scratchpad_context(tmp_path)
    script = "#!/bin/sh\nset -eu\necho hello\n"

    created = await tools["write"].execute(
        "c", {"path": "scratchpad://probe.sh", "content": script}, None, None, context
    )
    assert created.is_error is False
    assert (
        created.text == f"Created scratchpad://probe.sh -> {pad / 'probe.sh'} ({len(script)} chars)"
        " — kept for this session (survives restarts)."
    )

    read = await tools["read"].execute("c", {"path": "scratchpad://probe.sh"}, None, None, context)
    assert read.is_error is False
    # The header's absolute path is the thing the agent runs; the body is the
    # file, numbered like any other text.
    assert read.text == (
        f"scratchpad://probe.sh -> {pad / 'probe.sh'}\n" "1| #!/bin/sh\n2| set -eu\n3| echo hello"
    )

    edited = await tools["edit"].execute(
        "c",
        {"path": "scratchpad://probe.sh", "old_text": "echo hello", "new_text": "echo goodbye"},
        None,
        None,
        context,
    )
    assert edited.is_error is False
    assert (pad / "probe.sh").read_text(encoding="utf-8") == "#!/bin/sh\nset -eu\necho goodbye\n"


@pytest.mark.asyncio
async def test_scratchpad_listing_is_a_normal_shape_not_an_error(tmp_path) -> None:
    """A session that has written nothing yet is the ordinary first state, so an
    empty listing is a result that carries the next move."""
    context, pad, tools = _scratchpad_context(tmp_path)

    empty = await tools["read"].execute("c", {"path": "scratchpad://"}, None, None, context)
    assert empty.is_error is False
    assert empty.text == (
        f"scratchpad:// -> {pad} (0 entries):\n"
        '(nothing here yet; write one with write(path="scratchpad://name.md", content="…"))'
    )
    # Reading is not a mutation: listing an empty root must not create it.
    assert not pad.exists()

    dotted = await tools["read"].execute("c", {"path": "scratchpad://."}, None, None, context)
    assert dotted.is_error is False
    # Same listing, with the URL echoed as typed (the header names the address
    # the caller used, followed by where it resolved).
    assert dotted.text == empty.text.replace("scratchpad:// ->", "scratchpad://. ->")


@pytest.mark.asyncio
async def test_scratchpad_listing_skips_dotfiles_it_would_refuse_to_read(tmp_path) -> None:
    """Advertising a name the parser refuses is the own-goal the skill
    protocol's docstring warns about, so the lister and the grammar agree."""
    context, pad, tools = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True)
    (pad / "visible.md").write_text("x\n", encoding="utf-8")
    (pad / ".hidden").write_text("x\n", encoding="utf-8")

    listed = await tools["read"].execute("c", {"path": "scratchpad://"}, None, None, context)
    assert "visible.md" in listed.text
    assert ".hidden" not in listed.text

    refused = await tools["read"].execute(
        "c", {"path": "scratchpad://.hidden"}, None, None, context
    )
    assert refused.is_error is True
    assert "dotfiles are not listed and cannot be read" in refused.text


@pytest.mark.asyncio
async def test_a_long_note_uses_the_file_ladder_not_the_internal_shaper(tmp_path) -> None:
    """A note is a FILE, not a packaged document. It gets ``READ_LINE_CAP`` plus
    ``_clamp_file_body`` and NO spill entry — the file itself is the store, so a
    handle pointing back into it would be pure indirection. The guide/skill
    shaper (``INTERNAL_READ_LIMIT`` + heading outline + spill) is for bodies that
    are re-readable from a packaged catalog, and must not be reached here."""
    context, pad, tools = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True)
    (pad / "big.md").write_text(
        "".join(f"line {index}\n" for index in range(builtin.READ_LINE_CAP + 5)), encoding="utf-8"
    )

    result = await tools["read"].execute("c", {"path": "scratchpad://big.md"}, None, None, context)
    assert result.is_error is False
    assert "more lines in file" in result.text
    assert result.details is not None
    assert "spill" not in result.details
    assert "url" not in result.details


@pytest.mark.asyncio
async def test_a_binary_note_is_refused_with_the_file_binary_error(tmp_path) -> None:
    """The scratchpad is a text contract, so an undeclared binary in the folder is a
    clean refusal naming the path, not a decode error or a mangled body."""
    context, pad, tools = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True)
    (pad / "blob.md").write_bytes(b"\x00\x01\x02binary")

    result = await tools["read"].execute("c", {"path": "scratchpad://blob.md"}, None, None, context)
    assert result.is_error is True
    assert "binary" in result.text.lower()


@pytest.mark.asyncio
async def test_scratchpad_missing_file_names_the_write_call(tmp_path) -> None:
    context, pad, tools = _scratchpad_context(tmp_path)

    missing = await tools["read"].execute(
        "c", {"path": "scratchpad://nope.md"}, None, None, context
    )
    assert missing.is_error is True
    assert missing.text == (
        "Scratchpad file does not exist: scratchpad://nope.md. Write it first with "
        'write(path="scratchpad://nope.md", content="…").'
    )


@pytest.mark.asyncio
async def test_scratchpad_refuse_traversal_absolute_and_directory_targets(tmp_path) -> None:
    """Each refusal is the model's own argument at fault, and none of them may
    touch the disk: ``escape.md`` must not exist anywhere under tmp_path."""
    from local_operator.scratchpad import SCRATCHPAD_NAMESPACE

    context, pad, tools = _scratchpad_context(tmp_path)

    escape = await tools["write"].execute(
        "c", {"path": "scratchpad://../escape.md", "content": "x"}, None, None, context
    )
    assert escape.is_error is True
    assert (
        "Invalid scratchpad URL 'scratchpad://../escape.md': '..' segments are not allowed"
        in escape.text
    )

    absolute = await tools["read"].execute(
        "c", {"path": "scratchpad:///etc/passwd"}, None, None, context
    )
    assert absolute.is_error is True
    assert "absolute paths are not allowed" in absolute.text

    root_write = await tools["write"].execute(
        "c", {"path": "scratchpad://", "content": "x"}, None, None, context
    )
    assert root_write.is_error is True
    assert root_write.text == (
        f"A {SCRATCHPAD_NAMESPACE} URL must name a file, not the folder itself: scratchpad:// "
        f"names {SCRATCHPAD_NAMESPACE}/. Address one file, e.g. 'scratchpad://name.md'; "
        'read(path="scratchpad://") lists what is already there.'
    )

    dir_write = await tools["write"].execute(
        "c", {"path": "scratchpad://run/", "content": "x"}, None, None, context
    )
    assert dir_write.is_error is True
    assert "e.g. 'scratchpad://run/name.md'" in dir_write.text

    assert not list(tmp_path.rglob("escape.md"))


@pytest.mark.asyncio
async def test_scratchpad_refuses_build_output_by_name_through_write_and_edit(tmp_path) -> None:
    """The content policy through the REAL tools, which is the only place the
    wiring is proved: a check that raised correctly but was never called would
    pass every unit test of the check itself and refuse nothing at runtime.

    Each refusal has to be an ``invalid arguments`` result — the model's own
    argument at fault, a different fault from a machine failure — and it has to
    name where the material belongs, because that alternative is what the next
    call acts on. ``write`` and ``edit`` are driven separately because they
    share one resolver and diverge on the size arm only.
    """
    context, pad, tools = _scratchpad_context(tmp_path)

    segment = await tools["write"].execute(
        "c",
        {"path": "scratchpad://node_modules/x.js", "content": "module.exports = 1\n"},
        None,
        None,
        context,
    )
    assert segment.is_error is True
    assert segment.details is not None and segment.details["__fault"] == "invalid_arguments"
    assert "'node_modules' is a build or dependency directory" in segment.text
    assert "git worktree add" in segment.text
    # The advice is appended by the shared constant rather than restated per arm,
    # so it cannot drift between them — and the caller reads it here.
    assert segment.text.endswith(SCRATCHPAD_ELSEWHERE)

    # The case-varied spelling of the same directory, which on this machine's
    # case-insensitive volume IS the same directory: this is the reviewer's
    # repro, and it is pinned through the tool because that is where it was.
    folded = await tools["write"].execute(
        "c",
        {"path": "scratchpad://NODE_MODULES/x.js", "content": "module.exports = 1\n"},
        None,
        None,
        context,
    )
    assert folded.is_error is True
    assert folded.details is not None and folded.details["__fault"] == "invalid_arguments"
    assert "'NODE_MODULES' is a build or dependency directory" in folded.text

    # The FAMILY arm, which is the whole point of matching a SHAPE: this tree was
    # in no list, and a caller that reaches for it is exactly who the refusal is
    # for. The segment is named as typed, so the message reads as the URL does.
    family = await tools["write"].execute(
        "c",
        {"path": "scratchpad://cmake-build-debug/CMakeCache.txt", "content": "x\n"},
        None,
        None,
        context,
    )
    assert family.is_error is True
    assert family.details is not None and family.details["__fault"] == "invalid_arguments"
    assert "'cmake-build-debug' is a build or dependency directory" in family.text

    # A versioned shared library, whose version rides in the name after the
    # extension — the shape ``Path.suffix`` cannot see, judged here on the real
    # tool so the wiring and the matcher are proved together.
    versioned = await tools["write"].execute(
        "c",
        {"path": "scratchpad://libfoo.so.1.2", "content": "x\n"},
        None,
        None,
        context,
    )
    assert versioned.is_error is True
    assert versioned.details is not None and versioned.details["__fault"] == "invalid_arguments"
    assert "'.so' is a compiled, archived or model artefact" in versioned.text

    suffix = await tools["edit"].execute(
        "c",
        {"path": "scratchpad://runs/model.pt", "old_text": "a", "new_text": "b"},
        None,
        None,
        context,
    )
    assert suffix.is_error is True
    assert suffix.details is not None and suffix.details["__fault"] == "invalid_arguments"
    assert "'.pt' is a compiled, archived or model artefact" in suffix.text
    assert "mktemp -d" in suffix.text

    # The refusal is the model's argument at fault, and none of it reached the
    # disk: no directory was created on the way to saying no.
    assert not (pad / "node_modules").exists()
    assert not (pad / "NODE_MODULES").exists()
    assert not (pad / "runs").exists()
    assert not (pad / "cmake-build-debug").exists()
    assert not (pad / "libfoo.so.1.2").exists()


@pytest.mark.asyncio
async def test_scratchpad_refuses_a_pad_over_its_total_through_write(tmp_path, monkeypatch) -> None:
    """The BACKSTOP end to end, and the arm only the pad's own contents can
    refuse: every name here is ordinary scratch, so nothing but the total can
    say no. It has to arrive as the model's own argument at fault, like the name
    arms, because the fix is a decision about where that material lives rather
    than a machine failure to retry.

    The budget is set from the pad's own ALLOCATED size, which is the walk's unit
    (a sparse file measures 0), so the boundary is exact on any block size.
    """
    context, pad, tools = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True)
    (pad / "bulk.dat").write_bytes(b"x" * 4096)
    budget = (pad / "bulk.dat").stat().st_blocks * 512
    monkeypatch.setattr("local_operator.scratchpad.SCRATCHPAD_TOTAL_BUDGET_BYTES", budget)

    refused = await tools["write"].execute(
        "c", {"path": "scratchpad://x.csv", "content": "a,b\n"}, None, None, context
    )

    assert refused.is_error is True
    assert refused.details is not None and refused.details["__fault"] == "invalid_arguments"
    assert f"{budget:,}-byte ceiling" in refused.text
    assert refused.text.endswith(SCRATCHPAD_ELSEWHERE)
    assert not (pad / "x.csv").exists()

    # The same fixture one name apart: overwriting the file that IS the pad's
    # total is still allowed, because the write REPLACES those bytes rather than
    # adding to them. A pad at the ceiling must stay workable in place.
    replaced = await tools["write"].execute(
        "c", {"path": "scratchpad://bulk.dat", "content": "small\n"}, None, None, context
    )
    assert replaced.is_error is False
    assert (pad / "bulk.dat").read_text() == "small\n"


@pytest.mark.asyncio
async def test_scratchpad_write_appends_the_soft_crossing_advisory(tmp_path, monkeypatch) -> None:
    """The real write receipt carries exactly one advisory line on the crossing."""
    context, pad, tools = _scratchpad_context(tmp_path)
    monkeypatch.setattr("local_operator.scratchpad.SCRATCHPAD_TOTAL_BUDGET_BYTES", 4096)
    content = "x" * 3072

    result = await tools["write"].execute(
        "c", {"path": "scratchpad://notes.md", "content": content}, None, None, context
    )

    assert result.is_error is False
    assert result.text == (
        f"Created scratchpad://notes.md -> {pad / 'notes.md'} ({len(content)} chars)"
        " — kept for this session (survives restarts).\n"
        "[scratch] The pad is 75% full (1,024 bytes left) — remove the biggest file "
        "first; build/dependency trees belong in a git worktree, not the pad."
    )
    assert result.text.count("[scratch] ") == 1
    assert (pad / "notes.md").read_text(encoding="utf-8") == content


@pytest.mark.asyncio
async def test_scratchpad_overwrites_above_the_soft_threshold_do_not_nag_again(
    tmp_path, monkeypatch
) -> None:
    """An existing large file is already IN the pad-before total.

    The first write really crosses (0% to 80%) and advises once. A same-size
    edit and an identical-content rewrite then stay silent: excluding the old
    file for the hard cap must not make either look like a fresh 0% to 80% cross.
    """
    context, pad, tools = _scratchpad_context(tmp_path)
    monkeypatch.setattr("local_operator.scratchpad.SCRATCHPAD_TOTAL_BUDGET_BYTES", 10240)
    content = "x" * 8191 + "z"

    crossed = await tools["write"].execute(
        "c", {"path": "scratchpad://large.md", "content": content}, None, None, context
    )

    target = pad / "large.md"
    assert crossed.is_error is False
    assert crossed.text.count("[scratch] ") == 1
    assert "The pad is 80% full (2,048 bytes left)" in crossed.text
    assert target.stat().st_blocks * 512 >= 8192

    updated = "x" * 8191 + "y"
    edited = await tools["edit"].execute(
        "c",
        {"path": "scratchpad://large.md", "old_text": "z", "new_text": "y"},
        None,
        None,
        context,
    )

    assert edited.is_error is False
    assert "[scratch] " not in edited.text
    assert target.read_text(encoding="utf-8") == updated

    rewritten = await tools["write"].execute(
        "c", {"path": "scratchpad://large.md", "content": updated}, None, None, context
    )

    assert rewritten.is_error is False
    assert "[scratch] " not in rewritten.text
    assert target.read_text(encoding="utf-8") == updated


@pytest.mark.asyncio
async def test_scratchpad_edit_appends_the_measured_soft_crossing_advisory(
    tmp_path, monkeypatch
) -> None:
    """The edit receipt uses the FINAL payload's crossing, not its size-less preflight."""
    context, pad, tools = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True)
    target = pad / "notes.md"
    target.write_text("seed\n", encoding="utf-8")
    # The existing file's allocated block is part of pad-before: 4,096 / 8,192
    # starts at 50%, so the final 6,144-byte payload still tests the 75% crossing.
    monkeypatch.setattr("local_operator.scratchpad.SCRATCHPAD_TOTAL_BUDGET_BYTES", 8192)
    replacement = "x" * 6144

    result = await tools["edit"].execute(
        "c",
        {"path": "scratchpad://notes.md", "old_text": "seed\n", "new_text": replacement},
        None,
        None,
        context,
    )

    assert result.is_error is False
    assert result.text == (
        f"Edited scratchpad://notes.md -> {target}: 1 hunk(s), 1 replacement(s) applied.\n"
        "[scratch] The pad is 75% full (2,048 bytes left) — remove the biggest file "
        "first; build/dependency trees belong in a git worktree, not the pad."
    )
    assert result.text.count("[scratch] ") == 1
    assert result.details is not None and "_scratchpad_advisory" not in result.details
    assert target.read_text(encoding="utf-8") == replacement


@pytest.mark.asyncio
async def test_scratchpad_refuses_a_payload_over_the_write_ceiling(tmp_path) -> None:
    """The SIZE arm, end to end, because it is the one arm that depends on a
    value computed at the call site rather than on the name. A ceiling that is
    only unit-tested through ``check_scratchpad_write`` would leave the wiring
    — ``len(content.encode("utf-8"))`` at the ``write`` handler — unproved.
    """
    context, pad, tools = _scratchpad_context(tmp_path)

    refused = await tools["write"].execute(
        "c",
        {"path": "scratchpad://dump.csv", "content": "x" * (SCRATCHPAD_MAX_WRITE_BYTES + 1)},
        None,
        None,
        context,
    )

    assert refused.is_error is True
    assert refused.details is not None and refused.details["__fault"] == "invalid_arguments"
    assert str(SCRATCHPAD_MAX_WRITE_BYTES) in refused.text
    assert not (pad / "dump.csv").exists()


@pytest.mark.asyncio
async def test_scratchpad_still_writes_ordinary_scratch_with_the_same_fixture(tmp_path) -> None:
    """The same fixture and the same call, one name apart: the policy must not
    have cost the pad the writes it exists for. Without this the refusal tests
    would pass against a resolver that refused everything.
    """
    context, pad, tools = _scratchpad_context(tmp_path)

    created = await tools["write"].execute(
        "c",
        {"path": "scratchpad://notes.md", "content": "still scratch\n"},
        None,
        None,
        context,
    )

    assert created.is_error is False
    assert created.text == (
        f"Created scratchpad://notes.md -> {pad / 'notes.md'} (14 chars)"
        # The receipt's lifetime clause is the advisory's wording (adopted by
        # this branch on rebase): the pad is session-SCOPED and rides out a
        # restart, and "deleted with the session" was read by a measured session
        # as meaning "like a temp directory" (2026-09-22).
        " — kept for this session (survives restarts)."
    )

    # The negatives that must survive the shape rule, through the tool: a name
    # that merely BEGINS with a refused token is scratch, and it is the case a
    # rule that matched a substring would have taken away.
    contained = await tools["write"].execute(
        "c",
        {"path": "scratchpad://node_modules-notes.md", "content": "why it is big\n"},
        None,
        None,
        context,
    )
    assert contained.is_error is False
    assert (pad / "node_modules-notes.md").read_text() == "why it is big\n"

    # ...and neither does a LEAF that merely begins with a token followed by a
    # file TYPE (M1): `out.json` is data work, while `out/` is the directory the
    # rule is about.
    leaf = await tools["write"].execute(
        "c", {"path": "scratchpad://out.json", "content": "{\n}\n"}, None, None, context
    )
    assert leaf.is_error is False
    assert (pad / "out.json").read_text() == "{\n}\n"
    assert (pad / "notes.md").read_text(encoding="utf-8") == "still scratch\n"


@pytest.mark.asyncio
async def test_scratchpad_reads_are_not_gated_so_an_old_pad_can_be_cleaned_up(tmp_path) -> None:
    """Reads are deliberately OUTSIDE the policy, and this pins it. Pads written
    before the rule are full of exactly the refused names — ``bash`` can put a
    build tree in the pad with no check at all — and the agent cleaning one up
    needs to read it. A gate on ``read`` would leave that litter listed by a
    shell ``ls`` but unreadable through the scheme that is meant to be the way in.
    """
    context, pad, tools = _scratchpad_context(tmp_path)
    litter = pad / "node_modules"
    litter.mkdir(parents=True)
    (litter / "x.js").write_text("module.exports = 1\n", encoding="utf-8")

    listed = await tools["read"].execute(
        "c", {"path": "scratchpad://node_modules/"}, None, None, context
    )
    assert listed.is_error is False
    assert "x.js" in listed.text

    read = await tools["read"].execute(
        "c", {"path": "scratchpad://node_modules/x.js"}, None, None, context
    )
    assert read.is_error is False
    assert "module.exports = 1" in read.text


@pytest.mark.asyncio
async def test_a_path_argument_carrying_a_stranger_scheme_creates_nothing(tmp_path) -> None:
    """The silent-littering defect: without a refusal, a path argument carrying a
    scheme this tool does not own falls through to the workspace resolver, which
    reads it as a RELATIVE path — so ``notes://x.py`` (a model's habit, or a typo
    for ``scratchpad://``) created a literal ``notes:`` directory inside the
    user's working directory, with no approval, because a fresh path inside the
    workspace looks ordinary. A scheme is a claim about a namespace, so an
    unrecognised one is refused instead of reinterpreted.
    """
    context, pad, tools = _scratchpad_context(tmp_path)
    stranger = "notes://x.py"

    write = await tools["write"].execute(
        "c", {"path": stranger, "content": "print('hi')\n"}, None, None, context
    )
    assert write.is_error is True
    assert "notes:// is not a scheme write can resolve" in write.text
    assert "scratchpad://" in write.text

    edit = await tools["edit"].execute(
        "c", {"path": stranger, "old_text": "a", "new_text": "b"}, None, None, context
    )
    assert edit.is_error is True
    assert "notes:// is not a scheme edit can resolve" in edit.text

    # grep walks a directory, so the same argument would have walked
    # ``<cwd>/notes:/x.py``.
    grep = await tools["grep"].execute("c", {"pattern": "x", "path": stranger}, None, None, context)
    assert grep.is_error is True
    # ``grep`` serves no scheme at all, so its refusal is the PATH-shaped one.
    assert "notes:// is a URL, and grep takes only filesystem paths" in grep.text

    # The point of the test: nothing anywhere on disk, under any spelling.
    assert not (tmp_path / "notes:").exists()
    assert not (tmp_path / "ws" / "notes:").exists()
    assert not list(tmp_path.rglob("notes*"))


@pytest.mark.asyncio
async def test_lsp_refuses_a_scheme_path_instead_of_reporting_it_missing(tmp_path) -> None:
    """``lsp`` is a DEFAULT tool with a ``path`` parameter and was the one the
    round-1 sweep missed (round 2, D6). Unguarded, ``path="scratchpad://probe.py"``
    resolved as the relative ``<cwd>/scratchpad:/probe.py`` and answered "Path does
    not exist" for a file that IS there — the misleading answer ``grep`` and
    ``glob`` refuse, reached by this feature's own flow (write a scratch script,
    then analyse it). Read-only, so nothing was ever at risk of being written —
    the wrong ANSWER is the defect."""
    from local_operator.tools.lsp import build_lsp_tool

    if build_lsp_tool() is None:
        pytest.skip("jedi is not installed, so the lsp tool is not advertised")
    context, pad, tools = _scratchpad_context(tmp_path)

    scratchpad = await tools["lsp"].execute(
        "c", {"action": "symbols", "path": "scratchpad://probe.py"}, None, None, context
    )
    assert scratchpad.is_error is True
    assert scratchpad.text.startswith("scratchpad:// is a URL, and lsp takes only filesystem paths")
    assert "Path does not exist" not in scratchpad.text

    stranger = await tools["lsp"].execute(
        "c", {"action": "symbols", "path": "notes://probe.py"}, None, None, context
    )
    assert stranger.is_error is True
    assert "notes:// is a URL, and lsp takes only filesystem paths" in stranger.text

    assert not (tmp_path / "ws" / "scratchpad:").exists()
    assert not (tmp_path / "ws" / "notes:").exists()


@pytest.mark.asyncio
async def test_a_scheme_inside_a_scratchpad_url_is_refused_by_all_three_tools(tmp_path) -> None:
    """The grammar's own seam (round 2, Q6): containment held, but a URL inside a
    URL used to be accepted and landed as ``<root>/notes:/x``. One condition in the
    parser closes it for read, write AND edit — they share the parser, so this is a
    single fix with three callers, not three fixes."""
    context, pad, tools = _scratchpad_context(tmp_path)

    results = [
        await tools["write"].execute(
            "c", {"path": "scratchpad://notes://x", "content": "hi"}, None, None, context
        ),
        await tools["read"].execute("c", {"path": "scratchpad://notes://x"}, None, None, context),
        await tools["edit"].execute(
            "c",
            {"path": "scratchpad://notes://x", "old_text": "a", "new_text": "b"},
            None,
            None,
            context,
        ),
    ]
    for result in results:
        assert result.is_error is True
        assert "'notes://' is a URL, not a file name" in result.text
        assert result.details is not None and result.details["__fault"] == "invalid_arguments"
    # Nothing materialised, under any spelling: no `notes:` directory anywhere.
    assert not list(tmp_path.rglob("notes:*"))
    assert not pad.exists()


@pytest.mark.asyncio
async def test_globs_refusal_prescribes_a_route_glob_can_take(tmp_path) -> None:
    """The shared remedy ("pass the absolute path read prints") is a dead end for
    ``glob``: its patterns are relative to the working directory and an absolute
    pattern is refused (round 2, Q7). Proved by taking the route the old message
    prescribed and watching this tool refuse it."""
    context, pad, tools = _scratchpad_context(tmp_path)
    await tools["write"].execute(
        "c", {"path": "scratchpad://perf.md", "content": "x\n"}, None, None, context
    )

    refused = await tools["glob"].execute(
        "c", {"pattern": "scratchpad://*.md"}, None, None, context
    )
    assert refused.is_error is True
    # glob DOES take an absolute base now, so the remedy offers it as a directory
    # (QA round 1, Q3) instead of claiming glob cannot reach the scratch area.
    assert "list the scratch area with glob(path=" in refused.text
    assert "or search inside the file with grep(" in refused.text

    # The route this tool CAN honour, end to end: read it (which prints the path),
    # then grep that path.
    read = await tools["read"].execute("c", {"path": "scratchpad://perf.md"}, None, None, context)
    assert read.is_error is False
    grep = await tools["grep"].execute(
        "c", {"pattern": "x", "path": str(pad / "perf.md")}, None, None, context
    )
    assert grep.is_error is False


@pytest.mark.asyncio
async def test_glob_refuses_a_scheme_pattern_instead_of_matching_nothing(tmp_path) -> None:
    """``glob`` resolves no scheme either: a ``scratchpad://*.md`` pattern can
    only ever match nothing, and "No paths matched" reads as "the file is not
    there" rather than "this tool cannot be addressed that way". Nothing is at
    risk of being written here — glob only reads — but the ANSWER was wrong, so
    it gets the same refusal as the other path-taking tools."""
    context, pad, tools = _scratchpad_context(tmp_path)

    result = await tools["glob"].execute("c", {"pattern": "scratchpad://*.md"}, None, None, context)
    assert result.is_error is True
    assert "glob takes only filesystem paths" in result.text
    assert "No paths matched" not in result.text


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", ["glob", "grep"])
@pytest.mark.parametrize(
    ("url", "expected", "scratch_remedy"),
    [
        ("skill://foo/*", 'read(path="skill://foo")', False),
        ("spill://abc123", 'read(path="spill://abc123?q=<regex>")', False),
        ("scratchpad://*.md", 'read(path="scratchpad://<name>")', True),
    ],
    ids=["skill", "spill", "scratchpad"],
)
async def test_the_scheme_refusal_remedy_fits_the_scheme(
    tmp_path, tool, url, expected, scratch_remedy
) -> None:
    """The redirect names the call that serves THAT scheme (QA round 2 N1 on
    #2982): ``glob skill://foo/*`` used to be told to read a scratchpad file, a
    route that cannot lead to a skill. Scratchpad keeps the existing remedy."""
    context, _pad, tools = _scratchpad_context(tmp_path)
    args = {"pattern": url} if tool == "glob" else {"pattern": "x", "path": url}

    result = await tools[tool].execute("c", args, None, None, context)
    assert result.is_error is True
    assert f"{tool} takes only filesystem paths" in result.text
    assert expected in result.text, result.text
    assert ("scratchpad://<name>" in result.text) is scratch_remedy, result.text


@pytest.mark.asyncio
async def test_a_drive_shaped_argument_is_refused_and_that_is_disclosed(tmp_path) -> None:
    """``C://x.txt`` is refused as scheme ``C`` (review round 1, R5).

    The finding asked whether that breaks anything real. Nothing in the suite —
    or in the two files the Windows CI job runs — hands a path-taking tool a
    ``C://`` argument, and a Windows drive path is written ``C:\\x.txt``, which
    contains no ``://`` and is not touched by this rule. So the refusal stands,
    stated here rather than special-cased: a drive-letter allowance would be a
    second spelling of "scheme" for one platform to save nothing.
    """
    context, pad, tools = _scratchpad_context(tmp_path)

    result = await tools["write"].execute(
        "c", {"path": "C://tmp/x.txt", "content": "x"}, None, None, context
    )
    assert result.is_error is True
    assert "C:// is not a scheme write can resolve" in result.text
    assert not (tmp_path / "ws" / "C:").exists()
    assert not (tmp_path / "ws" / ("C:" + os.sep)).exists()


@pytest.mark.asyncio
async def test_the_scheme_refusal_leaves_ordinary_odd_paths_alone(tmp_path) -> None:
    """The guard keys on ``://``, not on a colon: a POSIX filename may contain a
    colon (``a:b.txt``), and refusing those would break real paths."""
    context, pad, tools = _scratchpad_context(tmp_path)

    colon = await tools["write"].execute(
        "c", {"path": "a:b.txt", "content": "x"}, None, None, context
    )
    assert colon.is_error is False
    assert (tmp_path / "ws" / "a:b.txt").exists()


@pytest.mark.asyncio
async def test_scratchpad_read_and_write_never_prompt_but_an_outside_read_still_does(
    tmp_path,
) -> None:
    """Constraint: a note lives outside the workspace by construction, so the
    ``[outside workspace]`` escalation would be false here — while a genuine
    escape from the workspace must still ask, and a denial must still refuse."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("hush\n", encoding="utf-8")

    context, pad, tools = _scratchpad_context(tmp_path)
    await tools["write"].execute(
        "c", {"path": "scratchpad://perf.md", "content": "x\n"}, None, None, context
    )
    await tools["read"].execute("c", {"path": "scratchpad://perf.md"}, None, None, context)
    await tools["edit"].execute(
        "c", {"path": "scratchpad://perf.md", "old_text": "x", "new_text": "y"}, None, None, context
    )
    assert context.recorder.requests == []

    denied, _, denied_tools = _scratchpad_context(tmp_path, approval=RecordingApproval(False))
    blocked = await denied_tools["read"].execute(
        "c", {"path": "../outside/secret.txt"}, None, None, denied
    )
    assert denied.recorder.requests[0][0] == "read"
    assert denied.recorder.requests[0][1].startswith("[outside workspace] ")
    assert blocked.is_error is True


@pytest.mark.asyncio
async def test_scratchpad_without_a_scratchpad_root_is_unavailable_and_never_reaches_the_resolver(
    tmp_path,
) -> None:
    """A host with no session (a bare loop, a ``--train`` agent directory) must
    say so through all three tools, and must not fall through to the
    internal-URL resolver — whose answer would be "the resolver does not handle
    this URL", which misdirects the model toward retrying the URL."""
    calls: list[str] = []

    def resolver(url: str) -> str | None:
        calls.append(url)
        return None

    context = ToolContext(cwd=str(tmp_path), session_id="s", resolve_internal_url=resolver)
    tools = {tool.name: tool for tool in create_tools(context)}

    from local_operator.scratchpad import SCRATCHPAD_UNAVAILABLE

    results = [
        await tools["read"].execute("c", {"path": "scratchpad://"}, None, None, context),
        await tools["write"].execute(
            "c", {"path": "scratchpad://x.md", "content": "y"}, None, None, context
        ),
        await tools["edit"].execute(
            "c",
            {"path": "scratchpad://x.md", "old_text": "a", "new_text": "b"},
            None,
            None,
            context,
        ),
    ]
    for result in results:
        assert result.is_error is True
        assert result.text == SCRATCHPAD_UNAVAILABLE
    assert calls == []
    # Nothing was created for a host that has no session to create it under.
    assert not list(tmp_path.rglob("scratchpad"))


@pytest.mark.asyncio
async def test_scratchpad_never_calls_the_internal_resolver(tmp_path) -> None:
    """A scratchpad read that only asserted success would pass with the branch
    in the WRONG place if the resolver were also made scratchpad-aware, so the
    assertion is a COUNT of resolver calls."""
    calls: list[str] = []

    def resolver(url: str) -> str | None:
        calls.append(url)
        return "resolved"

    pad = tmp_path / "sessions" / "s" / "scratchpad"
    context = ToolContext(
        cwd=str(tmp_path),
        session_id="s",
        scratchpad_dir=str(pad),
        resolve_internal_url=resolver,
    )
    tools = {tool.name: tool for tool in create_tools(context)}

    await tools["read"].execute("c", {"path": "scratchpad://"}, None, None, context)
    await tools["write"].execute(
        "c", {"path": "scratchpad://a.md", "content": "x"}, None, None, context
    )
    assert calls == []

    still_resolved = await tools["read"].execute("c", {"path": "skill://demo"}, None, None, context)
    assert calls == ["skill://demo"]
    assert still_resolved.text == "resolved"


@pytest.mark.asyncio
async def test_a_tool_that_serves_no_scheme_refuses_scratchpad_itself(tmp_path) -> None:
    """The refusal is PER TOOL, and the bug it fixes was reached by following the
    tool's own advice: the guard used to exempt ``scratchpad://`` for every
    caller, so ``grep path=scratchpad://perf.md`` was allowed through and read
    ``<cwd>/scratchpad:/perf.md``, while the browser's screenshot WROTE
    ``<cwd>/scratchpad:/shot.png`` and reported success. Neither tool can resolve
    a scheme; both must refuse one, and the refusal must name the path route out
    (read it with the scheme, pass the absolute path that prints)."""
    context, pad, tools = _scratchpad_context(tmp_path)

    grep = await tools["grep"].execute(
        "c", {"pattern": "x", "path": "scratchpad://perf.md"}, None, None, context
    )
    assert grep.is_error is True
    assert grep.text.startswith("scratchpad:// is a URL, and grep takes only filesystem paths")
    assert 'read(path="scratchpad://<name>")' in grep.text
    # NOT the old, false promise that grep takes the scheme.
    assert "The one URL scheme grep takes" not in grep.text

    shot = await builtin._browser_screenshot("c", "surface-1", "scratchpad://shot.png", context)
    assert shot.is_error is True
    assert "browser takes only filesystem paths" in shot.text

    assert not (tmp_path / "ws" / "scratchpad:").exists()
    assert not list(tmp_path.rglob("scratchpad*"))


@pytest.mark.asyncio
async def test_the_bridge_screenshot_refuses_a_scheme_url_too(tmp_path, monkeypatch) -> None:
    """The extension host reaches its own path branch (the tool keeps path
    resolution, PNG validation and write approval in Python), so the refusal has
    to cover it as well — one host fixed and one host left writing is the same
    bug with a narrower trigger."""
    from local_operator.harness.types import BrowserSurface

    async def fake_call(tool_call_id, action, params, *, surface="", client=None):
        return {"data": base64.b64encode(b"\x89PNG\r\n\x1a\n").decode()}, None

    monkeypatch.setattr(builtin, "_bridge_call", fake_call)
    surface = BrowserSurface()
    surface.surface_id = "bridge:9:nonce"
    context, pad, _tools = _scratchpad_context(tmp_path)

    result = await builtin._bridge_action(
        "t",
        surface,
        "screenshot",
        builtin.BrowserParams(action="screenshot", path="scratchpad://shot.png"),
        context,
    )
    assert result.is_error is True
    assert "browser takes only filesystem paths" in result.text
    assert not (tmp_path / "ws" / "scratchpad:").exists()
    assert not list(tmp_path.rglob("*.png"))


@pytest.mark.asyncio
async def test_a_scratchpad_name_that_cannot_resolve_is_the_models_error(tmp_path) -> None:
    """``Path.resolve()`` raises ``ValueError`` for a NUL byte, which the parser
    did not fold into its own error: the call came back as
    "Tool 'read' failed unexpectedly:" with a traceback and an EXECUTION fault,
    i.e. a malformed argument (the model's fault) reported as a broken machine."""
    context, pad, tools = _scratchpad_context(tmp_path)
    results = [
        await tools["read"].execute("c", {"path": "scratchpad://a%00b"}, None, None, context),
        await tools["write"].execute(
            "c", {"path": "scratchpad://a%00b", "content": "x"}, None, None, context
        ),
        await tools["edit"].execute(
            "c",
            {"path": "scratchpad://a%00b", "old_text": "a", "new_text": "b"},
            None,
            None,
            context,
        ),
    ]
    for result in results:
        assert result.is_error is True
        assert "Invalid scratchpad URL 'scratchpad://a%00b': cannot be resolved" in result.text
        assert "failed unexpectedly" not in result.text
        assert result.details is not None
        assert result.details["__fault"] == "invalid_arguments"
    assert not pad.exists()


@pytest.mark.asyncio
async def test_an_upper_case_scheme_is_told_which_case_to_use(tmp_path) -> None:
    """The tools dispatch on the typed prefix (case-sensitive) while the parser
    compares the scheme urlsplit lower-cases, so ``SCRATCHPAD://x`` used to be
    refused as a STRANGER scheme. One rule now: dispatch is case-insensitive and
    the parser is where the spelling is corrected."""
    context, pad, tools = _scratchpad_context(tmp_path)

    result = await tools["read"].execute("c", {"path": "SCRATCHPAD://perf.md"}, None, None, context)
    assert result.is_error is True
    assert "the scheme must be written exactly 'scratchpad://'" in result.text
    assert "is not a scheme read can resolve" not in result.text


@pytest.mark.asyncio
async def test_a_file_named_as_a_directory_is_not_reported_as_an_empty_listing(tmp_path) -> None:
    """``read scratchpad://perf.md/`` says "directory" and the disk says file.
    Listing it answered "0 entries … nothing here yet" for a file the caller can
    plainly see, which reads as data loss."""
    context, pad, tools = _scratchpad_context(tmp_path)
    await tools["write"].execute(
        "c", {"path": "scratchpad://perf.md", "content": "x\n"}, None, None, context
    )

    result = await tools["read"].execute(
        "c", {"path": "scratchpad://perf.md/"}, None, None, context
    )
    assert result.is_error is True
    assert "names a directory, but it is a file" in result.text
    assert "0 entries" not in result.text


@pytest.mark.asyncio
async def test_an_encoded_separator_lists_the_directory_it_names(tmp_path) -> None:
    """``scratchpad://run%2F`` IS the directory URL: the marker is in the
    unquoted string, and reading it off the quoted one sent the caller to a
    file that does not exist."""
    context, pad, tools = _scratchpad_context(tmp_path)
    await tools["write"].execute(
        "c", {"path": "scratchpad://run/deep.csv", "content": "a,b\n"}, None, None, context
    )

    result = await tools["read"].execute("c", {"path": "scratchpad://run%2F"}, None, None, context)
    assert result.is_error is False
    assert result.text == f"scratchpad://run%2F -> {pad / 'run'} (1 entry):\ndeep.csv"


@pytest.mark.asyncio
async def test_an_oversized_scratchpad_read_continues_with_the_url_form(tmp_path) -> None:
    """The continuation hint is a CALL the model will make, so it has to be one
    that costs nothing: the absolute scratchpad path is outside the workspace and
    therefore a read the approval gate escalates, while the same continuation
    written as ``scratchpad://big.md`` asks nothing. The result still prints the
    absolute path — that is what the shell and the Files panel need."""
    context, pad, tools = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True)
    (pad / "big.md").write_text(("x" * 3_000 + "\n") * 5, encoding="utf-8")

    result = await tools["read"].execute("c", {"path": "scratchpad://big.md"}, None, None, context)
    assert result.is_error is False
    assert result.text.startswith(f"scratchpad://big.md -> {pad / 'big.md'}\n")
    assert 'read(path="scratchpad://big.md", range="' in result.text
    assert f'read(path="{pad / "big.md"}"' not in result.text


@pytest.mark.asyncio
async def test_an_over_limit_scratchpad_listing_still_spills_and_names_its_folder(
    tmp_path,
) -> None:
    """A listing goes through the spill clamp like every other read outcome, and
    the header must survive the clamp: it carries the resolved folder, which is
    the only addressable form of a directory the agent has."""
    context, pad, tools = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True)
    for index in range(240):
        (pad / f"file-{index:03d}-{'x' * 40}.md").write_text("x\n", encoding="utf-8")

    result = await tools["read"].execute("c", {"path": "scratchpad://"}, None, None, context)
    assert result.is_error is False
    assert result.text.startswith(f"scratchpad:// -> {pad} (240 entries):")
    assert "SAVED" in result.text
    assert 'read(path="spill://' in result.text
    assert result.details is not None and result.details["path"] == str(pad)


@pytest.mark.asyncio
async def test_only_the_create_receipt_states_the_lifetime(tmp_path) -> None:
    """The lifetime is a person's concern and it is stated ONCE per file, on the
    receipt that announces the file — the store is session-scoped, so every file
    in it was created in this session and an overwrite or an edit would only
    restate what the create already said."""
    context, pad, tools = _scratchpad_context(tmp_path)
    first = await tools["write"].execute(
        "c", {"path": "scratchpad://perf.md", "content": "a\n"}, None, None, context
    )
    assert first.text == (
        f"Created scratchpad://perf.md -> {pad / 'perf.md'} (2 chars)"
        " — kept for this session (survives restarts)."
    )

    again = await tools["write"].execute(
        "c", {"path": "scratchpad://perf.md", "content": "b\n"}, None, None, context
    )
    assert again.text == f"Overwrote scratchpad://perf.md -> {pad / 'perf.md'} (2 chars)."

    edited = await tools["edit"].execute(
        "c", {"path": "scratchpad://perf.md", "old_text": "b", "new_text": "c"}, None, None, context
    )
    assert edited.text == (
        f"Edited scratchpad://perf.md -> {pad / 'perf.md'}: 1 hunk(s), 1 replacement(s) applied."
    )

    # A plain file in the workspace is not session-scoped and says nothing.
    plain = await tools["write"].execute(
        "c", {"path": "report.md", "content": "a\n"}, None, None, context
    )
    assert "kept for this session" not in plain.text


@pytest.mark.asyncio
async def test_reads_unresolvable_url_names_the_remedy(tmp_path) -> None:
    """The catch-all answered "the resolver does not handle this URL" (or "no
    resolver is available") and stopped there — a statement about the harness
    rather than about what to do next."""
    context, _, tools = _scratchpad_context(tmp_path)
    remedy = "read takes a filesystem path, or one of its own internal URLs"

    no_resolver = await tools["read"].execute("c", {"path": "notes://perf.md"}, None, None, context)
    assert no_resolver.is_error is True
    assert "no internal URL resolver is available" in no_resolver.text
    assert remedy in no_resolver.text

    def resolver(_url: str) -> str | None:
        return None

    with_resolver = ToolContext(cwd=str(tmp_path), session_id="s", resolve_internal_url=resolver)
    other_tools = {tool.name: tool for tool in create_tools(with_resolver)}
    unanswered = await other_tools["read"].execute(
        "c", {"path": "notes://perf.md"}, None, None, with_resolver
    )
    assert unanswered.is_error is True
    assert "the resolver does not handle this URL" in unanswered.text
    assert remedy in unanswered.text


@pytest.mark.asyncio
async def test_an_edit_of_a_missing_plain_file_names_the_next_call(tmp_path) -> None:
    """``read`` names the write that creates a missing file; ``edit`` — the tool
    that most often meets a file that does not exist yet — did not."""
    context, _, tools = _scratchpad_context(tmp_path)

    result = await tools["edit"].execute(
        "c", {"path": "missing.md", "old_text": "a", "new_text": "b"}, None, None, context
    )
    assert result.is_error is True
    assert "File does not exist" in result.text
    assert 'write(path="' in result.text


# ---------------------------------------------------------------------------
# scratchpad:// — the temp-root nudge
# ---------------------------------------------------------------------------
#
# The measured incident these cover: a session doing image work wrote its
# generator to /tmp/lopost.py and its render passes under
# `mktemp -d /tmp/lopost-XXXXXX`, and nothing at the moment of the write said
# otherwise — the rule lived only in system.md, which never fires there.


def _point_the_nudge_at(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    """Aim ``_temp_scratch_hint`` at a temp root the TEST owns.

    ``_temp_scratch_roots`` is a function precisely so this is possible: the
    alternative is writing into the machine's real ``$TMPDIR`` or ``/tmp``,
    which is shared with every other process on the host and (under /tmp) is
    pruned on a three-day clock.
    """
    monkeypatch.setattr(
        builtin,
        "_temp_scratch_roots",
        lambda: ((root.resolve(), "the test's own reason"),),
    )


def _nudge_line(target: Path) -> str:
    """The exact one line the nudge appends, so the assertion cannot drift.

    Takes the TARGET only, because the TARGET is the path the line carries —
    named once, as the subject the reason clauses hang off. The store's own root
    is deliberately not in the sentence: D3 dropped it as redundant with the
    ``where`` receipt a successful scratchpad write already prints and with the
    ``write``/``edit`` descriptions, so a helper that took it would be pinning a
    value the line no longer carries.
    """
    return (
        f"[scratch] Your own scratch belongs in scratchpad:// — {target.resolve()} "
        f"sits directly under a temp root: the test's own reason."
    )


#: The tool card's painted output lane at a 100-column terminal.
#: ``_append_output_body`` computes it as ``width - 2 - tool_card.OUTPUT_INDENT``
#: from the card's INNER width — the value ``_build_row`` works in, already
#: reduced by the transcript's padding — which the design round measured at 96
#: cells inside a 100-column frame, leaving 92. A longer line is CUT TAIL-FIRST
#: (``truncate_cells``) and never reflows. The STRICTER reading is taken on
#: purpose: a reader who derives 96 from the terminal width alone still passes
#: the property asserted below, and a lane estimate that is too generous is the
#: one that would let the regression through.
_CARD_LANE_CELLS_AT_100_COLS = 92


@pytest.mark.asyncio
async def test_the_nudge_names_the_store_inside_the_cards_tail_truncation(
    tmp_path, monkeypatch
) -> None:
    """D1, pinned as a PROPERTY: the card cuts a long line tail-first, so the
    sentence's order decides whether the operator can act on it at all.

    The first draft put the resolved target first and the remedy last, which put
    ``scratchpad://`` far outside the lane at EVERY width — unreachable, so the
    line said nothing in the only surface a person reads. This asserts what the
    regression would break: the lane-clipped line still names the store. Two path
    lengths, because the length is what moved the remedy out of reach before:
    with the remedy FIRST, its cell position does not depend on the path at all.
    """
    # Local import: ``tool_card`` pulls Textual in and this module is not a TUI
    # test — but the emulation has to be the CARD's own cut, not a copy of it.
    from local_operator.tui.widgets.tool_card import truncate_cells

    lane = _CARD_LANE_CELLS_AT_100_COLS
    remedy_at: list[int] = []
    for extra in ("", "p" * 48):
        temp_root = tmp_path / extra / "shared-tmp"
        temp_root.mkdir(parents=True, exist_ok=True)
        _point_the_nudge_at(monkeypatch, temp_root)
        target = temp_root / "generator-with-a-realistic-name.py"
        context, _, tools = _scratchpad_context(tmp_path)

        result = await tools["write"].execute(
            "c", {"path": str(target), "content": "print(1)\n"}, None, None, context
        )

        assert result.is_error is False
        line = result.text.split("\n")[1]
        assert line == _nudge_line(target)
        # The cut is REAL here — the line is longer than the lane — so the
        # assertion below cannot pass by the line happening to fit.
        assert cell_len(line) > lane, (cell_len(line), line)
        clipped = truncate_cells(line, lane)
        assert cell_len(clipped) <= lane
        assert "scratchpad://" in clipped, clipped
        remedy_at.append(cell_len(line.split("scratchpad://")[0]))

    # ...and it is not merely inside the lane, it is at a FIXED cell: the remedy
    # leads, so no path length can push it past the cut.
    assert remedy_at[0] == remedy_at[1]


def test_the_temp_roots_are_resolved_and_name_the_three_day_prune(monkeypatch, tmp_path) -> None:
    """The helper's own contract, on the host the reason is about. ``gettempdir``
    is pinned to a distinct dir because on Linux it IS ``/tmp`` — that is the
    dedupe case below, not this one.
    """
    # R8: the gate's DERIVATION is pinned here, before the patch below replaces
    # the value — every other test in this group sets the constant it wants, so a
    # wrong platform literal would keep this host's suite and the ubuntu CI
    # shards green while re-introducing R4's false platform claim.
    assert builtin._SYSTEM_TMP_IS_PRUNED == (builtin._PLATFORM == "darwin")
    monkeypatch.setattr(builtin, "_SYSTEM_TMP_IS_PRUNED", True)
    system_tmp = tmp_path / "sys-tmp"
    system_tmp.mkdir()
    monkeypatch.setattr(builtin.tempfile, "gettempdir", lambda: str(system_tmp))

    roots = dict(builtin._temp_scratch_roots())

    assert set(roots) == {system_tmp.resolve(), Path("/tmp").resolve()}
    # The reason the guide and system.md both give, attached to the root it is
    # actually true of — macOS's daily cleaner, not the per-user temp dir.
    assert "three days" in roots[Path("/tmp").resolve()]
    assert "three days" not in roots[system_tmp.resolve()]


def test_duplicate_resolved_temp_roots_collapse(monkeypatch) -> None:
    """Both candidates spelling the same directory must yield ONE root: a doubled
    hint would read as two different traps and each would claim its own reason.

    The surviving reason is the SPECIFIC one on macOS, which is the order's
    whole purpose: unset ``$TMPDIR`` falls back to the directory ``/tmp`` names,
    so a ``gettempdir``-first candidate list would collapse onto the generic
    reason on the one host where the three-day prune is true.
    """
    monkeypatch.setattr(builtin, "_SYSTEM_TMP_IS_PRUNED", True)
    monkeypatch.setattr(builtin.tempfile, "gettempdir", lambda: "/tmp")

    roots = builtin._temp_scratch_roots()

    assert len(roots) == 1
    assert len({root for root, _ in roots}) == len(roots)
    assert "three days" in roots[0][1]


def test_a_linux_host_is_never_told_about_the_macos_prune(monkeypatch, tmp_path) -> None:
    """R4: ``/tmp`` is on macOS's cleaner list, not on anyone else's. A host whose
    temp dir is ``/tmp`` because that is simply where temp lives must not be told
    a fact about a different OS — and on Linux both candidates collapse to that
    one directory, so this is also the collapsed shape of a non-macOS host.
    """
    monkeypatch.setattr(builtin, "_SYSTEM_TMP_IS_PRUNED", False)
    monkeypatch.setattr(builtin.tempfile, "gettempdir", lambda: "/tmp")

    roots = builtin._temp_scratch_roots()

    assert len(roots) == 1
    assert "three days" not in roots[0][1]


def test_a_non_darwin_host_with_its_own_tmpdir_gets_the_generic_reason(
    monkeypatch, tmp_path
) -> None:
    """``$TMPDIR`` set to something that is not ``/tmp`` — a Linux container, a
    Windows host — gets the generic reason on BOTH candidates: the prune claim is
    never made off macOS, even for the entry spelled ``/tmp``.
    """
    monkeypatch.setattr(builtin, "_SYSTEM_TMP_IS_PRUNED", False)
    system_tmp = tmp_path / "sys-tmp"
    system_tmp.mkdir()
    monkeypatch.setattr(builtin.tempfile, "gettempdir", lambda: str(system_tmp))

    roots = builtin._temp_scratch_roots()

    assert len(roots) == 2
    assert all("three days" not in why for _, why in roots)


@pytest.mark.asyncio
async def test_write_directly_under_a_temp_root_nudges_toward_the_scratchpad(
    tmp_path, monkeypatch
) -> None:
    """Depth ONE, deliberately: several of this fleet's real agent worktrees
    live at /private/tmp/<name>, so a nested path is a plausible deliverable and
    a nudge there would be a false positive on real work."""
    context, _, tools = _scratchpad_context(tmp_path)
    temp_root = tmp_path / "shared-tmp"
    temp_root.mkdir()
    _point_the_nudge_at(monkeypatch, temp_root)
    target = temp_root / "generator.py"

    result = await tools["write"].execute(
        "c", {"path": str(target), "content": "print(1)\n"}, None, None, context
    )

    assert result.is_error is False
    # The receipt is unchanged and the nudge is APPENDED to it, never
    # substituted: the caller still needs to know what was written where.
    first, second = result.text.split("\n")
    assert first == f"Created {target.resolve()} (9 chars)."
    assert second == _nudge_line(target)
    # The advice does not touch the file itself.
    assert target.read_text(encoding="utf-8") == "print(1)\n"


@pytest.mark.asyncio
async def test_edit_under_a_temp_root_nudges_too(tmp_path, monkeypatch) -> None:
    """Both writers share one helper, so ``edit`` must not be the tool that
    silently lacks the hint — editing an existing /tmp file is exactly as
    session-fragile as creating one."""
    context, _, tools = _scratchpad_context(tmp_path)
    temp_root = tmp_path / "shared-tmp"
    temp_root.mkdir()
    _point_the_nudge_at(monkeypatch, temp_root)
    target = temp_root / "notes.md"
    target.write_text("alpha\n", encoding="utf-8")

    result = await tools["edit"].execute(
        "c",
        {"path": str(target), "old_text": "alpha", "new_text": "ALPHA"},
        None,
        None,
        context,
    )

    assert result.is_error is False
    first, second = result.text.split("\n")
    assert first == f"Edited {target.resolve()}: 1 hunk(s), 1 replacement(s) applied."
    assert second == _nudge_line(target)
    assert target.read_text(encoding="utf-8") == "ALPHA\n"


@pytest.mark.asyncio
async def test_a_deeper_path_under_a_temp_root_is_not_nudged(tmp_path, monkeypatch) -> None:
    temp_root = tmp_path / "shared-tmp"
    (temp_root / "deliverable").mkdir(parents=True)
    _point_the_nudge_at(monkeypatch, temp_root)
    context, _, tools = _scratchpad_context(tmp_path)

    result = await tools["write"].execute(
        "c",
        {"path": str(temp_root / "deliverable" / "x.py"), "content": "x\n"},
        None,
        None,
        context,
    )

    assert result.is_error is False
    assert "[scratch]" not in result.text


@pytest.mark.asyncio
async def test_a_normal_workspace_path_is_not_nudged(tmp_path, monkeypatch) -> None:
    """The nudge is about a temp root only; the ordinary case stays silent, which
    is what keeps its cost at zero when it does not fire."""
    temp_root = tmp_path / "shared-tmp"
    temp_root.mkdir()
    _point_the_nudge_at(monkeypatch, temp_root)
    context, _, tools = _scratchpad_context(tmp_path)

    result = await tools["write"].execute(
        "c", {"path": "ws_report.md", "content": "x\n"}, None, None, context
    )

    assert result.is_error is False
    assert "[scratch]" not in result.text


@pytest.mark.asyncio
async def test_a_scratchpad_target_is_never_nudged(tmp_path, monkeypatch) -> None:
    """The guard is the ``scratchpad://`` TARGET, not where the file lands — so
    this scratchpad root IS the monkeypatched temp root: the depth-1 and
    scratchpad-present conditions both hold, and only the target check keeps the
    tool from telling the agent to move its scratch onto itself."""
    temp_root = tmp_path / "shared-tmp"
    temp_root.mkdir()
    _point_the_nudge_at(monkeypatch, temp_root)
    approval = RecordingApproval(True)
    context = _RecordingContext(
        cwd=str(tmp_path / "ws"),
        session_id="scratchpad-test",
        scratchpad_dir=str(temp_root),
        request_approval=approval,
        recorder=approval,
    )
    tools = {tool.name: tool for tool in create_tools(context)}

    result = await tools["write"].execute(
        "c", {"path": "scratchpad://x.py", "content": "x\n"}, None, None, context
    )

    assert result.is_error is False
    assert "[scratch]" not in result.text
    assert (temp_root / "x.py").read_text(encoding="utf-8") == "x\n"


@pytest.mark.asyncio
async def test_a_host_without_a_scratchpad_gets_no_nudge(tmp_path, monkeypatch) -> None:
    """Same contract as ``SCRATCHPAD_UNAVAILABLE``: with nowhere better to point
    the session, the hint has nothing to say and says nothing."""
    temp_root = tmp_path / "shared-tmp"
    temp_root.mkdir()
    _point_the_nudge_at(monkeypatch, temp_root)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    context = ToolContext(cwd=str(workspace), session_id="no-scratchpad")
    tools = {tool.name: tool for tool in create_tools(context)}

    result = await tools["write"].execute(
        "c", {"path": str(temp_root / "gen.py"), "content": "x\n"}, None, None, context
    )

    assert result.is_error is False
    assert "[scratch]" not in result.text


@pytest.mark.asyncio
async def test_the_nudge_follows_the_resolved_temp_root(tmp_path, monkeypatch) -> None:
    """macOS makes /tmp a symlink to /private/tmp, so a comparison against the
    UNRESOLVED spelling never matches and the nudge silently disappears — the
    no-op class this whole helper exists to avoid. The file is written through
    the symlinked spelling and the hint still fires on the resolved parent.
    """
    temp_root = tmp_path / "shared-tmp"
    temp_root.mkdir()
    link = tmp_path / "tmp-link"
    link.symlink_to(temp_root)
    monkeypatch.setattr(
        builtin, "_temp_scratch_roots", lambda: ((temp_root.resolve(), "the test's own reason"),)
    )
    context, _, tools = _scratchpad_context(tmp_path)
    target = link / "gen.py"

    result = await tools["write"].execute(
        "c", {"path": str(target), "content": "x\n"}, None, None, context
    )

    assert result.is_error is False
    assert (temp_root / "gen.py").read_text(encoding="utf-8") == "x\n"
    assert _nudge_line(target) in result.text


@pytest.mark.asyncio
async def test_a_read_under_a_temp_root_is_never_nudged(tmp_path, monkeypatch) -> None:
    """R5: the hint is about where a WRITE lands, and the contract says ``read``
    never reaches it. Reading a temp file is an ordinary act — the reader is not
    told to move anything — and widening the hint to ``read`` would decorate
    every read of a temp file with advice about a file it did not create.
    """
    temp_root = tmp_path / "shared-tmp"
    temp_root.mkdir()
    _point_the_nudge_at(monkeypatch, temp_root)
    context, _, tools = _scratchpad_context(tmp_path)
    target = temp_root / "gen.py"
    target.write_text("print(1)\n", encoding="utf-8")

    result = await tools["read"].execute("c", {"path": str(target)}, None, None, context)

    assert result.is_error is False
    assert "print(1)" in result.text
    assert "[scratch]" not in result.text


@pytest.mark.asyncio
async def test_a_failed_edit_under_a_temp_root_is_never_nudged(tmp_path, monkeypatch) -> None:
    """R5: the line rides a SUCCESSFUL receipt only. A result that reports a
    failure has one thing to say — the caller's next move is to fix the call —
    and advice about where the file belongs would read as part of the
    diagnosis. ``edit`` of a file that does not exist is that branch: the
    helper is never reached, and this pins it so a future edit that computes
    the hint earlier cannot quietly append it to an error.
    """
    temp_root = tmp_path / "shared-tmp"
    temp_root.mkdir()
    _point_the_nudge_at(monkeypatch, temp_root)
    context, _, tools = _scratchpad_context(tmp_path)

    result = await tools["edit"].execute(
        "c",
        {"path": str(temp_root / "absent.py"), "old_text": "a", "new_text": "b"},
        None,
        None,
        context,
    )

    assert result.is_error is True
    assert "[scratch]" not in result.text


# ---------------------------------------------------------------------------
# scratchpad:// — the scratch-named-directory nudge (the second arm)
# ---------------------------------------------------------------------------
#
# The measured incident these cover (2026-09-22): a session that HAD its own pad
# and the packaged paragraph in context wrote its interface spec to a file under
# `minervaai/tmp/` and handed that path to two coder subagents that then read and
# wrote it. Its reasoning shows no deliberation about the LOCATION at all — it
# followed the workspace's ambient convention. That directory is a real estate:
# 634 files / 193 MB at the time of the audit, with two of the same shape beside
# it at 356 MB and 239 MB, none of them pruned by anything and none of them
# distinguishable from the operator's own work.

#: The reason the second arm gives, spelled out rather than read off the constant:
#: the point of the arm is that its reason is a DIFFERENT true statement from the
#: temp arm's prune, it must be TRUE OF EVERY place the arm fires (a workspace
#: `tmp/`, a repo `tmp/`, another session's pad), and a test that imported the
#: constant could not notice any of that. Round 1 rewrote it: the first wording
#: claimed "the user's own tree", which is false at a foreign pad and was false
#: under a temp root until the containment guard landed (R1/R2). The sentence is
#: written WITHOUT its full stop because the shared builder supplies it, exactly as
#: it does for the temp arm's reason.
_SCRATCH_DIR_REASON = "it is outside this session, and nothing clears it up when this session ends"


#: Every name the arm claims, plus two whose CASE differs: the name is a
#: convention rather than an identifier, so `.Scratch` is the same directory as
#: `.scratch` and a test that only spelled them one way would not say so.
_SCRATCH_DIR_NAMES_UNDER_TEST = [
    "tmp",
    ".tmp",
    "temp",
    "scratch",
    ".scratch",
    "scratchpad",
    ".scratchpad",
    "TMP",
    ".Scratch",
]


def _scratch_dir_nudge_line(target: Path, *, remedy: str = "scratchpad://") -> str:
    """The exact one line the second arm appends, for either channel."""
    return (
        f"[scratch] Your own scratch belongs in {remedy} — {target.resolve()} "
        f"sits directly in a scratch-named directory: {_SCRATCH_DIR_REASON}."
    )


def _scratch_dir_root_nudge_line(root: Path, *, remedy: str = "scratchpad://") -> str:
    """The same line for an UNEXPANDED bash target, whose subject is the directory."""
    return (
        f"[scratch] Your own scratch belongs in {remedy} — writing directly under "
        f"{root.resolve()} puts scratch in a scratch-named directory: {_SCRATCH_DIR_REASON}."
    )


def _incident_dir(tmp_path: Path, dirname: str) -> Path:
    """The incident's shape: a scratch-named directory inside a project folder."""
    directory = tmp_path / "minervaai" / dirname
    directory.mkdir(parents=True)
    return directory


def _name_arm_fixture(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Aim the TEMP arm at a root the test owns, and hand that root back.

    EVERY name-arm row needs this, and needing it is a consequence of the round-1
    fix: pytest's ``tmp_path`` lives under the machine's REAL ``$TMPDIR``
    (measured: ``/private/var/folders/…/T/pytest-of-…``), and the name arm now
    declines everything inside a temp root (round 1, R1). Without moving the roots
    aside every fire row would be silent — and, more dangerously, every SILENCE
    row would pass for a reason the row does not name. This is why the temp-root
    matrix next door owns its root instead of writing into the machine's, and the
    name-arm matrix now does the same.
    """
    root = tmp_path / "shared-tmp"
    root.mkdir(exist_ok=True)
    _point_the_nudge_at(monkeypatch, root)
    return root


@pytest.mark.asyncio
@pytest.mark.parametrize("dirname", _SCRATCH_DIR_NAMES_UNDER_TEST)
async def test_a_write_into_a_scratch_named_directory_is_nudged(
    tmp_path, monkeypatch, dirname
) -> None:
    """One row per name, in the shape the incident took. The parent IS the named
    directory (the depth-1 rule the temp arm documents) and the file has a real
    extension, because BOTH of those are true of the incident and neither is part
    of the trigger: the name alone decides.
    """
    _name_arm_fixture(monkeypatch, tmp_path)
    context, _, tools = _scratchpad_context(tmp_path)
    directory = _incident_dir(tmp_path, dirname)
    target = directory / "potential-match-comment-export-spec.md"

    result = await tools["write"].execute(
        "c", {"path": str(target), "content": "spec\n"}, None, None, context
    )

    assert result.is_error is False
    first, second = result.text.split("\n")
    assert first == f"Created {target.resolve()} (5 chars)."
    assert second == _scratch_dir_nudge_line(target)
    assert target.read_text(encoding="utf-8") == "spec\n"


@pytest.mark.asyncio
async def test_an_edit_in_a_scratch_named_directory_is_nudged(tmp_path, monkeypatch) -> None:
    """Both writers share one helper, so `edit` must not be the tool that silently
    lacks the second arm either — editing a file already sitting in one is exactly
    as sticky as creating it, and more likely for a file a SUBAGENT was handed.
    """
    _name_arm_fixture(monkeypatch, tmp_path)
    context, _, tools = _scratchpad_context(tmp_path)
    target = _incident_dir(tmp_path, "tmp") / "notes.md"
    target.write_text("alpha\n", encoding="utf-8")

    result = await tools["edit"].execute(
        "c", {"path": str(target), "old_text": "alpha", "new_text": "ALPHA"}, None, None, context
    )

    assert result.is_error is False
    first, second = result.text.split("\n")
    assert first == f"Edited {target.resolve()}: 1 hunk(s), 1 replacement(s) applied."
    assert second == _scratch_dir_nudge_line(target)
    assert target.read_text(encoding="utf-8") == "ALPHA\n"


@pytest.mark.asyncio
async def test_a_write_into_the_pad_root_is_never_nudged(tmp_path, monkeypatch) -> None:
    """The pad's own root is commonly spelled `scratchpad`, which IS one of the
    arm's names, so this row is the containment clause or nothing: without it,
    every write the protocol asks for would be answered with advice to move the
    file into the pad it is already in.

    The temp roots are moved aside even though containment is a separate rule:
    the pad here sits under `tmp_path`, so leaving them would let the row pass as
    silence for the OTHER reason and stop testing this one.
    """
    _name_arm_fixture(monkeypatch, tmp_path)
    context, pad, tools = _scratchpad_context(tmp_path)

    result = await tools["write"].execute(
        "c", {"path": str(pad / "notes.md"), "content": "x\n"}, None, None, context
    )

    assert result.is_error is False
    assert "[scratch]" not in result.text
    assert (pad / "notes.md").read_text(encoding="utf-8") == "x\n"


@pytest.mark.asyncio
async def test_a_tmp_directory_inside_the_pad_is_never_nudged(tmp_path, monkeypatch) -> None:
    """A `tmp/` the agent makes INSIDE its pad is the pad: it is deleted with the
    session exactly as the pad root is, so the second arm has nothing to say about
    it. Containment, not the name, is what decides this — and a session that keeps
    a `rig` subdirectory under a `tmp/` of its own is using the pad correctly.
    """
    _name_arm_fixture(monkeypatch, tmp_path)
    context, pad, tools = _scratchpad_context(tmp_path)
    (pad / "tmp").mkdir(parents=True)
    target = pad / "tmp" / "rig.log"

    result = await tools["write"].execute(
        "c", {"path": str(target), "content": "run\n"}, None, None, context
    )

    assert result.is_error is False
    assert "[scratch]" not in result.text
    assert target.read_text(encoding="utf-8") == "run\n"


@pytest.mark.asyncio
async def test_a_deeper_path_in_a_scratch_named_directory_is_not_nudged(
    tmp_path, monkeypatch
) -> None:
    """Depth ONE, the same rule the temp arm states for the same reason: a path
    nested under a scratch-named directory is a plausible deliverable — this
    fleet's own worktrees and per-task folders live there — so the false positive
    on real work is what the rule buys, and `scratch/x.py` is the shallow shape
    the incident took.
    """
    _name_arm_fixture(monkeypatch, tmp_path)
    context, _, tools = _scratchpad_context(tmp_path)
    deeper = _incident_dir(tmp_path, "tmp") / "deliverable"
    deeper.mkdir()

    result = await tools["write"].execute(
        "c", {"path": str(deeper / "x.py"), "content": "x\n"}, None, None, context
    )

    assert result.is_error is False
    assert "[scratch]" not in result.text


@pytest.mark.asyncio
async def test_a_read_in_a_scratch_named_directory_is_never_nudged(tmp_path, monkeypatch) -> None:
    """The hint is about where a WRITE lands, and `read` never reaches it — which
    matters more for this arm than for the temp one: a path a SUBAGENT was handed
    arrives as an ordinary absolute path, so the reader of one must be able to read
    it without being told to move a file it did not create.
    """
    _name_arm_fixture(monkeypatch, tmp_path)
    context, _, tools = _scratchpad_context(tmp_path)
    target = _incident_dir(tmp_path, "tmp") / "spec.md"
    target.write_text("spec\n", encoding="utf-8")

    result = await tools["read"].execute("c", {"path": str(target)}, None, None, context)

    assert result.is_error is False
    assert "spec" in result.text
    assert "[scratch]" not in result.text


@pytest.mark.asyncio
async def test_no_pad_means_no_scratch_dir_nudge(tmp_path) -> None:
    """Same contract as ``SCRATCHPAD_UNAVAILABLE``: with nowhere better to point
    the session the second arm has nothing to say either, and the name arm must not
    be the one that forgets it.
    """
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (tmp_path / "minervaai" / "tmp").mkdir(parents=True)
    context = ToolContext(cwd=str(workspace), session_id="no-scratchpad")
    tools = {tool.name: tool for tool in create_tools(context)}

    result = await tools["write"].execute(
        "c",
        {"path": str(tmp_path / "minervaai" / "tmp" / "x.py"), "content": "x\n"},
        None,
        None,
        context,
    )

    assert result.is_error is False
    assert "[scratch]" not in result.text


@pytest.mark.asyncio
async def test_the_second_arm_never_borrows_the_macos_prune(tmp_path, monkeypatch) -> None:
    """A reason has to be TRUE of the case it is attached to, and the prune is not:
    a workspace `tmp/` is on no cleaner's list, so claiming three days there would
    be a false statement about the machine reading it.

    No monkeypatched ``_temp_scratch_roots`` here, deliberately — this row is about
    the reason each arm carries on THIS host, so the temp arm is read from the
    shipped table rather than from one this test injected. That also keeps the
    assertion non-circular: the claim is that the second arm's reason is a
    statement the temp arm never makes, on any host, for any of its roots.
    """
    # The SHIPPED table, read BEFORE the fixture below aims the temp arm at this
    # test's own root: ``_point_the_nudge_at`` replaces ``_temp_scratch_roots``, so
    # reading it afterwards measures the INJECTED table and ``/tmp`` is simply not
    # in it. That is exactly what CI's whole-tree run caught (KeyError) after a
    # local run whose ``-k`` selection never chose this test's name — the file now
    # runs whole locally for this matrix.
    temp_reasons = dict(builtin._temp_scratch_roots())
    _name_arm_fixture(monkeypatch, tmp_path)
    context, _, tools = _scratchpad_context(tmp_path)
    target = _incident_dir(tmp_path, "tmp") / "x.py"

    result = await tools["write"].execute(
        "c", {"path": str(target), "content": "x\n"}, None, None, context
    )

    assert result.is_error is False
    dir_line = result.text.split("\n")[1]
    assert dir_line == _scratch_dir_nudge_line(target)
    assert "three days" not in dir_line

    assert builtin._SCRATCH_DIR_WHY not in temp_reasons.values()
    # And the two are told apart on the host where the prune IS true: the machine's
    # own temp root still gets the more specific reason, so the second arm did not
    # replace it with something generic.
    system_reason = temp_reasons[Path("/tmp").resolve()]
    if builtin._SYSTEM_TMP_IS_PRUNED:
        assert "three days" in system_reason
        assert system_reason != builtin._SCRATCH_DIR_WHY


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "relative",
    [
        # Every row here is depth ONE under a name the guard is the only reason for:
        # with the guard removed each one fires, so each one can tell the guard from
        # its absence. A row like `build/tmp/deep/x.o` could not — its own parent is
        # not a name, so it is silent either way.
        "scratch/x.md",
        "tmp/x.md",
        "build/tmp/x.o",
        ".tmp/x.md",
    ],
)
async def test_a_scratch_named_directory_inside_a_temp_root_is_not_nudged(
    tmp_path, monkeypatch, relative
) -> None:
    """The temp-root family owns everything INSIDE a temp root, and the name arm
    must claim none of it (round 1, R1). Two separate reasons, and both were live:
    at depth 1 the temp arm's own reason is the true one (its loop runs first, so
    this row is the deeper shapes), and deeper in is exactly the "plausible
    deliverable" class the shipped arm exempts on purpose — this fleet's real
    worktrees and build rigs live at ``/private/tmp/<name>``. Before the guard all
    of these fired with a clause that is FALSE there: those paths are in the system
    temp tree rather than "the user's own tree", and they ARE on a cleaner's list.
    """
    temp_root = _name_arm_fixture(monkeypatch, tmp_path)
    context, _, tools = _scratchpad_context(tmp_path)
    target = temp_root / relative
    target.parent.mkdir(parents=True, exist_ok=True)

    result = await tools["write"].execute(
        "c", {"path": str(target), "content": "x\n"}, None, None, context
    )

    assert result.is_error is False
    assert "[scratch]" not in result.text
    assert target.read_text(encoding="utf-8") == "x\n"


@pytest.mark.asyncio
async def test_a_foreign_pad_under_a_temp_root_is_also_silent(tmp_path, monkeypatch) -> None:
    """The chosen consequence of R1, pinned so that it is a decision rather than an
    accident (round 2). A FOREIGN session's pad that sits under a temp root is
    silent too, and that is right: a pad is somebody's pad wherever it lives, so the
    temp arm's reason would be false about it (a pad IS a session's own area) and
    this arm's advice — your scratch belongs in the pad — would be wrong about one.

    Reachable through this fleet's own rigs, which put the config dir inside
    `mktemp -d`. Guard-dependent like the rows above: without the containment it
    fires, because the parent is named `scratchpad`.
    """
    temp_root = _name_arm_fixture(monkeypatch, tmp_path)
    context, _, tools = _scratchpad_context(tmp_path)
    foreign = temp_root / "iso-rig" / ".local-operator" / "sessions" / "other" / "scratchpad"
    foreign.mkdir(parents=True)

    result = await tools["write"].execute(
        "c", {"path": str(foreign / "x.md"), "content": "x\n"}, None, None, context
    )

    assert result.is_error is False
    assert "[scratch]" not in result.text
    assert (foreign / "x.md").read_text(encoding="utf-8") == "x\n"


@pytest.mark.asyncio
async def test_the_temp_arm_still_owns_depth_one_inside_a_temp_root(tmp_path, monkeypatch) -> None:
    """The other half of R1: containment takes the NAME arm out of the temp tree, it
    does not make the area silent. A file directly in the temp root keeps the temp
    arm's own reason — the statement that IS true there — and the name arm's trap
    wording never appears on it.
    """
    temp_root = _name_arm_fixture(monkeypatch, tmp_path)
    context, _, tools = _scratchpad_context(tmp_path)

    result = await tools["write"].execute(
        "c", {"path": str(temp_root / "x.md"), "content": "x\n"}, None, None, context
    )

    assert result.is_error is False
    assert result.text.split("\n")[1] == _nudge_line(temp_root / "x.md")
    assert "scratch-named directory" not in result.text


@pytest.mark.asyncio
async def test_another_sessions_pad_fires_with_a_location_neutral_reason(
    tmp_path, monkeypatch
) -> None:
    """R2. Containment is per-session by design, so another session's pad root IS a
    scratch-named directory this session should not write into — but the reason has
    to be true of it. The wording this replaced claimed "in the user's own tree"
    (false at a foreign pad) and "nothing removes it with the session" (false about
    THAT session's pad), so it is asserted here by what it must NOT say as much as
    by what it must.
    """
    _name_arm_fixture(monkeypatch, tmp_path)
    context, _, tools = _scratchpad_context(tmp_path)
    foreign = tmp_path / "sessions" / "another-session" / "scratchpad"
    foreign.mkdir(parents=True)
    target = foreign / "notes.md"

    result = await tools["write"].execute(
        "c", {"path": str(target), "content": "x\n"}, None, None, context
    )

    assert result.is_error is False
    second = result.text.split("\n")[1]
    assert second == _scratch_dir_nudge_line(target)
    assert "the user's own tree" not in second
    assert "scratchpad://" in second


@pytest.mark.asyncio
async def test_an_unresolvable_pad_root_is_silent_on_both_channels(tmp_path, monkeypatch) -> None:
    """R5. With a pad root that could not be resolved, BOTH channels used to emit a
    line (measured on the round-1 base) — telling the session, twice, to move a file
    into a pad that had just failed to resolve — while no pad at all was silent on
    both channels but crashed the tool arm. One predicate answers for both now, and
    its answer is silence for both shapes.

    The failure is injected at ``Path.resolve`` for the pad root alone, because the
    OS will not produce it from a test directory: measured, a symlink loop and a
    parent with a 0000 mode both resolve fine under ``strict=False``, so there is
    no path a test can build that makes the call fail.
    """
    _name_arm_fixture(monkeypatch, tmp_path)
    context, pad, tools = _scratchpad_context(tmp_path)
    directory = _incident_dir(tmp_path, "tmp")
    real_resolve = Path.resolve

    def refuse(self: Path, *args, **kwargs):
        if str(self) == str(pad):
            raise OSError(13, "Permission denied")
        return real_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", refuse)

    result = await tools["write"].execute(
        "c", {"path": str(directory / "x.md"), "content": "x\n"}, None, None, context
    )
    shell = await _run_bash(context, f'touch "{directory}/y.md"')

    assert result.is_error is False
    assert "[scratch]" not in result.text
    assert "[scratch]" not in shell
    # The None arm of the same contract, directly: no pad at all is also silence.
    assert builtin._in_scratch_named_dir((directory / "x.md").resolve(), None, ()) is False


# ---------------------------------------------------------------------------
# the shell channel: the exported path and the bash-side nudge
# ---------------------------------------------------------------------------
#
# The measured asymmetry these cover (audit, 2026-09-21, 400 transcripts): the
# SHELL created scratch under a temp root in 8,766 calls against 44 that reached
# the scratchpad, because the shipped nudge fired from `write`/`edit` only and
# the scheme is unusable from a shell — `mktemp -d` and `nohup … > log` need an
# absolute PATH before anything can be created.


def _bash_stdout(result) -> str:
    """The stdout section of a bash result, without the wrapper or exit line."""
    assert not result.is_error, result.text
    text = result.text
    start = text.find("--- stdout ---")
    end = text.find("--- stderr ---")
    return text[start + len("--- stdout ---") : end if end > start else None]


#: Reads the exported path in the CHILD, and again in a grandchild spawned with
#: no ``env=``. The second read is the one that matters for the clear arm: a
#: child's environment starts as a copy of the harness's, so a writer that only
#: SET the variable leaves a pad-less session holding its parent's path, and a
#: nested session spawned that way carries it further down still. The name comes
#: from the module constant so a rename cannot leave this probe reading a
#: variable nothing writes.
_SCRATCH_ENV_PROBE_SOURCE = """
import os, subprocess, sys
from local_operator.scratchpad import SCRATCHPAD_PATH_ENV as k

v = os.environ.get(k)
print("RAW=" + ("<ABSENT>" if v is None else repr(v)))
_nested = "import os;k=%r;v=os.environ.get(k);print('<ABSENT>' if v is None else repr(v))" % k
child = subprocess.run(
    [sys.executable, "-c", _nested], capture_output=True, text=True, check=False
)
print("NO_ENV_CHILD=" + child.stdout.strip())
"""
_SCRATCH_ENV_PROBE = f"{shlex.quote(sys.executable)} -c " + shlex.quote(_SCRATCH_ENV_PROBE_SOURCE)


async def _bash_scratch_env(context: ToolContext) -> tuple[str, str]:
    """(the child's value, a no-``env=`` grandchild's value)."""
    tools = {tool.name: tool for tool in create_tools(context)}
    result = await tools["bash"].execute(
        "bash-scratch-env", {"command": _SCRATCH_ENV_PROBE}, None, None, context
    )
    lines = dict(line.split("=", 1) for line in _bash_stdout(result).strip().splitlines())
    return lines["RAW"], lines["NO_ENV_CHILD"]


@pytest.mark.asyncio
async def test_the_bash_tool_exports_the_scratchpad_path_in_three_arms(
    tmp_path, monkeypatch
) -> None:
    """``execute_bash`` is the ONE writer of this variable, in the same THREE arms
    ``LOCAL_OPERATOR_AGENT_MAY_DELEGATE`` is signed in. Each arm is a different
    bug, and the second is the one that matters:

    * SET — the session has a pad, so the child is told where it is. Without this
      arm there is no fix at all: a shell cannot resolve ``scratchpad://``, so
      the pad is unreachable from the channel that creates 9 calls in 10.
    * CLEARED — the name is inherited from the launcher and this session has
      none. The child's environment starts as a copy of the harness's own, so a
      writer that only SET would leave a pad-less session holding its PARENT's
      path and creating files outside its own store. Asserted on the grandchild
      too: that is the hop the clear has to hold down.
    * OMITTED — neither held nor inherited, so the name is not written at all.
      The presence test is over ``os.environ``, so this arm is only reachable
      with the name absent from THIS process — which is exactly what the suite's
      ambient-environment scrub of it guarantees.
    """
    context, pad, _ = _scratchpad_context(tmp_path)
    raw, nested = await _bash_scratch_env(context)
    assert raw == repr(str(pad))
    assert nested == repr(str(pad))

    # CLEARED: the name is inherited, the session has no pad.
    monkeypatch.setenv(SCRATCHPAD_PATH_ENV, "/sessions/parent/scratchpad")
    bare = ToolContext(cwd=str(tmp_path / "ws"), session_id="no-scratchpad")
    raw, nested = await _bash_scratch_env(bare)
    assert raw == repr(""), raw
    assert nested == repr("")

    # OMITTED: nothing to clear, so the name is not handed over at all.
    monkeypatch.delenv(SCRATCHPAD_PATH_ENV, raising=False)
    raw, nested = await _bash_scratch_env(bare)
    assert raw == "<ABSENT>"
    assert nested == "<ABSENT>"


def _bash_nudge_line(target: Path) -> str:
    """The exact one line the bash nudge appends. Like the write/edit line it
    carries the RESOLVED target, and the remedy is the exported PATH rather than
    the scheme — a shell cannot resolve a scheme, and naming a remedy the channel
    cannot use is the defect this half of the nudge exists to close."""
    return (
        f"[scratch] Your own scratch belongs in ${SCRATCHPAD_PATH_ENV} — {target.resolve()} "
        f"sits directly under a temp root: the test's own reason."
    )


def _install_recording_sudo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Put a fake ``sudo`` FIRST on the bash child's PATH; return its record file.

    A row that hands ``sudo …`` to the REAL bash tool would otherwise run the
    host's real sudo: on a passwordless-sudo node that executed
    ``/usr/bin/mkdir <tmp>/shared-tmp/priv`` AS ROOT during a unit run (journald
    logged it). A unit test must never execute anything as root, so this shim
    appends the argv it received (one word per line) to the record, strips
    sudo's own options (``-u <user>``, ``-E``, ``-n``, ``--``) and execs the rest
    as the CURRENT user. An option it does not know fails loudly (rc 97) rather
    than being passed through, so a new row cannot silently mis-run.

    It wins because the bash tool's child environment is inherited from
    ``os.environ`` (``shell_env.child_environment``; the only PATH injection is
    the ``lop``-only launcher shim, which PREPENDS to the inherited PATH) and the
    shell runs ``bash -c`` without a login profile that could reset PATH. Plain
    POSIX ``sh``, so it also works on a host with no sudo at all (macOS CI).
    """
    bin_dir = tmp_path / "sudo-shim-bin"
    bin_dir.mkdir()
    record = tmp_path / "sudo-shim.record"
    shim = bin_dir / "sudo"
    shim.write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' \"$@\" >> {shlex.quote(str(record))}\n"
        "while [ $# -gt 0 ]; do\n"
        '  case "$1" in\n'
        "    -u) shift 2 ;;\n"
        "    -E|-n) shift ;;\n"
        "    --) shift; break ;;\n"
        '    -*) echo "sudo shim: unhandled option $1" >&2; exit 97 ;;\n'
        "    *) break ;;\n"
        "  esac\n"
        "done\n"
        'exec "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join([str(bin_dir), os.environ.get("PATH", "")]))
    return record


async def _run_bash(context: ToolContext, command: str) -> str:
    tools = {tool.name: tool for tool in create_tools(context)}
    result = await tools["bash"].execute("bash-nudge", {"command": command}, None, None, context)
    assert not result.is_error, result.text
    return result.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "created"),
    [
        ("python3 gen.py > {root}/x.log", "x.log"),
        ("python3 gen.py >> {root}/x.log 2>&1", "x.log"),
        ("tee {root}/out.txt < /dev/null", "out.txt"),
        ("mkdir {root}/probe", "probe"),
        ("touch {root}/notes.md", "notes.md"),
        ("cp report.md {root}/report.md", "report.md"),
        ("mv report.md {root}/report.md", "report.md"),
        ("mktemp {root}/rig.XXXXXX", "rig.XXXXXX"),
        ('echo "x" > "{root}/quoted.log"', "quoted.log"),
        ("cat > {root}/notes.md <<'EOF'\nhello\nEOF", "notes.md"),
        # A shell wrapping the creator still finds it: `sudo` and an assignment
        # are not the command, and reading them as one hides the commonest way
        # this fleet runs a creating command.
        ("sudo mkdir {root}/priv", "priv"),
        # The executed twin of the scanner-level `sudo -u` row below: it also
        # drives the shim's option stripping through the real bash tool.
        ("sudo -u root mkdir {root}/sudoed", "sudoed"),
        ("env FOO=1 touch {root}/marker", "marker"),
        ("echo one && mkdir {root}/two", "two"),
    ],
)
async def test_a_command_creating_under_a_temp_root_is_nudged(
    tmp_path, monkeypatch, command, created
) -> None:
    """Every CREATING position the contract names, one row each. The heredoc row
    is the shape the volume measurement is largely made of (a script written to
    /tmp), and the quoted row is why the scanner dequotes before it resolves."""
    temp_root = tmp_path / "shared-tmp"
    temp_root.mkdir()
    _point_the_nudge_at(monkeypatch, temp_root)
    # The `sudo` row really executes: it must reach the recording shim, never the
    # host's sudo (which, passwordless, would run mkdir as root).
    sudo_record = _install_recording_sudo(tmp_path, monkeypatch)
    context, _, _ = _scratchpad_context(tmp_path)

    text = await _run_bash(context, command.format(root=temp_root))

    lines = [line for line in text.splitlines() if line.startswith("[scratch]")]
    assert lines == [_bash_nudge_line(temp_root / created)], text
    if command.startswith("sudo "):
        # The record exists ONLY if the shim ran; real sudo would leave none.
        expected_argv = shlex.split(command.format(root=temp_root))[1:]
        assert sudo_record.read_text(encoding="utf-8").splitlines() == expected_argv
        # ...and what it created belongs to this user, not root.
        assert (temp_root / created).stat().st_uid == os.getuid()
    else:
        assert not sudo_record.exists(), sudo_record.read_text(encoding="utf-8")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    [
        # The guide's sanctioned escape hatch: a directory that genuinely needs a
        # real temp path. Nudging it would fight the guide, so the exemption is
        # STRUCTURAL — a template-less mktemp has no operand to inspect.
        "mktemp -d",
        "mktemp",
        # A template that carries no X run creates nothing nameable.
        "mktemp -d {root}/plain",
        # Reads are not creations.
        "cat {root}/in.txt",
        "ls {root}",
        "rm -rf {root}/x",
        "grep -r pattern {root}",
        # Depth TWO: real worktrees live at /private/tmp/<name> on this fleet, so
        # a nested path is a plausible deliverable rather than scratch.
        "mkdir -p {root}/deep/dir",
        "python3 gen.py > {root}/deep/x.log",
        "cp report.md {root}/deep/report.md",
        # A source under a temp root is a read; only cp/mv DESTINATIONS count.
        "cp {root}/report.md report.md",
        # Nothing to do with a temp root.
        "echo hi > {root}-ish.txt",
        'echo "x" > /dev/null',
    ],
)
async def test_a_command_that_does_not_create_under_a_temp_root_is_silent(
    tmp_path, monkeypatch, command
) -> None:
    temp_root = tmp_path / "shared-tmp"
    temp_root.mkdir()
    _point_the_nudge_at(monkeypatch, temp_root)
    context, _, _ = _scratchpad_context(tmp_path)

    text = await _run_bash(context, command.format(root=temp_root))

    assert "[scratch]" not in text, text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "created"),
    [
        ("python3 gen.py > {dir}/x.log", "x.log"),
        ("python3 gen.py >> {dir}/x.log 2>&1", "x.log"),
        ("tee {dir}/out.txt < /dev/null", "out.txt"),
        ("mkdir {dir}/probe", "probe"),
        ("touch {dir}/notes.md", "notes.md"),
        ("cp report.md {dir}/report.md", "report.md"),
        ("mktemp {dir}/rig.XXXXXX", "rig.XXXXXX"),
        ('echo "x" > "{dir}/quoted.log"', "quoted.log"),
        ("cat > {dir}/notes.md <<'EOF'\nhello\nEOF", "notes.md"),
        # A shell wrapping the creator still finds it — the commonest way this
        # fleet runs a creating command.
        ("env FOO=1 touch {dir}/marker", "marker"),
        ("echo one && mkdir {dir}/two", "two"),
    ],
)
async def test_a_command_creating_in_a_scratch_named_directory_is_nudged(
    tmp_path, monkeypatch, command, created
) -> None:
    """The second arm's creating positions, one row each, with the target in the
    incident's `minervaai/tmp/` shape rather than under a temp root. The scan is
    the SAME code the temp-root matrix next door exercises — these rows are about
    the predicate — and this is the channel that carries the volume: the audit
    measured the shell creating scratch 8,766 times against 44 calls into the pad,
    so an arm that reached `write`/`edit` alone would cover about a tenth of it.
    """
    _name_arm_fixture(monkeypatch, tmp_path)
    context, _, _ = _scratchpad_context(tmp_path)
    directory = _incident_dir(tmp_path, "tmp")

    text = await _run_bash(context, command.format(dir=directory))

    lines = [line for line in text.splitlines() if line.startswith("[scratch]")]
    expected = _scratch_dir_nudge_line(directory / created, remedy=f"${SCRATCHPAD_PATH_ENV}")
    assert lines == [expected], text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    [
        # Reads and removals are not creations.
        "cat {dir}/in.txt",
        "ls {dir}",
        "rm -rf {dir}/x",
        "grep -r pattern {dir}",
        # Depth TWO.
        "mkdir -p {dir}/deep/dir",
        "python3 gen.py > {dir}/deep/x.log",
        "cp report.md {dir}/deep/report.md",
        # A source inside one is a read; only cp/mv DESTINATIONS count.
        "cp {dir}/report.md report.md",
        # A RELATIVE target is never resolved — the scan has no cwd to resolve it
        # against, and a path the command does not name is worse than the miss.
        # This is the honest limit of the arm on the shell channel: the same write
        # through `write`/`edit` IS resolved against the workspace and does fire.
        "echo hi > tmp/relative.log",
        # A directory whose name merely CONTAINS one is not the name.
        "echo hi > {dir}-ish.txt",
        # The guide's escape hatch: a template with no X run names nothing.
        "mktemp -d {dir}/plain",
    ],
)
async def test_a_command_that_does_not_create_in_a_scratch_named_directory_is_silent(
    tmp_path, monkeypatch, command
) -> None:
    _name_arm_fixture(monkeypatch, tmp_path)
    context, _, _ = _scratchpad_context(tmp_path)
    directory = _incident_dir(tmp_path, "tmp")
    (directory / "in.txt").write_text("x\n", encoding="utf-8")

    text = await _run_bash(context, command.format(dir=directory))

    assert "[scratch]" not in text, text


@pytest.mark.asyncio
@pytest.mark.parametrize("relative", ["scratch/x.md", "build/tmp/x.o"])
async def test_a_shell_creation_inside_a_temp_root_is_not_nudged(
    tmp_path, monkeypatch, relative
) -> None:
    """R1 on the channel that carries the volume, in the shape the review round
    executed (``cp a.o /private/tmp/build/tmp/x.o``): the scan must not reach past
    the temp arm into the name arm inside a temp tree.
    """
    temp_root = _name_arm_fixture(monkeypatch, tmp_path)
    context, _, _ = _scratchpad_context(tmp_path)
    target = temp_root / relative
    # The parent is made OUTSIDE the scanned command on purpose: `mkdir -p
    # "<temp-root>/scratch"` creates a directory DIRECTLY in the temp root, which
    # the temp arm correctly claims, and that first match would hide the row this
    # test is about.
    target.parent.mkdir(parents=True, exist_ok=True)

    text = await _run_bash(context, f'cp a.o "{target}"')

    assert "[scratch]" not in text, text


@pytest.mark.asyncio
async def test_a_bash_creation_inside_the_pad_is_never_nudged(tmp_path, monkeypatch) -> None:
    """The shell reaches the pad by its absolute path — `$LOCAL_OPERATOR_SCRATCHPAD`
    is one, and a receipt prints another — so the second arm meets the pad's own
    name on every call that uses it. Creating INTO the pad is the answer the
    advisory exists to give, never the trap, and the guide's private-rig idiom
    (`mktemp -d` with a pad-local template) is the row that would break first.
    """
    _name_arm_fixture(monkeypatch, tmp_path)
    context, pad, _ = _scratchpad_context(tmp_path)
    (pad / "tmp").mkdir(parents=True)

    for command in (
        f"mkdir {pad}/logs",
        f'touch "{pad}/notes.md"',
        f'mktemp -d "{pad}/rig.XXXXXX"',
        f"touch {pad}/tmp/rig.log",
    ):
        text = await _run_bash(context, command)
        assert "[scratch]" not in text, text


# ---------------------------------------------------------------------------
# The pad write AUDIT: the shell channel reports what the tools would have refused
# ---------------------------------------------------------------------------
#
# ``write``/``edit`` refuse build output BEFORE it lands; a shell cannot be
# refused after the fact. These rows pin the after arm: ONE [scratch] line on
# the real tool result when a pad-naming command left the pad over budget, past
# its entry cap, or holding a refused name — and silence, with no filesystem
# walk at all, for a command that never names the pad. The budget fixtures patch
# the constant on ``local_operator.scratchpad``, which is where both the walk
# and the sentence now read it: ``scratchpad_budget_bytes`` falls back to that
# module global when no config value is set, so ONE patch steers every arm.


def _pad_over_budget(tmp_path, monkeypatch, size: int = 8192):
    """A pad holding ONE real file, with the budget patched one byte under it.

    ``size`` real bytes and not a truncate: the walk sums ALLOCATED blocks, so
    a sparse file measures 0 and the arm would pass against a walk that counted
    nothing.
    """
    context, pad, _ = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True)
    filled = pad / "bulk.dat"
    filled.write_bytes(b"x" * size)
    held = filled.stat().st_blocks * 512
    monkeypatch.setattr("local_operator.scratchpad.SCRATCHPAD_TOTAL_BUDGET_BYTES", held - 1)
    return context, pad, held


@pytest.mark.asyncio
@pytest.mark.parametrize("spelling", ["$LOCAL_OPERATOR_SCRATCHPAD", "${LOCAL_OPERATOR_SCRATCHPAD}"])
async def test_a_pad_over_budget_is_flagged_on_the_real_result(
    tmp_path, monkeypatch, spelling
) -> None:
    """The channel the guide used to call unpoliced, driven through the REAL
    bash tool: the pad is over budget, and the result says so — in the head
    window (line 2, under the exit code), one line, naming the size held and
    the budget in the unit a reader parses (MiB once it is one, design review
    round 1, D2) and claiming exactly what the write path refuses — writes that
    add (F3: the earlier "refuse further writes" overstated a shrinking
    overwrite's fate).

    A READ-ONLY command drives this arm on purpose: a command that would CREATE
    under the over-cap pad is now refused before it runs
    (``_bash_pad_precheck``), which is a different sentence. ``ls`` names the pad
    and leaves it alone, so the post-hoc state line is what the result carries.

    Both variable spellings, because either is how a session writes the pad and
    a gate that missed one would be silent exactly half the time.
    """
    context, pad, held = _pad_over_budget(tmp_path, monkeypatch)

    text = await _run_bash(context, f'ls "{spelling}"')

    expected = (
        f"[scratch] The pad now holds ≥{held:,} bytes, over its {held - 1:,}-byte budget — "
        f"{SCRATCHPAD_ELSEWHERE_SHORT}; writes that add are refused."
    )
    assert text.splitlines()[1] == expected, text


@pytest.mark.asyncio
async def test_a_pad_past_its_entry_cap_is_flagged_as_a_tree(tmp_path, monkeypatch) -> None:
    """The other budget arm: the walk STOPS at the entry cap and the result says
    "a tree rather than a pad" with the cap that actually stopped it — the
    patched one, not the shipped one."""
    cap = 3
    context, pad, _ = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True)
    monkeypatch.setattr("local_operator.scratchpad.SCRATCHPAD_BUDGET_SCAN_ENTRIES", cap)
    monkeypatch.setattr(builtin, "SCRATCHPAD_BUDGET_SCAN_ENTRIES", cap)
    for index in range(4):
        (pad / f"f{index}.md").write_text("x")

    text = await _run_bash(context, 'mkdir "$LOCAL_OPERATOR_SCRATCHPAD/logs"')

    expected = (
        f"[scratch] The pad holds {cap:,}+ entries — a tree rather than a pad; "
        f"{SCRATCHPAD_ELSEWHERE_SHORT}."
    )
    assert text.splitlines()[1] == expected, text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "relative", "clause", "tail"),
    [
        (
            'mkdir -p "$LOCAL_OPERATOR_SCRATCHPAD/build" && echo x > '
            '"$LOCAL_OPERATOR_SCRATCHPAD/build/notes.md"',
            "build/notes.md",
            "'build' is a build or dependency directory",
            SCRATCHPAD_ELSEWHERE_SHORT,
        ),
        (
            'cp /etc/hosts "$LOCAL_OPERATOR_SCRATCHPAD/art.o"',
            "art.o",
            "'.o' is a compiled, archived or model artefact",
            SCRATCHPAD_ELSEWHERE_ARTEFACT_SHORT,
        ),
    ],
)
async def test_a_refused_name_created_by_the_command_is_flagged(
    tmp_path, monkeypatch, command, relative, clause, tail
) -> None:
    """The shape arm, on the REAL result and against a HEALTHY pad: the line
    comes from the name the command created, not from the pad's size — the
    write tools' own name rule, composed for the card (design review round 1,
    D1: finding first, the short tail, the pad-relative subject), so the after
    arm cannot say something the write path would not."""
    context, pad, _ = _scratchpad_context(tmp_path)

    text = await _run_bash(context, command)

    expected = f"[scratch] {clause} — {tail} ({relative})."
    assert text.splitlines()[1] == expected, text
    assert (pad / relative).exists(), "the command itself really ran"


@pytest.mark.asyncio
async def test_the_shape_line_wins_over_the_budget_line_and_there_is_only_one(
    tmp_path, monkeypatch
) -> None:
    """At most one line per result, and the shape line is the one — it
    attributes the change to THIS command while the budget line reports state
    the pad already had. Pinned because the alternative (a second line, or the
    budget line first) is what a later "improvement" reaches for.

    The pad is over its ENTRY cap rather than its byte cap: a byte-over pad
    refuses the creating command before it runs, so the two lines cannot meet
    there any more. Over the entry cap the command still runs (the pre-check
    judges bytes, as specified), and both arms are live on one result.
    """
    from local_operator import scratchpad as scratchpad_module

    context, pad, _ = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True)
    for index in range(3):
        (pad / f"f{index}.md").write_text("x")
    monkeypatch.setattr(scratchpad_module, "SCRATCHPAD_BUDGET_SCAN_ENTRIES", 2)
    monkeypatch.setattr(builtin, "SCRATCHPAD_BUDGET_SCAN_ENTRIES", 2)

    text = await _run_bash(
        context,
        'mkdir -p "$LOCAL_OPERATOR_SCRATCHPAD/build"'
        ' && echo x > "$LOCAL_OPERATOR_SCRATCHPAD/build/notes.md"',
    )

    assert text.count("[scratch]") == 1, text
    assert "'build' is a build or dependency directory" in text.splitlines()[1], text


@pytest.mark.asyncio
async def test_the_literal_pad_path_is_named_too(tmp_path, monkeypatch) -> None:
    """The gate's second arm: the literal path — what a receipt prints and a
    session copies from one — names the pad exactly as the variable does."""
    context, pad, held = _pad_over_budget(tmp_path, monkeypatch)

    text = await _run_bash(context, f'ls "{pad}"')

    assert text.splitlines()[1].startswith("[scratch] The pad now holds ≥"), text


@pytest.mark.asyncio
async def test_a_healthy_pad_naming_command_stays_silent(tmp_path, monkeypatch) -> None:
    """The negative half: the ordinary pad write — a small file, a clean name,
    the pad far under budget — draws NO line. A check that fired here would tax
    every legitimate shell write with an advisory about its own answer."""
    context, pad, _ = _scratchpad_context(tmp_path)

    text = await _run_bash(
        context,
        'mkdir -p "${LOCAL_OPERATOR_SCRATCHPAD}/logs"'
        ' && echo note > "${LOCAL_OPERATOR_SCRATCHPAD}/logs/run.md"',
    )

    assert "[scratch]" not in text, text


@pytest.mark.asyncio
async def test_a_command_that_does_not_name_the_pad_is_never_walked(tmp_path, monkeypatch) -> None:
    """The no-latency guarantee, asserted the only way that means anything: a
    spy on the walk. The pad is left OVER BUDGET, so silence can only come from
    the gate — and the spy proves zero filesystem work happened."""
    context, pad, _ = _pad_over_budget(tmp_path, monkeypatch)
    walked = []
    real_footprint = builtin.scratchpad_footprint

    def spy(root):
        walked.append(root)
        return real_footprint(root)

    monkeypatch.setattr(builtin, "scratchpad_footprint", spy)

    text = await _run_bash(context, "echo hello")

    assert "[scratch]" not in text, text
    assert walked == []


#: The suffix arm's clause, spelled once: every ``.tar.gz`` row below asserts
#: the same finding and only the derived name differs.
_TAR_GZ_CLAUSE = "'.tar.gz' is a compiled, archived or model artefact"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command_template", "relative", "clause", "tail"),
    [
        # The pad as `cp`/`mv` DESTINATION — the ordinary way to copy into it —
        # creates the SOURCE's basename, a name no operand spells, so these
        # were silent on every pad (review round 1, F2: the silent class was
        # exactly the refused material, archives and trees, arriving this way).
        (
            'cp "{iso}/x.tar.gz" "$LOCAL_OPERATOR_SCRATCHPAD/"',
            "x.tar.gz",
            _TAR_GZ_CLAUSE,
            SCRATCHPAD_ELSEWHERE_ARTEFACT_SHORT,
        ),
        (
            'cp "{iso}/x.tar.gz" "$LOCAL_OPERATOR_SCRATCHPAD"',
            "x.tar.gz",
            _TAR_GZ_CLAUSE,
            SCRATCHPAD_ELSEWHERE_ARTEFACT_SHORT,
        ),
        (
            'mv "{iso}/x.tar.gz" "$LOCAL_OPERATOR_SCRATCHPAD/"',
            "x.tar.gz",
            _TAR_GZ_CLAUSE,
            SCRATCHPAD_ELSEWHERE_ARTEFACT_SHORT,
        ),
        # The control: an explicit destination file name fired before this
        # round and still does — the derivation widened the arm, it did not
        # replace it.
        (
            'cp "{iso}/x.tar.gz" "$LOCAL_OPERATOR_SCRATCHPAD/x2.tar.gz"',
            "x2.tar.gz",
            _TAR_GZ_CLAUSE,
            SCRATCHPAD_ELSEWHERE_ARTEFACT_SHORT,
        ),
        # Multiple sources: the FIRST refused derived child is the one the
        # single line reports.
        (
            'cp "{iso}/x.tar.gz" "{iso}/notes.md" "$LOCAL_OPERATOR_SCRATCHPAD/"',
            "x.tar.gz",
            _TAR_GZ_CLAUSE,
            SCRATCHPAD_ELSEWHERE_ARTEFACT_SHORT,
        ),
        # A tree copied into a directory BELOW the pad: the created child
        # carries the refused parent segment — the tree half of F2's "refused
        # suffixes and trees copied in that way are silent".
        (
            'mkdir -p "$LOCAL_OPERATOR_SCRATCHPAD/build"'
            ' && cp -R "{iso}/tree" "$LOCAL_OPERATOR_SCRATCHPAD/build"',
            "build/tree",
            "'build' is a build or dependency directory",
            SCRATCHPAD_ELSEWHERE_SHORT,
        ),
    ],
)
async def test_a_name_copied_into_the_pad_is_flagged(
    tmp_path, monkeypatch, command_template, relative, clause, tail
) -> None:
    """The destination-derivation arm, on the REAL tool: a copy whose
    destination is the pad root (or a directory below it) lands the source's
    basename there, so each source's derived child is judged by the same
    parent-segment + leaf-suffix rule explicit destinations always were.

    The existence check is half the row: the derived NAME has to be the file
    the command actually created, not a path the audit guessed."""
    context, pad, _ = _scratchpad_context(tmp_path)
    source = tmp_path / "src"
    source.mkdir()
    (source / "x.tar.gz").write_bytes(b"x" * 16)
    (source / "notes.md").write_text("x")
    (source / "tree").mkdir()
    (source / "tree" / "leaf.md").write_text("x")

    text = await _run_bash(context, command_template.format(iso=source))

    expected = f"[scratch] {clause} — {tail} ({relative})."
    assert text.splitlines()[1] == expected, text
    assert (pad / relative).exists(), "the command itself really ran"


@pytest.mark.asyncio
async def test_a_copy_to_a_directory_outside_the_pad_is_not_derived_into_a_line(
    tmp_path, monkeypatch
) -> None:
    """The derivation's negative half, or the extension would report paths the
    pad never received: the pad IS named (the gate opens) and the destination
    is an ordinary directory outside it — nothing may fire, and the result
    carries no line at all on a healthy pad."""
    context, pad, _ = _scratchpad_context(tmp_path)
    source = tmp_path / "src"
    source.mkdir()
    (source / "x.tar.gz").write_bytes(b"x" * 16)
    outside = tmp_path / "elsewhere"
    outside.mkdir()

    text = await _run_bash(
        context,
        f'cp "{source}/x.tar.gz" "{outside}/" && mkdir -p "$LOCAL_OPERATOR_SCRATCHPAD/logs"',
    )

    assert "[scratch]" not in text, text


# ---------------------------------------------------------------------------
# Unjudgeable paths: a MISS, never a crash (review round 2, R2-1)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_destination_the_scan_cannot_stat_is_skipped_not_a_crash(tmp_path) -> None:
    """R2-1, the unreadable-destination half, on the REAL tool: EVERY ``cp``/``mv``
    destination operand in a pad-naming command is a derivation candidate, and a
    destination under a mode-0 directory makes ``Path.is_dir()`` raise on
    3.12/3.13 (``PermissionError``; ENAMETOOLONG the same way; 3.14 returns
    False). Uncaught, the raise settled the whole result as "Tool 'bash' failed
    unexpectedly", losing the command's own exit code and streams on the one
    channel whose contract is advisory-only. The audit may miss or stay silent —
    never crash: the result is normal and carries no line.
    """
    context, pad, _ = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True)
    (pad / "report.md").write_text("x")
    locked = tmp_path / "locked"
    (locked / "sub").mkdir(parents=True)
    locked.chmod(0o000)
    try:
        text = await _run_bash(context, f'cp "{pad}/report.md" "{locked}/sub/"')
    finally:
        locked.chmod(0o700)  # restore so the tmp-path teardown can remove it

    assert "[scratch]" not in text, text
    assert "Permission denied" in text, "the command itself really ran and failed"


@pytest.mark.asyncio
async def test_a_derived_child_that_cannot_resolve_is_skipped_not_a_crash(tmp_path) -> None:
    """R2-1, the derived-child half: the pad holds a symlink loop (``a -> b ->
    a``), so ``cp <src>/a "$PAD/"`` derives ``$PAD/a``, whose ``resolve()``
    raises ``RuntimeError`` on 3.12 (3.13+ returns the path instead of raising,
    and the leaf is not a refused name — either way, no line). Uncaught, the
    raise crashed the result exactly as the directory test above does; the
    guard skips the source — the MISS direction. The copy itself fails with
    ELOOP, which is the command's own business, not the audit's.
    """
    context, pad, _ = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True)
    (pad / "a").symlink_to("b")
    (pad / "b").symlink_to("a")
    source = tmp_path / "src"
    source.mkdir()
    (source / "a").write_bytes(b"x" * 16)

    text = await _run_bash(context, f'cp "{source}/a" "{pad}/"')

    assert "[scratch]" not in text, text


@pytest.mark.asyncio
async def test_an_explicitly_spelled_loop_target_is_skipped_not_a_crash(tmp_path) -> None:
    """R2-1's sweep, on the spelling side: a loop target the command SPELLS
    (``mkdir "$LOCAL_OPERATOR_SCRATCHPAD/x"``, ``x -> y -> x``) resolves — and
    on 3.12 raises ``RuntimeError`` — in BOTH channels that meet it: the
    nudge's ``_temp_root_target`` (runs first; it is where the pre-fix crash of
    this command was measured) and the audit's ``_pad_target`` (raises the same
    way when reached — measured at the helper directly). Post-guard both skip:
    result normal, no line, on every interpreter (3.13+ resolves the loop to
    the path and the leaf is not a refused name).
    """
    context, pad, _ = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True)
    (pad / "x").symlink_to("y")
    (pad / "y").symlink_to("x")

    text = await _run_bash(context, 'mkdir "$LOCAL_OPERATOR_SCRATCHPAD/x"')

    assert "[scratch]" not in text, text


def test_a_loop_target_is_a_miss_not_a_raise_under_a_temp_root(tmp_path, monkeypatch) -> None:
    """R2-1's sweep on the nudge (``_temp_root_target``): before the guard, a
    loop target under a scanned temp root raised ``RuntimeError`` on 3.12 with
    the audit gated off — the same crash, one channel over. The invariant
    pinned here is the guard's: the helper RETURNS (``None`` on 3.12; the
    resolved path on 3.13+, where a loop returns rather than raising) and the
    raise cannot escape. The tool-result row next door already pins that a
    returned path is a nudge, not a crash.
    """
    temp_root = _name_arm_fixture(monkeypatch, tmp_path)
    (temp_root / "x").symlink_to("y")
    (temp_root / "y").symlink_to("x")

    target = builtin._temp_root_target(f"{temp_root}/x", dict(builtin._temp_scratch_roots()))

    assert target is None or target == temp_root.resolve() / "x"


def test_a_loop_target_is_a_miss_not_a_raise_in_a_scratch_named_directory(
    tmp_path, monkeypatch
) -> None:
    """The sweep's third site (``_scratch_dir_target``), same invariant as its
    sibling above: a loop target spelled in a scratch-named directory returns
    (``None`` on 3.12, the resolved path on 3.13+) instead of raising.
    """
    _name_arm_fixture(monkeypatch, tmp_path)
    directory = _incident_dir(tmp_path, "tmp")
    (directory / "x").symlink_to("y")
    (directory / "y").symlink_to("x")

    target = builtin._scratch_dir_target(f"{directory}/x", None, builtin._temp_scratch_roots())

    assert target is None or target == directory.resolve() / "x"


@pytest.mark.asyncio
@pytest.mark.parametrize("spelling", ["~/", "$HOME/", "${HOME}/"])
async def test_a_home_spelled_pad_is_flagged(tmp_path, monkeypatch, spelling) -> None:
    """The gate's third family, on the real result: a leading ``~/``, ``$HOME/``
    or ``${HOME}/`` spelling NAMES the pad exactly as the variable does — the
    scan always expanded it (``_pad_target``), but the gate dropped the command
    first, so the same target fired spelled absolutely and went silent through
    the home directory (review round 1, F1; the temp nudge's v0.62.3 fix closed
    this asymmetry for its arm).

    HOME is pointed at the fixture root so the home spelling resolves to the
    fixture pad on BOTH sides: the scan (``Path.home()``) and the shell that
    really runs it (the child inherits this process's environment). The file's
    existence is what keeps a miss loud — if the child had resolved elsewhere,
    neither the line nor the file would be here."""
    context, pad, _ = _scratchpad_context(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))

    text = await _run_bash(context, f"echo x > {spelling}sessions/sess-pad/scratchpad/art.o")

    expected = (
        f"[scratch] '.o' is a compiled, archived or model artefact — "
        f"{SCRATCHPAD_ELSEWHERE_ARTEFACT_SHORT} (art.o)."
    )
    assert text.splitlines()[1] == expected, text
    assert (pad / "art.o").exists(), "the home spelling really landed in the pad"


@pytest.mark.asyncio
async def test_a_home_spelled_command_aimed_elsewhere_is_never_walked(
    tmp_path, monkeypatch
) -> None:
    """F1's other half: widening the gate must not turn every ``~`` into a
    trigger. A home-spelled command aimed at anything else keeps the zero-work
    guarantee — the pad is left OVER BUDGET, so silence can only come from the
    gate, and the spy proves no walk happened."""
    context, pad, _ = _pad_over_budget(tmp_path, monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path))
    walked = []
    real_footprint = builtin.scratchpad_footprint

    def spy(root):
        walked.append(root)
        return real_footprint(root)

    monkeypatch.setattr(builtin, "scratchpad_footprint", spy)

    text = await _run_bash(context, "echo x > ~/notes.md")

    assert "[scratch]" not in text, text
    assert walked == []


def test_an_unexpanded_target_names_the_scratch_named_directory(tmp_path, monkeypatch) -> None:
    """The root arm of the second arm. `for i in 1 2 3; do echo x > <dir>/f$i; done`
    creates files the scan cannot name, so the subject becomes the directory — which
    has to NAME the trap rather than refer back to one: this reader was never shown
    the concrete target the other arm describes (round-1 design finding D2 for the
    temp arm, and the same sentence shape here).
    """
    _name_arm_fixture(monkeypatch, tmp_path)
    context, _, _ = _scratchpad_context(tmp_path)
    directory = _incident_dir(tmp_path, "tmp")

    line = builtin._bash_scratch_hint(f"for i in 1 2 3; do echo x > {directory}/f$i; done", context)

    assert line == _scratch_dir_root_nudge_line(directory, remedy=f"${SCRATCHPAD_PATH_ENV}")
    assert "$i" not in line
    assert "the same trap" not in line


@pytest.mark.asyncio
async def test_a_heredoc_body_is_not_read_as_a_second_creation(tmp_path, monkeypatch) -> None:
    """A body is DATA being written, not commands being run. Both of these write
    one file under the temp root, so both nudge exactly ONCE — the row that
    matters is the second, where a naive scanner would see ``echo hi > x`` inside
    the body and could pick the wrong target (or claim two)."""
    temp_root = tmp_path / "shared-tmp"
    temp_root.mkdir()
    _point_the_nudge_at(monkeypatch, temp_root)
    context, _, _ = _scratchpad_context(tmp_path)

    text = await _run_bash(
        context,
        "cat > {root}/notes.md <<'EOF'\necho hi > {root}/other.log\nEOF".format(root=temp_root),
    )

    assert text.count("[scratch]") == 1, text
    assert _bash_nudge_line(temp_root / "notes.md") in text


@pytest.mark.parametrize(
    ("command", "created"),
    [
        # `time` is a shell KEYWORD, so it can stand in front of any command and its
        # only option is `-p`. It was in `_COMMAND_PREFIXES` as a frozenset and was
        # dropped when that became the table, which made all three of these silent at
        # the reviewed head after they had nudged before — the regression both gates
        # found, and neither side's rows covered it because no row used `time`.
        ("time mkdir {root}/timed", "timed"),
        ("time -p touch {root}/timed-p", "timed-p"),
        ("time cp report.md {root}/timed-cp", "timed-cp"),
        # ...and the same prefix still leaves a READ alone.
        ("time cat {root}/in.txt", None),
        ("time -p rm -rf {root}/x", None),
    ],
)
def test_the_time_prefix_does_not_hide_the_command(tmp_path, monkeypatch, command, created) -> None:
    """Scanner-level, like the prefix-operand rows next door: `time` is a bash
    keyword and the shapes are the ones this fleet writes, so what is asserted is
    the contract (which words count as a command position) rather than a host's
    shell."""
    temp_root = tmp_path / "shared-tmp"
    temp_root.mkdir()
    (temp_root / "in.txt").write_text("x\n", encoding="utf-8")
    _point_the_nudge_at(monkeypatch, temp_root)
    context, _, _ = _scratchpad_context(tmp_path)

    line = builtin._bash_scratch_hint(command.format(root=temp_root), context)

    if created is None:
        assert line == "", line
    else:
        assert line == _bash_nudge_line(temp_root / created), line


@pytest.mark.parametrize(
    ("command", "created"),
    [
        # The prefix's OWN operand sits in command position, so a walk that does not
        # step over it reads that operand as the command name and never sees the
        # creation: `sudo -u <user> mkdir` (the value of `-u`), `timeout 60 mkdir`
        # (the duration), `nice -n 10 cp` (the value of `-n`), `nice 10 cp` (the
        # legacy bare increment). All four are MISSES without the table, which the
        # table's own comment calls the safe direction but not the documented one —
        # `_COMMAND_PREFIXES` exists for `sudo mkdir`, and `_bash_scratch_hint`'s
        # docstring names that shape as covered.
        ("sudo -u root mkdir {root}/sudoed", "sudoed"),
        ("timeout 60 mkdir {root}/timed", "timed"),
        ("nice -n 10 cp report.md {root}/nixed", "nixed"),
        # GNU's LEGACY bare increment, kept on purpose even though this host's BSD
        # ``nice`` rejects it (``nice 10 true`` → rc=127). It is the only shape that
        # puts a bare operand in command position for ``nice``, which is exactly the
        # skip being pinned, and these rows never execute: the assertion is about
        # which words the SCAN treats as a command, not about what a host's ``nice``
        # accepts. The ``timeout 60`` row is GNU-only for the same reason.
        ("nice 10 touch {root}/niced", "niced"),
    ],
)
def test_a_prefix_commands_own_operand_does_not_hide_the_command(
    tmp_path, monkeypatch, command, created
) -> None:
    """Scanner-level rather than executed: `timeout` is GNU coreutils and is absent
    from a stock macOS, and `sudo -u` asks for a password — neither is a reason for
    the CONTRACT (which words the scan treats as a creating position) to go
    untested."""
    temp_root = tmp_path / "shared-tmp"
    temp_root.mkdir()
    _point_the_nudge_at(monkeypatch, temp_root)
    context, _, _ = _scratchpad_context(tmp_path)

    line = builtin._bash_scratch_hint(command.format(root=temp_root), context)

    assert line == _bash_nudge_line(temp_root / created), line


def test_an_unexpanded_target_names_the_temp_root_not_a_fabricated_path(
    tmp_path, monkeypatch
) -> None:
    """`for i in 1 2 3; do echo x > /tmp/f$i; done` produces a target the scan
    cannot resolve, and printing its "resolved" form invents a path that will never
    exist: `/private/tmp/f$i`. The advice and the reason do not change — only the
    subject, which becomes the temp root: a directory that really does exist, and
    the thing the reader has to recognize. That subject then had to NAME the trap
    instead of referring back to one (round-1 design finding D2): this arm is shown
    to a reader who never saw the concrete target beside it, so "the same trap" had
    no antecedent to resolve against."""
    temp_root = tmp_path / "shared-tmp"
    temp_root.mkdir()
    _point_the_nudge_at(monkeypatch, temp_root)
    context, _, _ = _scratchpad_context(tmp_path)

    line = builtin._bash_scratch_hint(
        "for i in 1 2 3; do echo x > {root}/f$i; done".format(root=temp_root), context
    )

    assert line, "the loop still creates files under the temp root"
    assert "$i" not in line
    assert f"writing directly under {temp_root.resolve()} puts scratch in a temp root" in line
    # The root arm NAMES the trap rather than referring back to one: the reader of
    # this arm has not been shown the concrete target the other arm describes, so
    # "the same trap" pointed at nothing (design review round 1, D2).
    assert "the same trap" not in line
    assert f"${SCRATCHPAD_PATH_ENV}" in line


@pytest.mark.asyncio
async def test_the_tmpdir_spelling_is_recognised(tmp_path, monkeypatch) -> None:
    """The shells on this fleet rarely write ``/var/folders/…/T`` literally, they
    write ``$TMPDIR`` — the same directory by another name, and the one the
    shell's own expansion produces. ``${TMPDIR}`` is the braced spelling of the
    same thing and gets its own row because the expansion order is a real
    difference, not a stylistic one."""
    temp_root = tmp_path / "shared-tmp"
    temp_root.mkdir()
    _point_the_nudge_at(monkeypatch, temp_root)
    monkeypatch.setattr(builtin.tempfile, "gettempdir", lambda: str(temp_root))
    context, _, _ = _scratchpad_context(tmp_path)

    for command in ("echo hi > $TMPDIR/x.log", "echo hi > ${TMPDIR}/x.log"):
        text = await _run_bash(context, command)
        assert text.count("[scratch]") == 1, text
        assert _bash_nudge_line(temp_root / "x.log") in text


def _home_spelling_fixture(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A ``HOME`` the test owns, with the name arm's own root fixture in place.

    ``Path.expanduser``/``Path.home`` read ``HOME`` from the environment — the same
    variable the product hands its child shells — so redirecting it covers BOTH the
    scan under test and the command's own ``~`` expansion, and no seam has to be
    opened in the module for the test's benefit. Aiming the temp roots at the
    test's root is not optional: see ``_name_arm_fixture`` for why a row that
    skipped it would pass for a reason it does not name.
    """
    _name_arm_fixture(monkeypatch, tmp_path)
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    return home


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "segment", "created"),
    [
        # The three spellings, and the `${HOME}` row is not a duplicate of the
        # `$HOME` one: the expansion order is a real difference there, so a helper
        # that rewrote `${HOME}` into a leftover `${}` would be silent on exactly
        # this row (the same reason `${TMPDIR}` gets its own row next door).
        ("echo hi > ~/workspace/minervaai/tmp/tilde.md", "tmp", "tilde.md"),
        ("echo hi > $HOME/workspace/minervaai/tmp/dollar.md", "tmp", "dollar.md"),
        ("echo hi > ${HOME}/workspace/minervaai/scratch/braced.sh", "scratch", "braced.sh"),
        # A different creation POSITION through the same spelling: `mkdir`'s
        # operand rather than a redirect, so the row fails if the normalisation
        # reached one position and not the other.
        ("mkdir ~/workspace/minervaai/tmp/somewhere", "tmp", "somewhere"),
    ],
)
async def test_the_home_spelling_is_recognised(
    tmp_path, monkeypatch, command, segment, created
) -> None:
    """The hole this closes, measured on the released v0.62.3: the SAME write into a
    scratch-named directory was advised when its target was spelled absolutely and
    fell SILENT when it was spelled through the home directory — which is how a
    session spells a home path far more often. `write`/`edit` never had the
    asymmetry (`_resolve_workspace_path` calls `Path.expanduser`), so these rows pin
    one channel agreeing with the other rather than two channels disagreeing.

    The command really runs, so the row also proves the two sides agree about WHICH
    file is meant: the shell's own `~`/`$HOME` expansion picks the file the scan
    predicted, which is the only thing that lets the assertion name one path.
    """
    home = _home_spelling_fixture(monkeypatch, tmp_path)
    context, _, _ = _scratchpad_context(tmp_path)
    directory = home / "workspace" / "minervaai" / segment
    (home / "workspace" / "minervaai" / "tmp").mkdir(parents=True, exist_ok=True)
    (home / "workspace" / "minervaai" / "scratch").mkdir(parents=True, exist_ok=True)

    text = await _run_bash(context, command)

    lines = [line for line in text.splitlines() if line.startswith("[scratch]")]
    expected = _scratch_dir_nudge_line(directory / created, remedy=f"${SCRATCHPAD_PATH_ENV}")
    assert lines == [expected], text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    [
        # ANOTHER user's home is not this scan's to resolve, so the normaliser
        # DECLINES it and the target keeps the shape it had before this change —
        # the same refusal `_resolve_workspace_path` makes for `~nosuchuser` (whose
        # own row lives in test_approval_descriptions.py).
        "echo hi > ~other/workspace/minervaai/tmp/x.md",
        # Depth TWO: expanding a home spelling must not reach past the depth-1 rule
        # the arm documents for the absolute form of the same path.
        "echo hi > ~/workspace/minervaai/tmp/deep/x.md",
        # A `~` that is not the LEADING component is a literal directory name.
        "echo hi > {home}/workspace/minervaai/tmp/~/x.md",
        # A word that merely CONTAINS a spelling is not the spelling.
        "echo hi > $HOMEfoo/workspace/minervaai/tmp/x.md",
        # The relative case, still exactly where it was: the normalisation is an
        # addition to the absolute test, not a working directory for it.
        "echo hi > tmp/x.md",
    ],
)
async def test_a_home_spelling_that_names_no_scratch_named_directory_is_silent(
    tmp_path, monkeypatch, command
) -> None:
    """The refusals around the new expansion, one row each.

    Asserted at the SCANNER (``builtin._bash_scratch_hint``) rather than through
    `_run_bash`, because NONE of these five commands can complete in a real shell:
    `~other` names no user, `$HOMEfoo` expands to an empty prefix so the redirect
    lands on an absolute path nothing creates, the two `~/workspace/minervaai/tmp/`
    rows write into a tree this fixture does not build, and the bare relative row
    has no `tmp/` under the cwd. A row that failed on its own shell error would be
    reporting the shell's verdict as the scan's.

    They matter because an expansion is the kind of change whose failures are
    silent in the OTHER direction: a helper that rewrote too much would nudge a
    path the command never named, and every row here would still pass if the
    normaliser were deleted outright. Two of them (the leading-`~`-only rule and
    the merely-containing word) are the ones a `str.replace`-shaped implementation
    gets wrong.
    """
    home = _home_spelling_fixture(monkeypatch, tmp_path)
    context, _, _ = _scratchpad_context(tmp_path)

    assert builtin._bash_scratch_hint(command.format(home=home), context) == ""


@pytest.mark.asyncio
async def test_a_home_spelling_into_the_pad_is_never_nudged(tmp_path, monkeypatch) -> None:
    """The containment clause, reached through the new expansion.

    With the home directory handed to the session, the pad is a SUBDIRECTORY of it,
    so a tilde path into the pad now meets the pad's own `scratchpad`/`tmp` name
    through a spelling that could not reach it before. This row is silent both
    before and after — it exists so the expansion cannot START nudging the pad, and
    the temp roots are moved aside because `tmp_path` really does live under the
    machine's `$TMPDIR`, where the name arm declines everything anyway (see
    `_name_arm_fixture`).
    """
    _point_the_nudge_at(monkeypatch, tmp_path / "shared-tmp")
    monkeypatch.setenv("HOME", str(tmp_path))
    context, pad, _ = _scratchpad_context(tmp_path)
    (pad / "tmp").mkdir(parents=True, exist_ok=True)
    assert pad.is_relative_to(tmp_path)  # the shape this row depends on

    text = await _run_bash(context, "echo hi > ~/sessions/sess-pad/scratchpad/tmp/rig.log")

    assert "[scratch]" not in text, text


@pytest.mark.asyncio
async def test_a_home_spelling_reaches_the_temp_root_arm(tmp_path, monkeypatch) -> None:
    """The normalisation sits BEFORE the absolute test, so both arms share it.

    With the temp root aimed at the home directory itself, `~/x.log` has to fire
    the TEMP arm with the temp root's own reason, exactly as `/…/x.log` does. A
    helper called from the name arm alone would leave this row silent while every
    row above still passed.
    """
    home = tmp_path / "home"
    home.mkdir()
    _point_the_nudge_at(monkeypatch, home)
    monkeypatch.setenv("HOME", str(home))
    context, _, _ = _scratchpad_context(tmp_path)

    text = await _run_bash(context, "echo hi > ~/paid.log")

    assert text.count("[scratch]") == 1, text
    assert _bash_nudge_line(home / "paid.log") in text


@pytest.mark.asyncio
async def test_a_write_through_a_home_spelling_is_nudged(tmp_path, monkeypatch) -> None:
    """Pin the channel that never had the hole.

    `write`/`edit` resolve through `_resolve_workspace_path`, which calls
    `Path.expanduser`, so a `~/…` target has always fired here — this row exists so
    that a later change to the shell normaliser cannot be "harmonised" by teaching
    THIS channel the shell's old silence.
    """
    _name_arm_fixture(monkeypatch, tmp_path)
    home = tmp_path / "home"
    (home / "workspace" / "minervaai" / "tmp").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    context, _, tools = _scratchpad_context(tmp_path)
    target = home / "workspace" / "minervaai" / "tmp" / "pinned.md"

    result = await tools["write"].execute(
        "c",
        {"path": "~/workspace/minervaai/tmp/pinned.md", "content": "pinned\n"},
        None,
        None,
        context,
    )

    assert result.is_error is False
    first, second = result.text.split("\n")
    assert first == f"Created {target.resolve()} (7 chars)."
    assert second == _scratch_dir_nudge_line(target)


@pytest.mark.asyncio
async def test_no_scratchpad_root_means_no_bash_nudge(tmp_path, monkeypatch) -> None:
    """Same contract as ``SCRATCHPAD_UNAVAILABLE``: with nowhere better to point
    the session the nudge has nothing to say, and the exported variable is absent
    in exactly this case — so advising it would name a path that does not exist."""
    temp_root = tmp_path / "shared-tmp"
    temp_root.mkdir()
    _point_the_nudge_at(monkeypatch, temp_root)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    context = ToolContext(cwd=str(workspace), session_id="no-scratchpad")

    text = await _run_bash(context, f"mkdir {temp_root}/probe")

    assert "[scratch]" not in text, text


@pytest.mark.asyncio
async def test_the_bash_nudge_sits_beside_the_credential_notice(tmp_path, monkeypatch) -> None:
    """Two advisories, one command, and the order is the decision: the credential
    notice keeps FIRST position because a secret already in the transcript
    outranks where a scratch file landed. Both sit in the result's head because
    that is the window the card keeps — a line appended after a long output is
    the first thing it drops (the measured reason the notice is where it is)."""
    temp_root = tmp_path / "shared-tmp"
    temp_root.mkdir()
    _point_the_nudge_at(monkeypatch, temp_root)
    context, _, _ = _scratchpad_context(tmp_path)

    # `env` at a command position is the credential guard's own incident shape,
    # and piping it into `tee` under the temp root is a creation — one command
    # that trips both advisories, which is the only way to assert their order.
    text = await _run_bash(context, "env | tee {root}/env.txt".format(root=temp_root))

    lines = text.splitlines()
    assert lines[0].startswith("exit code:"), lines[:3]
    assert lines[1].startswith("[credential guard]"), lines[:3]
    assert lines[2].startswith("[scratch]"), lines[:3]


def test_the_bash_description_names_the_exported_path() -> None:
    """The ONE standing token cost of this change, and it is deliberately small:
    the description is billed on every request while the nudge and the guide cost
    nothing until they fire. What it must do is name the PATH variable — the
    scheme is unreachable from a shell and the packaged prompt's paragraph is far
    from the moment of decision, so this clause is the only thing in front of the
    model when it writes a redirect."""
    description = builtin.build_bash_tool().description

    assert description.startswith("Run a bash command and return its exit code")
    assert f"${SCRATCHPAD_PATH_ENV}" in description
    assert "/tmp" in description


# ---------------------------------------------------------------------------
# path safety and approval tiers (RT-09/RT-10/RT-14/RT-29)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_write_inside_workspace_never_prompts(tmp_path) -> None:
    # Write-tier escalation lives in the loop; inside the workspace the tool
    # must run clean with zero approval callbacks.
    context = _context_with_approval(tmp_path, approve=True)
    tools = {t.name: t for t in create_tools(context)}
    result = await tools["write"].execute(
        "c", {"path": "ok.txt", "content": "x"}, None, None, context
    )
    assert result.is_error is False
    assert context.recorder.requests == []


@pytest.mark.asyncio
async def test_read_outside_workspace_still_escalates(tmp_path) -> None:
    # Read-tier OUTSIDE-workspace escalation remains a tool-level gate (the
    # loop only gates write/exec tiers).
    workspace = tmp_path / "ws"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("x")
    context = _context_with_approval(workspace, approve=True)
    tools = {t.name: t for t in create_tools(context)}
    result = await tools["read"].execute(
        "c", {"path": "../outside/secret.txt"}, None, None, context
    )
    assert result.is_error is False
    tier, description = context.recorder.requests[0]
    assert tier == "read"
    assert description.startswith("[outside workspace] ")
    assert str((outside / "secret.txt").resolve()) in description

    deny = _context_with_approval(workspace, approve=False)
    tools = {t.name: t for t in create_tools(deny)}
    result = await tools["read"].execute("c", {"path": "../outside/secret.txt"}, None, None, deny)
    assert result.is_error is True


@pytest.mark.asyncio
async def test_edit_inside_workspace_never_prompts(tmp_path) -> None:
    (tmp_path / "keep.txt").write_text("alpha\n")
    context = _context_with_approval(tmp_path, approve=True)
    tools = {t.name: t for t in create_tools(context)}
    result = await tools["edit"].execute(
        "c",
        {"path": "keep.txt", "old_text": "alpha", "new_text": "beta"},
        None,
        None,
        context,
    )
    assert result.is_error is False
    assert (tmp_path / "keep.txt").read_text() == "beta\n"
    assert context.recorder.requests == []


@pytest.mark.asyncio
async def test_read_glob_grep_never_prompt_inside_workspace(tmp_path) -> None:
    # RT-29: read-tier tools stay silent inside the workspace.
    (tmp_path / "a.txt").write_text("needle\n")
    context = _context_with_approval(tmp_path, approve=True)
    tools = {t.name: t for t in create_tools(context)}

    await tools["read"].execute("c", {"path": "a.txt"}, None, None, context)
    await tools["glob"].execute("c", {"pattern": "*.txt"}, None, None, context)
    await tools["grep"].execute("c", {"pattern": "needle"}, None, None, context)
    await tools["todo"].execute("c", {"op": "view"}, None, None, context)
    assert context.recorder.requests == []


@pytest.mark.asyncio
async def test_read_outside_workspace_requires_approval(tmp_path) -> None:
    # RT-09: read-tier escalates to a prompt outside the workspace.
    workspace = tmp_path / "ws"
    workspace.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("hush\n")

    approved = _context_with_approval(workspace, approve=True)
    tools = {t.name: t for t in create_tools(approved)}
    ok = await tools["read"].execute("c", {"path": str(secret)}, None, None, approved)
    assert ok.is_error is False
    tier, description = approved.recorder.requests[0]
    assert tier == "read"
    assert description.startswith("[outside workspace] ")

    denied = _context_with_approval(workspace, approve=False)
    tools = {t.name: t for t in create_tools(denied)}
    blocked = await tools["read"].execute("c", {"path": str(secret)}, None, None, denied)
    assert blocked.is_error is True


@pytest.mark.asyncio
async def test_read_outside_workspace_names_an_unanswerable_gate(tmp_path) -> None:
    """A gate that cannot ask anyone must not be quoted as the user's refusal.

    The headless gate raises ``ApprovalUnavailableError`` (nobody was asked —
    see ``harness.approval``); the result has to carry its reason and remedies
    instead of "User declined to read this file.", which blamed a person who
    never saw the call.
    """
    from local_operator.harness.approval import ApprovalUnavailableError

    workspace = tmp_path / "ws"
    workspace.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("hush\n")

    async def unanswerable(tool_name: str, description: str) -> bool:
        raise ApprovalUnavailableError(tool_name, "no terminal is attached")

    context = _RecordingContext(
        cwd=str(workspace),
        session_id="unit-test",
        request_approval=unanswerable,
        recorder=RecordingApproval(),
    )
    tools = {t.name: t for t in create_tools(context)}
    blocked = await tools["read"].execute("c", {"path": str(secret)}, None, None, context)
    assert blocked.is_error is True
    assert "Approval unavailable for 'read'" in blocked.text
    assert "User declined" not in blocked.text


# ---------------------------------------------------------------------------
# glob / grep
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_glob_matches_and_sorts(tools, context, tmp_path) -> None:
    (tmp_path / "b.txt").write_text("x")
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.txt").write_text("x")

    result = await _call(tools, "glob", {"pattern": "**/*.txt"}, context)
    assert result.is_error is False
    assert result.useless is False
    assert "a.txt" in result.text and "b.txt" in result.text and "sub/c.txt" in result.text


@pytest.mark.asyncio
async def test_glob_sorts_before_slicing(tools, context, tmp_path) -> None:
    # RT-13: collect all, sort, then slice — the cap keeps the FIRST 500 in
    # sorted order, so 'a...' names always win.
    for i in range(20):
        (tmp_path / f"z{i:02d}.txt").write_text("x")
    (tmp_path / "aaa.txt").write_text("x")
    result = await _call(tools, "glob", {"pattern": "*.txt"}, context)
    body = result.text.split(":\n", 1)[1].splitlines()
    assert body[0] == "aaa.txt"


@pytest.mark.asyncio
async def test_glob_rejects_parent_patterns(tools, context) -> None:
    # RT-14: clean is_error results, never a ValueError escape. An ABSOLUTE
    # pattern is no longer refused (it becomes a base directory — see the
    # absolute-pattern tests below), but '..' inside a pattern still is.
    for pattern in ("../secrets/*", "..", "/etc/../etc/passwd"):
        result = await _call(tools, "glob", {"pattern": pattern}, context)
        assert result.is_error is True
        assert "relative" in result.text.lower()
        assert "skill://" not in result.text


@pytest.mark.asyncio
async def test_glob_redirects_absolute_skill_search_to_protocol(tools, context) -> None:
    result = await _call(
        tools,
        "glob",
        {"pattern": "/Users/example/**/minerva-support-workspace/SKILL.md"},
        context,
    )

    assert result.is_error is True
    # The redirect leads; the generic "no '..'" sentence described a rule this
    # pattern never broke and offered path= as a way to keep scanning (QA Q4).
    assert result.text.find("Do not scan the filesystem for SKILL.md") >= 0
    assert "no '..'" not in result.text and "path=" not in result.text
    assert "`skill://minerva-support-workspace`" in result.text


@pytest.mark.asyncio
async def test_glob_does_not_redirect_skill_md_suffix(tools, context) -> None:
    result = await _call(
        tools,
        "glob",
        {"pattern": "/tmp/catalog/README-NOTSKILL.md"},
        context,
    )

    # A non-SKILL.md absolute pattern is served now (its parent is the base), so
    # this one fails only because the directory is absent — and, above all, never
    # grows the skill:// redirect.
    assert result.is_error is True
    assert "skill://" not in result.text
    assert "Do not scan" not in result.text


@pytest.mark.asyncio
async def test_glob_uses_placeholder_for_unsafe_skill_name(tools, context) -> None:
    result = await _call(
        tools,
        "glob",
        {"pattern": "/Users/example/**/unsafe name/SKILL.md"},
        context,
    )

    assert result.is_error is True
    assert "`skill://<name>`" in result.text
    assert "unsafe name" not in result.text


@pytest.mark.asyncio
async def test_glob_no_matches_is_useless(tools, context) -> None:
    result = await _call(tools, "glob", {"pattern": "*.nomatch"}, context)
    assert result.useless is True
    assert result.is_error is False


@pytest.mark.asyncio
async def test_grep_finds_matches(tools, context, tmp_path) -> None:
    (tmp_path / "one.py").write_text("alpha = 1\nbeta = 2\n")
    (tmp_path / "two.py").write_text("gamma = 3\n")

    result = await _call(tools, "grep", {"pattern": "beta"}, context)
    assert result.is_error is False
    assert result.useless is False
    assert "one.py:2:beta = 2" in result.text


@pytest.mark.asyncio
async def test_grep_include_filter(tools, context, tmp_path) -> None:
    (tmp_path / "code.py").write_text("needle\n")
    (tmp_path / "notes.md").write_text("needle\n")
    result = await _call(tools, "grep", {"pattern": "needle", "include": "*.py"}, context)
    assert "code.py:1:needle" in result.text
    assert "notes.md" not in result.text


@pytest.mark.asyncio
async def test_grep_prunes_dot_and_vendor_dirs(tools, context, tmp_path) -> None:
    # RT-07: .git (and friends) are pruned; their contents never match.
    git = tmp_path / ".git"
    git.mkdir()
    (git / "config").write_text("needle\n")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "lib.js").write_text("needle\n")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("needle\n")

    result = await _call(tools, "grep", {"pattern": "needle"}, context)
    assert "src/app.py:1:needle" in result.text
    assert ".git" not in result.text
    assert "node_modules" not in result.text


@pytest.mark.asyncio
async def test_grep_skips_oversized_files_with_footer(tools, context, tmp_path) -> None:
    # RT-07: per-file 1MB cap, with the skipped count in the footer.
    (tmp_path / "small.py").write_text("needle\n")
    (tmp_path / "big.py").write_text("needle\n" * 200000)  # > 1MB
    result = await _call(tools, "grep", {"pattern": "needle"}, context)
    assert "small.py:1:needle" in result.text
    # Never SEARCHED (no match line for it) but NAMED, with the way to reach it.
    assert "big.py:" not in result.text
    assert "1 file(s) skipped" in result.text
    assert "not searched (largest first): big.py (" in result.text
    assert "max_filesize_mb=2" in result.text


@pytest.mark.asyncio
async def test_grep_invalid_regex_is_error(tools, context) -> None:
    result = await _call(tools, "grep", {"pattern": "(unclosed"}, context)
    assert result.is_error is True


@pytest.mark.asyncio
async def test_grep_outside_workspace_names_an_unanswerable_gate(tmp_path) -> None:
    """Same rendering rule as ``read``: when the gate could not ask anyone,
    the grep result names the reason and remedies rather than claiming a
    user declined to search."""
    from local_operator.harness.approval import ApprovalUnavailableError

    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("needle\n")

    async def unanswerable(tool_name: str, description: str) -> bool:
        raise ApprovalUnavailableError(tool_name, "no terminal is attached")

    context = _RecordingContext(
        cwd=str(workspace),
        session_id="unit-test",
        request_approval=unanswerable,
        recorder=RecordingApproval(),
    )
    tools = {t.name: t for t in create_tools(context)}
    blocked = await tools["grep"].execute(
        "c", {"pattern": "needle", "path": str(outside)}, None, None, context
    )
    assert blocked.is_error is True
    # The gate is asked under the read TIER, but the notice names the tool the
    # reader is looking at (design round 1, D1).
    assert "Approval unavailable for 'grep'" in blocked.text
    assert "User declined" not in blocked.text


# ---------------------------------------------------------------------------
# todo
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_todo_lifecycle(tools, context) -> None:
    init = await _call(tools, "todo", {"op": "init", "items": ["one", "two"]}, context)
    assert init.is_error is False

    done = await _call(tools, "todo", {"op": "done", "items": ["one"]}, context)
    assert done.is_error is False

    view = await _call(tools, "todo", {"op": "view"}, context)
    assert "one" in view.text and "two" in view.text
    assert "[x]" in view.text


@pytest.mark.asyncio
async def test_todo_start_replaces_activity_across_phases_without_resolving(tools, context) -> None:
    phases = [
        {"phase": "Build", "items": ["check", "api"]},
        {"phase": "Design", "items": ["ui", "check"]},
    ]
    await _call(tools, "todo", {"op": "init", "phases": phases}, context)
    sid = context.session_id
    before = builtin.todo_fingerprint(sid)
    changes = []
    context.on_todos_changed = lambda: changes.append(builtin.todo_snapshot(sid))

    start = await _call(tools, "todo", {"op": "start", "items": ["api", "ui"]}, context)
    assert not start.is_error and "0/4" in start.text
    assert len(changes) == 1
    assert builtin.todo_fingerprint(sid) == before
    assert [item["text"] for item in builtin.open_todos(sid)] == ["check", "api", "ui", "check"]
    snapshot = builtin.todo_snapshot(sid)
    assert snapshot == changes[0]
    assert snapshot[0]["items"] == [
        {"text": "check", "status": "pending"},
        {"text": "api", "status": "pending", "active": True},
    ]
    assert snapshot[1]["items"][0]["active"] is True
    view = await _call(tools, "todo", {"op": "view"}, context)
    assert "[>] api" in view.text and "[>] ui" in view.text and "[ ] check" in view.text
    retry = await _call(tools, "todo", {"op": "start", "items": ["ui", "api"]}, context)
    assert not retry.is_error and len(changes) == 1

    scoped = {"op": "start", "items": ["check"], "phase": "Design"}
    assert not (await _call(tools, "todo", scoped, context)).is_error
    assert len(changes) == 2
    assert ["active" in row for phase in changes[-1] for row in phase["items"]] == [
        False,
        False,
        False,
        True,
    ]
    assert changes[0][0]["items"][1]["active"] is True  # prior snapshot cannot drift
    await _call(tools, "todo", {"op": "init", "items": ["check"]}, context)
    assert changes[-1][0]["items"] == [{"text": "check", "status": "pending"}]


@pytest.mark.asyncio
async def test_todo_start_rejects_invalid_set_atomically(tools, context) -> None:
    phases = [
        {"phase": "A", "items": ["live", "other", "dup", "wait", "done", "omit"]},
        {"phase": "B", "items": ["dup", " "]},
    ]
    await _call(tools, "todo", {"op": "init", "phases": phases}, context)
    await _call(tools, "todo", {"op": "block", "items": ["wait"], "reason": "auth"}, context)
    await _call(tools, "todo", {"op": "done", "items": ["done"]}, context)
    await _call(tools, "todo", {"op": "drop", "items": ["omit"]}, context)
    assert not (await _call(tools, "todo", {"op": "start", "items": ["live"]}, context)).is_error
    before = builtin.todo_snapshot(context.session_id)
    context.on_todos_changed = lambda: pytest.fail("rejected start must not publish a change")

    for args in [
        {},
        {"phase": "A"},
        {"items": []},
        {"items": ["other", " "]},
        {"items": ["other"], "phases": phases},
        {"phase": "B", "items": ["other"]},
        {"phase": "missing", "items": ["other"]},
        *({"items": ["other", bad]} for bad in ("other", "dup", "wait", "done", "omit", "Live")),
    ]:
        result = await _call(tools, "todo", {"op": "start", **args}, context)
        assert result.is_error, args
        assert builtin.todo_snapshot(context.session_id) == before, args


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("op", "status"), [("done", "done"), ("drop", "dropped"), ("block", "blocked")]
)
async def test_todo_start_clears_only_changed_rows_even_on_partial_error(
    tools, context, op, status
) -> None:
    await _call(tools, "todo", {"op": "init", "items": ["a", "b"]}, context)
    await _call(tools, "todo", {"op": "start", "items": ["a", "b"]}, context)
    params = {"op": op, "reason": "waiting"}
    result = await _call(tools, "todo", {**params, "items": ["a", "ghost"]}, context)
    assert result.is_error
    a, b = builtin.todo_snapshot(context.session_id)[0]["items"]
    assert a["status"] == status and "active" not in a
    assert b == {"text": "b", "status": "pending", "active": True}
    await _call(tools, "todo", {**params, "phase": "Todos"}, context)
    assert all("active" not in row for row in builtin.todo_snapshot(context.session_id)[0]["items"])


@pytest.mark.asyncio
async def test_todo_done_unknown_is_error(tools, context) -> None:
    await _call(tools, "todo", {"op": "init", "items": ["a"]}, context)
    result = await _call(tools, "todo", {"op": "done", "items": ["ghost"]}, context)
    assert result.is_error is True


@pytest.mark.asyncio
async def test_todo_without_session_id_stores_on_context(tmp_path) -> None:
    # RT-18: no session id -> the list rides on the context object itself,
    # never under a shared "" key in the module table.
    bare_a = ToolContext(cwd=str(tmp_path))
    bare_b = ToolContext(cwd=str(tmp_path))
    tools_a = {t.name: t for t in create_tools(bare_a)}
    tools_b = {t.name: t for t in create_tools(bare_b)}

    await tools_a["todo"].execute("c", {"op": "init", "items": ["mine"]}, None, None, bare_a)
    view_a = await tools_a["todo"].execute("c", {"op": "view"}, None, None, bare_a)
    view_b = await tools_b["todo"].execute("c", {"op": "view"}, None, None, bare_b)
    assert "mine" in view_a.text
    assert view_b.useless is True  # a different bare context sees nothing
    assert "" not in builtin.TODO_STORE


@pytest.mark.asyncio
async def test_todo_view_empty_is_useless(tools, context) -> None:
    # fresh context/session so the in-memory store is empty
    fresh = ToolContext(cwd=".", session_id="fresh-empty")
    t = {x.name: x for x in create_tools(fresh)}
    result = await t["todo"].execute("c", {"op": "view"}, None, None, fresh)
    assert result.useless is True


@pytest.mark.asyncio
async def test_todo_done_marks_every_named_item(tools, context) -> None:
    """Regression: ``done`` used to honour ``items[0]`` and silently ignore the
    rest, so a model closing three items watched two of them stay open."""
    await _call(tools, "todo", {"op": "init", "items": ["a", "b", "c"]}, context)

    done = await _call(tools, "todo", {"op": "done", "items": ["a", "b", "c"]}, context)

    assert done.is_error is False
    assert "3/3" in done.text
    view = await _call(tools, "todo", {"op": "view"}, context)
    assert "[ ]" not in view.text
    assert builtin.open_todos("unit-test") == []


@pytest.mark.asyncio
async def test_todo_done_partial_match_keeps_hits_and_names_misses(tools, context) -> None:
    """The error has to be self-correcting: which text missed, and what is open."""
    await _call(tools, "todo", {"op": "init", "items": ["a", "b"]}, context)

    result = await _call(tools, "todo", {"op": "done", "items": ["a", "ghost"]}, context)

    assert result.is_error is True
    assert "'ghost'" in result.text
    assert "- [ ] b" in result.text  # the open item, so no second `view` call
    # The hit is NOT rolled back: real progress must survive a mistyped sibling.
    assert [item["text"] for item in builtin.open_todos("unit-test")] == ["b"]


@pytest.mark.asyncio
async def test_todo_add_appends_and_skips_duplicates(tools, context) -> None:
    """``add`` is the op the guardrail exists for: a requirement arriving
    mid-turn is recordable without rewriting the list, and a retry is a no-op."""
    await _call(tools, "todo", {"op": "init", "items": ["a"]}, context)

    added = await _call(tools, "todo", {"op": "add", "items": ["b", "c"]}, context)
    again = await _call(tools, "todo", {"op": "add", "items": ["b"]}, context)

    assert added.is_error is False and "2 item(s)" in added.text
    assert again.is_error is False and "nothing added" in again.text
    assert [item["text"] for item in builtin.open_todos("unit-test")] == ["a", "b", "c"]


@pytest.mark.asyncio
async def test_todo_add_without_items_is_error(tools, context) -> None:
    result = await _call(tools, "todo", {"op": "add", "items": []}, context)
    assert result.is_error is True


@pytest.mark.asyncio
async def test_todo_block_requires_a_reason(tools, context) -> None:
    """A blocked item with no reason is indistinguishable from abandoned work."""
    await _call(tools, "todo", {"op": "init", "items": ["ship it"]}, context)

    bare = await _call(tools, "todo", {"op": "block", "items": ["ship it"]}, context)
    with_reason = await _call(
        tools,
        "todo",
        {"op": "block", "items": ["ship it"], "reason": "needs the user's call on the domain"},
        context,
    )

    assert bare.is_error is True and "reason" in bare.text
    assert with_reason.is_error is False
    # Blocked is NOT open for the guardrail — that is what makes it an honest
    # stop rather than a way to end a turn on unfinished work.
    assert builtin.open_todos("unit-test") == []
    # A flat init lives in the single implicit "Todos" phase; walk into it.
    assert (
        builtin.TODO_STORE["unit-test"][0]["items"][0]["reason"]
        == "needs the user's call on the domain"
    )


@pytest.mark.asyncio
async def test_todo_drop_abandons_without_claiming_completion(tools, context) -> None:
    await _call(tools, "todo", {"op": "init", "items": ["a", "b"]}, context)

    dropped = await _call(tools, "todo", {"op": "drop", "items": ["b"]}, context)

    assert dropped.is_error is False
    assert builtin.TODO_STORE["unit-test"][0]["items"][1]["status"] == "dropped"
    assert [item["text"] for item in builtin.open_todos("unit-test")] == ["a"]


@pytest.mark.asyncio
async def test_todo_view_renders_all_four_statuses(tools, context) -> None:
    """The panel renders the same four marks; a status the view cannot spell
    would leave the model and the user reading different lists."""
    await _call(tools, "todo", {"op": "init", "items": ["p", "d", "b", "x"]}, context)
    await _call(tools, "todo", {"op": "done", "items": ["d"]}, context)
    await _call(
        tools, "todo", {"op": "block", "items": ["b"], "reason": "waiting on legal"}, context
    )
    await _call(tools, "todo", {"op": "drop", "items": ["x"]}, context)

    view = await _call(tools, "todo", {"op": "view"}, context)

    assert view.text.splitlines() == [
        "- [ ] p",
        "- [x] d",
        "- [~] b — blocked: waiting on legal",
        "- [-] x",
    ]


@pytest.mark.asyncio
async def test_open_todos_is_pending_only_and_copies(tools, context) -> None:
    """The guardrail's single definition of "pending" — the work that may not be
    silently left running — and it hands out copies: the ops mutate item dicts
    in place."""
    await _call(tools, "todo", {"op": "init", "items": ["a", "b"]}, context)
    await _call(tools, "todo", {"op": "done", "items": ["a"]}, context)

    snapshot = builtin.open_todos("unit-test")
    snapshot[0]["text"] = "mutated"

    assert builtin.open_todos("unit-test") == [{"text": "b", "status": "pending"}]
    assert builtin.open_todos("no-such-session") == []


@pytest.mark.asyncio
async def test_blocked_todos_is_blocked_only_and_copies(tools, context) -> None:
    """``blocked_todos`` is ``open_todos``'s mirror: the blocked subset, copies
    (the ops mutate item dicts in place), and ``[]`` for an unknown session. It
    feeds the guardrail's reconciliation pass, so selecting pending here would
    nudge the model back to work it has honestly parked."""
    await _call(tools, "todo", {"op": "init", "items": ["a", "b", "c"]}, context)
    await _call(tools, "todo", {"op": "done", "items": ["a"]}, context)
    await _call(
        tools,
        "todo",
        {"op": "block", "items": ["b"], "reason": "waiting on legal"},
        context,
    )

    snapshot = builtin.blocked_todos("unit-test")
    assert snapshot == [{"text": "b", "status": "blocked", "reason": "waiting on legal"}]
    snapshot[0]["text"] = "mutated"

    assert [item["text"] for item in builtin.blocked_todos("unit-test")] == ["b"]
    assert builtin.blocked_todos("no-such-session") == []
    # The two projections are disjoint and cut the same store by status.
    assert [item["text"] for item in builtin.open_todos("unit-test")] == ["c"]


@pytest.mark.asyncio
async def test_todo_fingerprint_tracks_the_whole_list(tools, context) -> None:
    """The latch compares the FULL list: a change among settled items is still
    a change, and the pending subsequence alone cannot see it."""
    await _call(tools, "todo", {"op": "init", "items": ["a", "b"]}, context)
    await _call(tools, "todo", {"op": "done", "items": ["a"]}, context)
    before = builtin.todo_fingerprint("unit-test")

    await _call(tools, "todo", {"op": "drop", "items": ["a"]}, context)

    # The fingerprint is now a 4-tuple carrying phase identity and the blocked
    # reason (design §5.2 + the round-1 remediation); a flat init reports the
    # implicit "Todos" phase name for every item, and an item with no reason
    # contributes "".
    assert before == (("Todos", "a", "done", ""), ("Todos", "b", "pending", ""))
    assert builtin.todo_fingerprint("unit-test") == (
        ("Todos", "a", "dropped", ""),
        ("Todos", "b", "pending", ""),
    )
    assert builtin.todo_fingerprint("no-such-session") == ()


@pytest.mark.asyncio
async def test_todo_fingerprint_moves_when_a_blocked_reason_is_rewritten(tools, context) -> None:
    """``block`` on an ALREADY-blocked item rewrites ``reason`` in place and
    leaves the status alone, so the status-bearing tuple of the phased change
    called that list unmoved — the reminder kept rendering the old condition and
    the expiry check could never retire it. The reason is part of the
    fingerprint so a corrected condition IS movement."""
    await _call(tools, "todo", {"op": "init", "items": ["b"]}, context)
    await _call(
        tools,
        "todo",
        {"op": "block", "items": ["b"], "reason": "waiting on legal"},
        context,
    )
    before = builtin.todo_fingerprint("unit-test")

    await _call(
        tools,
        "todo",
        {"op": "block", "items": ["b"], "reason": "legal cleared it; waiting on finance"},
        context,
    )

    assert before == (("Todos", "b", "blocked", "waiting on legal"),)
    assert builtin.todo_fingerprint("unit-test") == (
        ("Todos", "b", "blocked", "legal cleared it; waiting on finance"),
    )
    # The status never moved — the reason alone is what the latch has to see.
    assert builtin.TODO_STORE["unit-test"][0]["items"][0]["status"] == "blocked"


# --- phased todos -----------------------------------------------------------


@pytest.mark.asyncio
async def test_todo_phased_init_builds_phases(tools, context) -> None:
    """A phased ``init`` writes one group per phase, its texts becoming the same
    pending item dicts every other op already handles."""
    result = await _call(
        tools,
        "todo",
        {
            "op": "init",
            "phases": [
                {"phase": "Foundation", "items": ["scaffold", "wire config"]},
                {"phase": "Verification", "items": ["run gate"]},
            ],
        },
        context,
    )

    assert result.is_error is False and "3 item(s) across 2 phase(s)" in result.text
    store = builtin.TODO_STORE["unit-test"]
    assert [phase["name"] for phase in store] == ["Foundation", "Verification"]
    assert [item["text"] for item in store[0]["items"]] == ["scaffold", "wire config"]


@pytest.mark.asyncio
async def test_todo_flat_init_is_one_implicit_phase(tools, context) -> None:
    """The back-compat lever: a flat init lives in one implicit \"Todos\" phase,
    so an existing caller sees the identical list."""
    await _call(tools, "todo", {"op": "init", "items": ["a", "b"]}, context)

    store = builtin.TODO_STORE["unit-test"]
    assert len(store) == 1
    assert store[0]["name"] == "Todos"
    assert [item["text"] for item in store[0]["items"]] == ["a", "b"]


@pytest.mark.asyncio
async def test_todo_init_rejects_both_phases_and_items(tools, context) -> None:
    """``phases`` and flat ``items`` are two spellings of one list; accepting
    both is ambiguous about which wins, so it must fail loud."""
    result = await _call(
        tools,
        "todo",
        {"op": "init", "phases": [{"phase": "A", "items": ["x"]}], "items": ["y"]},
        context,
    )

    assert result.is_error is True and "not both" in result.text


@pytest.mark.asyncio
async def test_todo_add_into_new_and_existing_and_implicit_phase(tools, context) -> None:
    """``add`` appends into the named phase, lazily creating it; with no phase
    it targets the implicit \"Todos\"; dedupe is WITHIN the target phase."""
    await _call(tools, "todo", {"op": "init", "items": ["a"]}, context)

    into_new = await _call(tools, "todo", {"op": "add", "items": ["x"], "phase": "Extra"}, context)
    into_existing = await _call(
        tools, "todo", {"op": "add", "items": ["y"], "phase": "Extra"}, context
    )
    into_implicit = await _call(tools, "todo", {"op": "add", "items": ["b"]}, context)

    assert into_new.is_error is False and "1 item(s)" in into_new.text
    assert into_existing.is_error is False
    assert into_implicit.is_error is False
    store = builtin.TODO_STORE["unit-test"]
    assert [phase["name"] for phase in store] == ["Todos", "Extra"]
    assert [item["text"] for item in store[0]["items"]] == ["a", "b"]
    assert [item["text"] for item in store[1]["items"]] == ["x", "y"]


@pytest.mark.asyncio
async def test_todo_add_dedupe_is_per_phase(tools, context) -> None:
    """The same text pending in another phase is a different task; dedupe must
    not collapse across phases and silently drop it."""
    await _call(
        tools,
        "todo",
        {"op": "init", "phases": [{"phase": "A", "items": ["shared"]}]},
        context,
    )

    added = await _call(tools, "todo", {"op": "add", "items": ["shared"], "phase": "B"}, context)

    assert added.is_error is False and "1 item(s)" in added.text
    assert [item["text"] for item in builtin.open_todos("unit-test")] == ["shared", "shared"]


@pytest.mark.asyncio
async def test_todo_done_by_phase_resolves_every_open_item_idempotently(tools, context) -> None:
    """A phase target resolves every currently-open item in it at once, and a
    re-issue on a settled phase resolves nothing and reports it cleanly."""
    await _call(
        tools,
        "todo",
        {
            "op": "init",
            "phases": [
                {"phase": "Foundation", "items": ["scaffold", "wire config"]},
                {"phase": "Verification", "items": ["run gate"]},
            ],
        },
        context,
    )

    first = await _call(tools, "todo", {"op": "done", "phase": "Foundation"}, context)
    again = await _call(tools, "todo", {"op": "done", "phase": "Foundation"}, context)

    assert first.is_error is False and "scaffold" in first.text and "wire config" in first.text
    assert again.is_error is False and "No open items in phase 'Foundation'" in again.text
    # Only Foundation was resolved; Verification is untouched and still open.
    assert [item["text"] for item in builtin.open_todos("unit-test")] == ["run gate"]


@pytest.mark.asyncio
async def test_todo_block_and_drop_by_phase(tools, context) -> None:
    """``block``/``drop`` accept a phase target too; block still requires a
    reason, and drop leaves no open work behind in the phase."""
    await _call(
        tools,
        "todo",
        {"op": "init", "phases": [{"phase": "P", "items": ["a", "b"]}]},
        context,
    )

    bare_block = await _call(tools, "todo", {"op": "block", "phase": "P"}, context)
    blocked = await _call(
        tools, "todo", {"op": "block", "phase": "P", "reason": "waiting on legal"}, context
    )

    assert bare_block.is_error is True and "reason" in bare_block.text
    assert blocked.is_error is False
    # Blocked is not PENDING work: the guardrail reconciles it through
    # ``blocked_todos`` instead, so it never shows up here as work to resume.
    assert builtin.open_todos("unit-test") == []
    assert [item["text"] for item in builtin.blocked_todos("unit-test")] == ["a", "b"]
    assert all(item["status"] == "blocked" for item in builtin.TODO_STORE["unit-test"][0]["items"])


@pytest.mark.asyncio
async def test_todo_done_by_phase_unknown_phase_is_error(tools, context) -> None:
    await _call(tools, "todo", {"op": "init", "items": ["a"]}, context)
    result = await _call(tools, "todo", {"op": "done", "phase": "Ghost"}, context)
    assert result.is_error is True and "Ghost" in result.text


@pytest.mark.asyncio
async def test_todo_done_by_items_searches_across_phases(tools, context) -> None:
    """A text form must find its item wherever it lives, so the model need not
    know which phase holds it; the first-not-in-target idempotency survives."""
    await _call(
        tools,
        "todo",
        {
            "op": "init",
            "phases": [
                {"phase": "A", "items": ["one"]},
                {"phase": "B", "items": ["two"]},
            ],
        },
        context,
    )

    done = await _call(tools, "todo", {"op": "done", "items": ["two"]}, context)
    # Idempotent re-issue: closing an already-closed text is not an error.
    again = await _call(tools, "todo", {"op": "done", "items": ["two"]}, context)

    assert done.is_error is False and "two" in done.text
    assert again.is_error is False
    assert [item["text"] for item in builtin.open_todos("unit-test")] == ["one"]


@pytest.mark.asyncio
async def test_todo_view_groups_by_phase_with_progress(tools, context) -> None:
    """``view`` echoes phase headers with per-phase (done/total) so the receipt
    mirrors the dock panel."""
    await _call(
        tools,
        "todo",
        {
            "op": "init",
            "phases": [
                {"phase": "Foundation", "items": ["scaffold", "wire config"]},
                {"phase": "Verification", "items": ["run gate"]},
            ],
        },
        context,
    )
    await _call(tools, "todo", {"op": "done", "items": ["scaffold"]}, context)

    view = await _call(tools, "todo", {"op": "view"}, context)

    # Header spelling mirrors the dock panel's ``PhaseName · done/total`` exactly
    # (U5) — one grammar across both surfaces.
    assert view.text.splitlines() == [
        "Foundation · 1/2",
        "- [x] scaffold",
        "- [ ] wire config",
        "Verification · 0/1",
        "- [ ] run gate",
    ]


@pytest.mark.asyncio
async def test_todo_view_single_implicit_phase_is_headerless(tools, context) -> None:
    """The single implicit \"Todos\" phase renders HEADERLESS, byte-identical to
    the pre-phases flat output."""
    await _call(tools, "todo", {"op": "init", "items": ["a", "b"]}, context)

    view = await _call(tools, "todo", {"op": "view"}, context)

    assert view.text.splitlines() == ["- [ ] a", "- [ ] b"]


def test_todo_as_phases_coerces_legacy_flat_list() -> None:
    """The one coercion every reader uses: a legacy flat list becomes one
    implicit \"Todos\" phase; an already-phased list passes through."""
    flat = [{"text": "a", "status": "pending"}]
    coerced = builtin._as_phases(flat)
    assert coerced == [{"name": "Todos", "items": [{"text": "a", "status": "pending"}]}]

    phased = [{"name": "P", "items": [{"text": "b", "status": "pending"}]}]
    assert builtin._as_phases(phased) is phased


def test_todo_fingerprint_moves_on_phase_rename_and_item_move() -> None:
    """A four-element fingerprint sees phase-level movement a 2-tuple was blind to."""
    builtin.TODO_STORE["unit-test"] = [
        {"name": "A", "items": [{"text": "x", "status": "pending"}]},
    ]
    before = builtin.todo_fingerprint("unit-test")

    # A phase rename is movement.
    builtin.TODO_STORE["unit-test"][0]["name"] = "B"
    renamed = builtin.todo_fingerprint("unit-test")

    assert before == (("A", "x", "pending", ""),)
    assert renamed == (("B", "x", "pending", ""),)
    assert before != renamed


# ---------------------------------------------------------------------------
# wake
# ---------------------------------------------------------------------------


class _FakeScheduler:
    """Minimal stand-in exposing the surface the wake tool reads."""

    def __init__(self) -> None:
        self._schedules: list[Any] = []

    @property
    def schedules(self) -> list[Any]:
        return self._schedules

    async def update(self, schedules) -> None:
        self._schedules = list(schedules)


def test_wake_builder_returns_none_without_scheduler(tmp_path) -> None:
    # RT-17: createIf — no scheduler on the context, no wake tool at all.
    assert builtin.build_wake_tool(ToolContext(cwd=str(tmp_path))) is None
    assert "wake" not in {t.name for t in create_tools(ToolContext(cwd=str(tmp_path)))}

    with_scheduler = ToolContext(cwd=str(tmp_path), session_id="s", wake_scheduler=_FakeScheduler())
    tool = builtin.build_wake_tool(with_scheduler)
    assert tool is not None and tool.name == "wake"


@pytest.mark.asyncio
async def test_wake_create_list_cancel(tmp_path) -> None:
    scheduler = _FakeScheduler()
    context = ToolContext(cwd=str(tmp_path), session_id="s", wake_scheduler=scheduler)
    tools = {t.name: t for t in create_tools(context)}

    created = await tools["wake"].execute(
        "c", {"op": "create", "message": "standup", "in": "30m"}, None, None, context
    )
    assert created.is_error is False
    assert len(scheduler.schedules) == 1
    schedule_id = scheduler.schedules[0].id

    listed = await tools["wake"].execute("c", {"op": "list"}, None, None, context)
    assert schedule_id in listed.text

    cancelled = await tools["wake"].execute(
        "c", {"op": "cancel", "id": schedule_id}, None, None, context
    )
    assert cancelled.is_error is False
    assert scheduler.schedules == []


@pytest.mark.asyncio
async def test_the_wake_writer_stamps_who_wrote_the_message(tmp_path) -> None:
    """The agent's own create is model-authored; the desktop owner command is not.

    ``WakeSchedule.origin`` is what the divergence guard reads to decide whether a
    fired wake's message may explain a project root. The agent's ``wake`` tool
    leaves the default (``tool`` — the model scheduled itself), while the desktop
    owner command reaches this SAME helper through
    ``Session.route_shared_slash("wake", …)`` and must say ``desktop``: no user
    turn is ever synthesised for a wake, so a row stamped model-authored would
    let the guard tell the operator their own instruction was never given.
    """
    scheduler = _FakeScheduler()
    context = ToolContext(cwd=str(tmp_path), session_id="s", wake_scheduler=scheduler)
    tools = {t.name: t for t in create_tools(context)}

    await tools["wake"].execute(
        "c", {"op": "create", "message": "agent text", "in": "30m"}, None, None, context
    )
    desktop = builtin.WakeParams.model_validate(
        {"op": "create", "message": "person text", "in": "30m"}
    )
    await builtin._wake_create("d", desktop, scheduler, int(time.time() * 1000), origin="desktop")

    assert [row.origin for row in scheduler.schedules] == ["tool", "desktop"]
    assert [row.message_author for row in scheduler.schedules] == ["model", "operator"]


@pytest.mark.asyncio
async def test_wake_create_carries_notify_and_the_schema_advertises_it(tmp_path) -> None:
    # §14.4: both halves — the field is on the schema the model reads, and it
    # plumbs through to the schedule the delivery later reads. Either half
    # alone would rot silently.
    scheduler = _FakeScheduler()
    context = ToolContext(cwd=str(tmp_path), session_id="s", wake_scheduler=scheduler)
    tools = {t.name: t for t in create_tools(context)}
    assert "notify" in builtin.WakeParams.model_json_schema()["properties"]

    await tools["wake"].execute(
        "c", {"op": "create", "message": "loud", "in": "30m", "notify": True}, None, None, context
    )
    await tools["wake"].execute(
        "c", {"op": "create", "message": "quiet", "in": "30m"}, None, None, context
    )
    by_message = {s.message: s for s in scheduler.schedules}
    assert by_message["loud"].notify is True
    assert by_message["quiet"].notify is False


@pytest.mark.asyncio
async def test_wake_list_shows_duration_grammar(tmp_path) -> None:
    # RT-26: repeat intervals render in duration grammar (1h), not seconds.
    scheduler = _FakeScheduler()
    context = ToolContext(cwd=str(tmp_path), session_id="s", wake_scheduler=scheduler)
    tools = {t.name: t for t in create_tools(context)}
    await tools["wake"].execute(
        "c",
        {"op": "create", "message": "hourly", "in": "10m", "every": "1h"},
        None,
        None,
        context,
    )
    listed = await tools["wake"].execute("c", {"op": "list"}, None, None, context)
    assert "every 1h" in listed.text
    assert "3600s" not in listed.text


@pytest.mark.asyncio
async def test_wake_create_requires_timing(tmp_path) -> None:
    scheduler = _FakeScheduler()
    context = ToolContext(cwd=str(tmp_path), session_id="s", wake_scheduler=scheduler)
    tools = {t.name: t for t in create_tools(context)}
    result = await tools["wake"].execute(
        "c", {"op": "create", "message": "hi"}, None, None, context
    )
    assert result.is_error is True


# ---------------------------------------------------------------------------
# argument validation and error safety (RT-29/RT-31)
# ---------------------------------------------------------------------------


def test_cold_refusals_do_not_import_the_build_watcher(tmp_path) -> None:
    # Collection already imports the runtime. A host without a reaper must
    # reject the very first call even if the old install is no longer readable.
    script = r"""
import asyncio, sys
from local_operator.harness.types import FAULT_KEY, ToolContext
from local_operator.tools.registry import create_tools

ctx = ToolContext(cwd=sys.argv[1], session_id="dead00000002", subagent_launcher=lambda: None)
tools = {t.name: t for t in create_tools(ctx)}
assert "local_operator.buildwatch" not in sys.modules
opened = []

def deny_watcher(event, args):
    if event == "open" and "buildwatch." in str(args[0]):
        opened.append(args[0])
        raise FileNotFoundError(args[0])

async def check():
    sys.addaudithook(deny_watcher)
    calls = [("sessions", dict(op="peek", session="example")), ("glob", dict(pattern="x"))]
    for name, args in calls:
        result = await tools[name].execute("t", dict(args, badfield=True), None, None, ctx)
        assert result.is_error and result.details[FAULT_KEY] == "invalid_arguments", result
        print(result.text)
    assert not opened and "local_operator.buildwatch" not in sys.modules, opened

asyncio.run(check())
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == (
        f"`badfield` is not a sessions parameter. {builtin._sessions_accepted_clause('peek')} "
        "Call op='help' for the full per-op reference.\n"
        "invalid arguments:\n- badfield: Extra inputs are not permitted\n"
    )


@pytest.mark.asyncio
async def test_pydantic_validation_errors_are_clean(tools, context) -> None:
    # RT-29: every tool returns 'invalid arguments:' lines, never a traceback.
    cases = {
        "bash": {"timeout": "soon"},
        "read": {"range": 5},
        "write": {"path": "x", "content": "y", "extra": 1},
        "edit": {"path": "x", "old_text": "a"},
        "glob": {"pattern": 7},
        "grep": {"case": "yes"},
        "todo": {"op": "bogus"},
    }
    for name, args in cases.items():
        result = await _call(tools, name, args, context)
        assert result.is_error is True, name
        assert result.text.startswith("invalid arguments:"), name
        assert "Traceback" not in result.text, name


@pytest.mark.asyncio
async def test_unexpected_exception_becomes_error_result(tools, context, monkeypatch) -> None:
    # RT-31: force a genuine internal RuntimeError; the guard converts it.
    monkeypatch.setattr(Path, "exists", lambda self: (_ for _ in ()).throw(RuntimeError("boom")))
    result = await _call(tools, "read", {"path": "ghost.txt"}, context)
    assert result.is_error is True
    assert "failed unexpectedly" in result.text


# ---------------------------------------------------------------------------
# ToolResult invariant sweep (RT-28)
# ---------------------------------------------------------------------------

#: (tool name, args, needs_scheduler) — one representative call per tool,
#: chosen to exercise success AND the useless/error shapes.
_SWEEP_CASES: list[tuple[str, dict[str, Any]]] = [
    ("bash", {"command": "echo sweep"}),
    ("read", {"path": "sweep.txt"}),
    ("read", {"path": "ghost-sweep.txt"}),
    ("read", {"path": "sweep.txt", "range": "900-999"}),
    ("write", {"path": "sweep.txt", "content": "a\nb\n"}),
    ("edit", {"path": "sweep.txt", "old_text": "a", "new_text": "c"}),
    ("edit", {"path": "sweep.txt", "old_text": "zzz", "new_text": "c"}),
    ("glob", {"pattern": "*.txt"}),
    ("glob", {"pattern": "*.nomatch-sweep"}),
    ("grep", {"pattern": "sweep-me"}),
    ("grep", {"pattern": "zzz_no_such_sweep"}),
    ("todo", {"op": "init", "items": ["sweep"]}),
    ("todo", {"op": "view"}),
    ("wake", {"op": "list"}),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name,args", _SWEEP_CASES, ids=lambda v: str(v)[:60])
async def test_tool_result_invariants(tmp_path, tool_name, args) -> None:
    # RT-28: useless XOR is_error on every result a tool can produce, and
    # useless always carries details['useless'].
    scheduler = _FakeScheduler()
    context = ToolContext(cwd=str(tmp_path), session_id="sweep", wake_scheduler=scheduler)
    tools = {t.name: t for t in create_tools(context)}
    (tmp_path / "sweep.txt").write_text("a\nb\nsweep-me\n")

    result = await tools[tool_name].execute("c", args, None, None, context)

    assert isinstance(result, ToolResult)
    assert result.tool_call_id == "c"
    assert result.tool_name == tool_name
    assert result.text  # never an empty block (providers reject those)
    assert not (
        result.useless and result.is_error
    ), f"{tool_name}: useless and is_error are mutually exclusive"
    if result.useless:
        assert isinstance(result.details, dict)
        assert result.details.get("useless") is True


# ---------------------------------------------------------------------------
# edit: multi-hunk, whitespace tolerance, anchor_line
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_edit_multi_hunk_applies_all_in_one_call(tools, context, tmp_path) -> None:
    await _call(
        tools,
        "write",
        {"path": "m.py", "content": "alpha\nmiddle\nbeta\nmiddle\ngamma\n"},
        context,
    )
    result = await _call(
        tools,
        "edit",
        {
            "path": "m.py",
            "edits": [
                {"old_text": "alpha", "new_text": "ALPHA"},
                {"old_text": "beta", "new_text": "BETA"},
                {"old_text": "gamma", "new_text": "GAMMA"},
            ],
        },
        context,
    )
    assert result.is_error is False
    assert (tmp_path / "m.py").read_text() == "ALPHA\nmiddle\nBETA\nmiddle\nGAMMA\n"
    assert "3 hunk(s)" in result.text


@pytest.mark.asyncio
async def test_read_classification_and_bytes_share_the_write_transaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A writer cannot swap the file between read sniffing and its byte snapshot."""
    path = tmp_path / "snapshot.txt"
    path.write_text("before")
    sniff_entered = threading.Event()
    release_sniff = threading.Event()
    real_sniff = builtin.sniff_image_file

    def blocked_sniff(target: str):
        # Capture classification, then give the writer a deterministic window.
        # Without one shared transaction it commits `after` during the sleep,
        # so the read's earlier checks describe different returned bytes.
        info = real_sniff(target)
        sniff_entered.set()
        assert release_sniff.wait(timeout=2)
        time.sleep(0.05)
        return info

    def writer() -> None:
        assert sniff_entered.wait(timeout=2)
        release_sniff.set()
        builtin._write_file_result(path, "after")

    monkeypatch.setattr(builtin, "sniff_image_file", blocked_sniff)
    writer_thread = threading.Thread(target=writer)
    writer_thread.start()
    context = ToolContext(cwd=str(tmp_path))
    result = await builtin.execute_read(
        "read-snapshot",
        {"path": "snapshot.txt", "raw": True},
        None,
        None,
        context,
    )
    await asyncio.to_thread(writer_thread.join, 2)

    assert not writer_thread.is_alive()
    assert not result.is_error
    assert "before" in result.text
    assert "after" not in result.text
    assert path.read_text() == "after"


@pytest.mark.asyncio
async def test_concurrent_edits_share_one_file_transaction(
    tools,
    context,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Separate AgentLoops cannot both read the same original and lose one edit."""
    path = tmp_path / "shared.txt"
    path.write_text("alpha\nbeta\n")

    real_match = builtin._match_windows

    def delayed_match(content: str, old_text: str):
        # Both unlocked transactions read the original before this sleep and
        # then overwrite one another. The process-wide path stripe makes the
        # second transaction enter only after the first has committed.
        time.sleep(0.05)
        return real_match(content, old_text)

    monkeypatch.setattr(builtin, "_match_windows", delayed_match)
    first, second = await asyncio.gather(
        _call(
            tools,
            "edit",
            {"path": "shared.txt", "old_text": "alpha", "new_text": "ALPHA"},
            context,
        ),
        _call(
            tools,
            "edit",
            {"path": "shared.txt", "old_text": "beta", "new_text": "BETA"},
            context,
        ),
    )

    assert not first.is_error and not second.is_error
    assert path.read_text() == "ALPHA\nBETA\n"


@pytest.mark.asyncio
async def test_hardlink_aliases_share_one_file_transaction(
    tools,
    context,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Distinct path spellings of one inode cannot lose a concurrent edit."""
    path = tmp_path / "shared.txt"
    alias = tmp_path / "alias.txt"
    path.write_text("alpha\nbeta\n")
    os.link(path, alias)

    real_match = builtin._match_windows

    def delayed_match(content: str, old_text: str):
        time.sleep(0.05)
        return real_match(content, old_text)

    monkeypatch.setattr(builtin, "_match_windows", delayed_match)
    first, second = await asyncio.gather(
        _call(
            tools,
            "edit",
            {"path": "shared.txt", "old_text": "alpha", "new_text": "ALPHA"},
            context,
        ),
        _call(
            tools,
            "edit",
            {"path": "alias.txt", "old_text": "beta", "new_text": "BETA"},
            context,
        ),
    )

    assert not first.is_error and not second.is_error
    assert path.read_text() == "ALPHA\nBETA\n"
    assert alias.read_text() == "ALPHA\nBETA\n"


@pytest.mark.asyncio
async def test_create_transition_keeps_the_path_transaction_stripe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second writer cannot bypass the creator after the inode appears."""
    path = tmp_path / "new.txt"
    created = threading.Event()
    release_first = threading.Event()
    state_lock = threading.Lock()
    active = 0
    peak = 0
    real_locked = builtin._write_file_result_locked

    def observed_locked(target: Path, content: str):
        nonlocal active, peak
        with state_lock:
            active += 1
            peak = max(peak, active)
        try:
            result = real_locked(target, content)
            if content == "first":
                created.set()
                assert release_first.wait(timeout=2)
            return result
        finally:
            with state_lock:
                active -= 1

    monkeypatch.setattr(builtin, "_write_file_result_locked", observed_locked)
    first = asyncio.create_task(asyncio.to_thread(builtin._write_file_result, path, "first"))
    assert await asyncio.to_thread(created.wait, 1)
    second = asyncio.create_task(asyncio.to_thread(builtin._write_file_result, path, "second"))
    try:
        await asyncio.sleep(0.05)
        assert peak == 1
        assert not second.done(), "existing-inode stripe bypassed the creator"
    finally:
        release_first.set()
    await asyncio.gather(first, second)

    assert path.read_text() == "second"


@pytest.mark.asyncio
async def test_edit_whitespace_tolerant_match_reindents(tools, context, tmp_path) -> None:
    """old_text written at the wrong indentation still matches, and the
    replacement is re-indented to the FILE's level — the edit written from a
    structural summary or memory works instead of erroring."""
    await _call(
        tools,
        "write",
        {"path": "t.py", "content": "class A:\n    def foo(self):\n        return 1\n"},
        context,
    )
    # The model wrote the body at 2 spaces while the file uses 8.
    result = await _call(
        tools,
        "edit",
        {
            "path": "t.py",
            "edits": [
                {"old_text": "def foo(self):\n  return 1", "new_text": "def foo(self):\n  return 2"}
            ],
        },
        context,
    )
    assert result.is_error is False
    assert (tmp_path / "t.py").read_text() == ("class A:\n    def foo(self):\n        return 2\n")


@pytest.mark.asyncio
async def test_edit_anchor_line_disambiguates(tools, context, tmp_path) -> None:
    await _call(tools, "write", {"path": "d.txt", "content": "foo\nfoo\nfoo\n"}, context)
    result = await _call(
        tools,
        "edit",
        {"path": "d.txt", "old_text": "foo", "new_text": "WON", "anchor_line": 3},
        context,
    )
    assert result.is_error is False
    assert (tmp_path / "d.txt").read_text() == "foo\nfoo\nWON\n"


@pytest.mark.asyncio
async def test_edit_rejects_both_forms_at_once(tools, context, tmp_path) -> None:
    await _call(tools, "write", {"path": "x.txt", "content": "abc\n"}, context)
    result = await _call(
        tools,
        "edit",
        {
            "path": "x.txt",
            "old_text": "abc",
            "new_text": "zzz",
            "edits": [{"old_text": "abc", "new_text": "zzz"}],
        },
        context,
    )
    assert result.is_error is True
    assert (tmp_path / "x.txt").read_text() == "abc\n"


@pytest.mark.asyncio
async def test_edit_tolerant_ambiguity_still_errors(tools, context, tmp_path) -> None:
    """Tolerance widens matching, so its ambiguity discipline matters more:
    two strip-equal candidates with no anchor and no replace_all refuse."""
    await _call(tools, "write", {"path": "amb.txt", "content": "  foo\nbar\n  foo\n"}, context)
    result = await _call(
        tools,
        "edit",
        {"path": "amb.txt", "old_text": "foo", "new_text": "X"},
        context,
    )
    # Exact match fails (file lines are indented); tolerant matches twice.
    assert result.is_error is True
    assert "2 places" in result.text


# ---------------------------------------------------------------------------
# read: Python structural summaries
# ---------------------------------------------------------------------------


def _summary_py() -> str:
    body = "\n".join(f"    # filler {i}" for i in range(120))
    return (
        '"""Module doc."""\n'
        "import os\n"
        "from pathlib import Path\n"
        "\n"
        "def helper(one, two=2) -> int:\n"
        '    """Helper doc."""\n'
        f"{body}\n"
        "    return one + two\n"
        "\n"
        "class Widget(Base):\n"
        '    """Widget doc."""\n'
        "\n"
        "    def render(self) -> str:\n"
        "        return 'w'\n"
        "\n"
        "    async def load(self):\n"
        "        pass\n"
    )


@pytest.mark.asyncio
async def test_read_python_structural_summary_default(tools, context, tmp_path) -> None:
    (tmp_path / "big.py").write_text(_summary_py())
    result = await _call(tools, "read", {"path": "big.py"}, context)
    assert result.is_error is False
    assert "structural summary" in result.text
    assert "def helper(one, two=2) -> int" in result.text
    assert "class Widget(Base):" in result.text
    assert "async def load(self)" in result.text
    assert '"Widget doc.' in result.text
    assert "[imports: 2 (elided)]" in result.text
    # Line ranges ride every symbol so the footer's range advice is actionable.
    assert "L5-" in result.text
    # Bodies are elided — the filler is the proof it is not the raw body.
    assert "filler 50" not in result.text
    assert "bodies elided" in result.text


@pytest.mark.asyncio
async def test_read_raw_and_range_bypass_summary(tools, context, tmp_path) -> None:
    (tmp_path / "big.py").write_text(_summary_py())
    raw = await _call(tools, "read", {"path": "big.py", "raw": True}, context)
    assert "filler 50" in raw.text
    ranged = await _call(tools, "read", {"path": "big.py", "range": "1-3"}, context)
    assert "Module doc" in ranged.text
    assert "def helper" not in ranged.text


@pytest.mark.asyncio
async def test_read_summary_falls_back_on_syntax_error(tools, context, tmp_path) -> None:
    broken = "def broken(:\n" + "\n".join(f"# pad {i}" for i in range(100)) + "\n"
    (tmp_path / "broken.py").write_text(broken)
    result = await _call(tools, "read", {"path": "broken.py"}, context)
    assert "structural summary" not in result.text
    assert "def broken(:" in result.text


def _oversized_guidance(head: str = "Head section") -> str:
    filler = "\n".join(f"padding line {i}" for i in range(900))
    body = f"# Project\n\n## {head}\n\n{filler}\n"
    for index in range(3):
        body += f"\n## Late section {index}\n\nrule {index} lives here.\n"
    return body


def _injected_session(tmp_path: Path) -> tuple[dict[str, AgentTool], ToolContext]:
    """Tools whose context carries the record a real session would build:
    the same ``load_repo_guidance_with_record`` call session_factory makes."""
    from local_operator.context_files import load_repo_guidance_with_record

    _, record = load_repo_guidance_with_record(tmp_path)
    ctx = ToolContext(cwd=str(tmp_path), session_id="unit-test", injected_guidance=record)
    return {tool.name: tool for tool in create_tools(ctx)}, ctx


@pytest.mark.asyncio
async def test_read_whole_injected_guidance_returns_section_index(tmp_path) -> None:
    """A whole-file read of the AGENTS.md this session's prompt carries returns
    the section index, not the 8 KiB clamp that mostly repeats the head."""
    (tmp_path / ".git").mkdir()
    (tmp_path / "AGENTS.md").write_text(_oversized_guidance())
    tools, ctx = _injected_session(tmp_path)
    result = await _call(tools, "read", {"path": "AGENTS.md"}, ctx)
    assert result.is_error is False
    assert "already in your system prompt" in result.text
    assert re.search(r"- L\d+-\d+: Late section 2", result.text)
    # No body lines: neither the duplicated head nor the tail ships inline.
    assert "padding line 5" not in result.text
    assert "rule 2 lives here." not in result.text
    assert (result.details or {}).get("guidance_index") is True


@pytest.mark.asyncio
async def test_read_guidance_edited_after_start_is_a_plain_read(tmp_path) -> None:
    # R1-1: the prompt was built from the OLD head; claiming the new head is
    # "already in your system prompt" would hide the edit from its author.
    (tmp_path / ".git").mkdir()
    (tmp_path / "AGENTS.md").write_text(_oversized_guidance())
    tools, ctx = _injected_session(tmp_path)
    (tmp_path / "AGENTS.md").write_text(_oversized_guidance(head="Edited head"))
    result = await _call(tools, "read", {"path": "AGENTS.md"}, ctx)
    assert "already in your system prompt" not in result.text
    assert "Edited head" in result.text
    assert "truncated at" in result.text


@pytest.mark.asyncio
async def test_read_guidance_created_after_start_is_a_plain_read(tmp_path) -> None:
    (tmp_path / ".git").mkdir()
    tools, ctx = _injected_session(tmp_path)  # nothing injected
    (tmp_path / "AGENTS.md").write_text(_oversized_guidance())
    result = await _call(tools, "read", {"path": "AGENTS.md"}, ctx)
    assert "already in your system prompt" not in result.text
    assert "padding line 5" in result.text


@pytest.mark.asyncio
async def test_read_guidance_range_raw_and_foreign_files_stay_exact(tmp_path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / "AGENTS.md").write_text(_oversized_guidance())
    tools, ctx = _injected_session(tmp_path)
    ranged = await _call(tools, "read", {"path": "AGENTS.md", "range": "3-3"}, ctx)
    assert ranged.text == "3| ## Head section"
    raw = await _call(tools, "read", {"path": "AGENTS.md", "raw": True}, ctx)
    assert "padding line 5" in raw.text and "already in your system prompt" not in raw.text
    # An AGENTS.md this prompt did NOT carry (a sibling repo) is never shaped.
    other = tmp_path.parent / f"{tmp_path.name}-other"
    (other / ".git").mkdir(parents=True)
    (other / "AGENTS.md").write_text(_oversized_guidance())
    foreign = await _call(tools, "read", {"path": str(other / "AGENTS.md")}, ctx)
    assert "already in your system prompt" not in foreign.text
    assert "padding line 5" in foreign.text


@pytest.mark.asyncio
async def test_read_guidance_under_the_read_clamp_stays_whole(tmp_path) -> None:
    # R1-4 / Q1: larger than the 4 KiB injected head but under the 8 KiB read
    # clamp: one plain read returns the whole file, an index would cost two.
    (tmp_path / ".git").mkdir()
    body = "# Project\n\n" + "\n".join(f"rule line {i}" for i in range(400)) + "\n## Tail\n\nend\n"
    assert 4096 < len(body) < 8 * 1024
    (tmp_path / "AGENTS.md").write_text(body)
    tools, ctx = _injected_session(tmp_path)
    assert ctx.injected_guidance, "fixture must be injected for this to test the gate"
    result = await _call(tools, "read", {"path": "AGENTS.md"}, ctx)
    assert "already in your system prompt" not in result.text
    assert "rule line 399" in result.text and "end" in result.text


@pytest.mark.asyncio
async def test_read_short_python_file_stays_raw(tools, context, tmp_path) -> None:
    (tmp_path / "small.py").write_text("def a():\n    return 1\n")
    result = await _call(tools, "read", {"path": "small.py"}, context)
    assert "structural summary" not in result.text
    assert "def a():" in result.text


# ---------------------------------------------------------------------------
# grep/glob: context lines, skip, gitignore
# ---------------------------------------------------------------------------


@pytest.fixture
def python_engine(monkeypatch):
    """Pin the pure-Python scan so filesystem assertions are deterministic
    regardless of whether the host running the tests has ripgrep."""
    monkeypatch.setenv("LOCAL_OPERATOR_GREP_ENGINE", "python")


@pytest.mark.usefixtures("python_engine")
@pytest.mark.asyncio
async def test_grep_context_lines_render_groups(tools, context, tmp_path) -> None:
    # Matches at lines 2 and 7 with -C1 leave a real gap (lines 4-5 unsent),
    # which is what a `--` group separator is FOR; adjacent context blocks
    # render contiguously by design, like sed output.
    (tmp_path / "c.txt").write_text("one\ntwo MATCH\nthree\nfour\nfive\nsix\nseven MATCH\neight\n")
    result = await _call(tools, "grep", {"pattern": "MATCH", "context_lines": 1}, context)
    assert result.is_error is False
    assert "c.txt:2:two MATCH" in result.text
    assert "c.txt:1-one" in result.text  # context: dash separator
    assert "c.txt:3-three" in result.text
    assert "--" in result.text  # groups 1-3 and 6-8 are disjoint
    assert "c.txt:7:seven MATCH" in result.text


@pytest.mark.usefixtures("python_engine")
@pytest.mark.asyncio
async def test_grep_skip_paginates_matches(tools, context, tmp_path) -> None:
    (tmp_path / "p.txt").write_text("".join(f"hit {i}\n" for i in range(10)))
    page1 = await _call(tools, "grep", {"pattern": "hit"}, context)
    assert "p.txt:1:hit 0" in page1.text
    page2 = await _call(tools, "grep", {"pattern": "hit", "skip": 3}, context)
    assert "p.txt:1:hit 0" not in page2.text
    assert "p.txt:4:hit 3" in page2.text
    assert "skipped 3" in page2.text


@pytest.mark.usefixtures("python_engine")
@pytest.mark.asyncio
async def test_grep_respects_gitignore(tools, context, tmp_path) -> None:
    (tmp_path / ".gitignore").write_text("gen/\n*.log\n")
    (tmp_path / "src.txt").write_text("needle here\n")
    (tmp_path / "gen" / "out.txt").parent.mkdir()
    (tmp_path / "gen" / "out.txt").write_text("needle ignored\n")
    (tmp_path / "app.log").write_text("needle ignored\n")
    result = await _call(tools, "grep", {"pattern": "needle"}, context)
    assert "src.txt:1" in result.text
    assert "gen/out.txt" not in result.text
    assert "app.log" not in result.text


@pytest.mark.usefixtures("python_engine")
@pytest.mark.asyncio
async def test_grep_gitignore_negation_un_ignores(tools, context, tmp_path) -> None:
    (tmp_path / ".gitignore").write_text("gen/\n!gen/keep.txt\n")
    (tmp_path / "gen").mkdir()
    (tmp_path / "gen" / "keep.txt").write_text("needle\n")
    result = await _call(tools, "grep", {"pattern": "needle"}, context)
    # git semantics: an ignored DIRECTORY cannot be re-included by a child
    # negation — keep.txt stays out, matching git's own behaviour.
    assert "keep.txt" not in result.text


@pytest.mark.asyncio
async def test_grep_ripgrep_engine_matches_python_contract(tools, context, tmp_path) -> None:
    """With ripgrep present, the native engine must satisfy the same shape
    contract as the Python one: rel paths without './', path:line:text, and
    the 1MB-skip footer recovered from the walked list."""
    import shutil

    if shutil.which("rg") is None:
        pytest.skip("ripgrep not installed")
    (tmp_path / "small.py").write_text("needle\n")
    big = tmp_path / "big.py"
    big.write_text("needle\n" + "x" * (1024 * 1024 + 10))
    result = await _call(tools, "grep", {"pattern": "needle"}, context)
    assert "small.py:1:needle" in result.text
    assert "./small.py" not in result.text
    assert "1 file(s) skipped over the 1MB cap" in result.text


@pytest.mark.asyncio
async def test_glob_respects_gitignore_unless_pattern_names_it(tools, context, tmp_path) -> None:
    (tmp_path / ".gitignore").write_text("dist/\n")
    (tmp_path / "dist").mkdir()
    (tmp_path / "dist" / "out.js").write_text("built")
    (tmp_path / "src.js").write_text("src")
    broad = await _call(tools, "glob", {"pattern": "**/*.js"}, context)
    assert "src.js" in broad.text
    assert "dist/out.js" not in broad.text
    named = await _call(tools, "glob", {"pattern": "dist/*.js"}, context)
    assert "dist/out.js" in named.text


# ---------------------------------------------------------------------------
# The bounded search walk (SEARCH_WALK_DEADLINE_S)
#
# What these pin: a walk the budget stopped returns a PARTIAL result and says
# so. The measured failure they exist for is a 2315.8 s grep in a delegated
# child — 39.2 of that job's 40.1 minutes inside tool calls — whose answer
# (`200 match(es) ... of 1386`) carried no sign that the tree was only half
# read, and whose ripgrep attempt had been killed on its own deadline and
# silently replaced by an unbounded Python walk.
#
# No test here sleeps or asserts elapsed seconds (AGENTS.md, "Timing, flakes"):
# budgets are driven by a SCRIPTED clock, which also pins where the check
# happens.
# ---------------------------------------------------------------------------


class _UnstatableEntry:
    """A listed file whose size cannot be read (review round 2, R2-3).

    Only the surface ``_walk_entries`` uses is implemented, so a walk that starts
    calling something else on an entry fails loudly here rather than silently
    passing an entry the real ``DirEntry`` would have refused.
    """

    def __init__(self, real: os.DirEntry[str]) -> None:
        self.name = real.name
        self.path = real.path

    def is_symlink(self) -> bool:
        return False

    def is_dir(self, *, follow_symlinks: bool = True) -> bool:
        return False

    def is_file(self, *, follow_symlinks: bool = True) -> bool:
        return True

    def stat(self, *, follow_symlinks: bool = True) -> os.stat_result:
        raise OSError(5, "size unavailable")


class _ScandirSwapping:
    """``os.scandir``'s result with ONE named entry replaced by the shim."""

    def __init__(self, ctx: Any, victim: str) -> None:
        self._ctx = ctx
        self._victim = victim

    def __enter__(self) -> list[Any]:
        entries = self._ctx.__enter__()
        return [_UnstatableEntry(e) if e.name == self._victim else e for e in entries]

    def __exit__(self, *exc: Any) -> Any:
        return self._ctx.__exit__(*exc)


def _make_one_file_unstatable(monkeypatch: pytest.MonkeyPatch, victim: str) -> None:
    """Make ``victim`` the one listed file whose size the walk cannot read.

    Applied to ``builtin.os`` rather than to a private name because that IS how
    the walk reaches ``scandir``; monkeypatch restores it after the test.
    """
    real_scandir = os.scandir
    monkeypatch.setattr(
        builtin.os,
        "scandir",
        lambda path: _ScandirSwapping(real_scandir(path), victim),
    )


class _StubbornProc:
    """A ripgrep process whose reap never lands, for the review R-3 window.

    ``kill()`` records that it was asked and changes nothing, and ``wait()``
    returns without ever setting ``returncode`` — the state the guard must treat
    as "a stop we performed, keep the records" rather than "rg failed, walk the
    tree in Python". ``stdout.read`` is a coroutine because the scanner awaits
    it, and returns EOF once its scripted lines run out. The scanner reads the
    pipe in chunks (``_RgLineReader``), so each scripted line is one ``read``.
    """

    def __init__(self, lines: list[bytes]) -> None:
        # Match asyncio.Process's spawn contract even though this fake never
        # launches an OS child: grep records ownership before reading its pipe.
        self.pid = 424242
        self._lines = list(lines)
        self.returncode: int | None = None
        self.killed = 0
        self.stdout = SimpleNamespace(read=self._read)

    async def _read(self, _n: int = -1) -> bytes:
        return self._lines.pop(0) if self._lines else b""

    def kill(self) -> None:
        self.killed += 1

    async def wait(self) -> int | None:
        return self.returncode


class _ScriptedClock:
    """A ``time`` stand-in whose ``monotonic()`` readings are scripted.

    The walk reads the clock at every directory boundary, so the readings below
    make it pass the root's boundary check and expire at the first
    subdirectory's — a PARTIAL file set, produced without any elapsed time and
    without a sleep. Once the script is spent the reading stays past every
    deadline, which is the state the walk is already stopped in.
    """

    def __init__(self, *readings: float) -> None:
        self._readings = list(readings)

    def monotonic(self) -> float:
        return self._readings.pop(0) if self._readings else float("inf")


def test_walk_entries_stops_mid_tree_on_its_deadline(tmp_path, monkeypatch) -> None:
    """The budget stops the walk where it stands and reports itself truncated.

    Reading 1 passes the root boundary check and reading 2 the check on the far
    side of the root's LISTING (review R-2); reading 3, one level in, is past the
    deadline — so the result is the two files the walk had reached, not the four
    in the tree, and not a silent claim to have walked it all.
    """
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "b.txt").write_text("b")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.txt").write_text("c")
    (tmp_path / "sub" / "d.txt").write_text("d")

    with monkeypatch.context() as patched:
        patched.setattr(builtin, "time", _ScriptedClock(0.0, 0.0, 200.0))
        stopped = builtin._walk_entries(tmp_path, deadline=100.0)

    assert stopped.truncated is True
    assert {p.name for p in stopped.files} == {"a.txt", "b.txt"}

    # Without a budget the same call reaches the whole tree: the injection is
    # what changed the answer, not the walk.
    complete = builtin._walk_entries(tmp_path)
    assert complete.truncated is False
    assert {p.name for p in complete.files} == {"a.txt", "b.txt", "c.txt", "d.txt"}


def test_walk_entries_checks_inside_one_large_directory(tmp_path, monkeypatch) -> None:
    """The IN-directory checkpoint is load-bearing, and nothing else covered it.

    Review R-4: deleting the ``seen % _WALK_DEADLINE_CHECK_EVERY`` block left the
    whole selection green, so the one line that bounds a single huge directory —
    the 40,000-entry shape this fleet has, and the term a directory-boundary
    check cannot reach for the whole of its listing — had no test at all. The
    clock is scripted so the third reading expires with 300 entries still in ONE
    directory; without that checkpoint the walk returns all 300.
    """
    for i in range(300):
        (tmp_path / f"f{i:03d}.txt").write_text("x")

    with monkeypatch.context() as patched:
        # boundary, post-listing, then the midpoint of the entry loop
        patched.setattr(builtin, "time", _ScriptedClock(0.0, 0.0, 200.0))
        stopped = builtin._walk_entries(tmp_path, deadline=100.0)

    assert stopped.truncated is True
    assert len(stopped.files) == builtin._WALK_DEADLINE_CHECK_EVERY - 1


def test_count_oversized_files_walks_the_tree_exactly_once(tmp_path, monkeypatch) -> None:
    """The rg engine's skipped-file count is ONE pass, not walk-then-stat.

    The count needs only the count — never the file list — so the walk stats
    each file as it reaches it. Pinned structurally by counting the walk
    helper's calls and by making the old second traversal (``_grep_file_set``)
    fail if anything reaches for it.
    """
    (tmp_path / "small.py").write_text("needle\n")
    (tmp_path / "big.py").write_text("needle\n" * 200000)  # > 1MB
    calls: list[int] = []
    real = builtin._walk_entries

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(builtin, "_walk_entries", spy)
    monkeypatch.setattr(
        builtin,
        "_grep_file_set",
        lambda target, **kwargs: pytest.fail(
            "the count re-walked the tree for a file list it discards"
        ),
    )

    # ``(skipped, incomplete, largest)``: one oversized file, count complete.
    counted = builtin._count_oversized_files(tmp_path)
    assert counted[:2] == (1, False)
    assert [path for _size, path in counted.largest] == ["big.py"]
    assert len(calls) == 1


def test_a_file_whose_size_cannot_be_read_makes_the_count_incomplete(tmp_path, monkeypatch) -> None:
    """N-3's second half, which review round 2 (R2-3) found untested.

    The walk COUNTS a file it cannot size instead of dropping it quietly, and
    that is what makes the footer's count a lower bound. Deleting the increment
    used to leave the whole selection green — the same hole R-4 described — so
    one listed file is made unreadable here and the counter has to notice.
    """
    (tmp_path / "small.py").write_text("needle\n")
    (tmp_path / "unstatable.py").write_text("needle\n")
    _make_one_file_unstatable(monkeypatch, "unstatable.py")

    walked = builtin._walk_entries(tmp_path, count_oversized=True)
    assert walked.truncated is False
    assert walked.unsized == 1
    # The count itself has nothing over the cap — but "nothing" here is only
    # known-so-far, so it is reported as incomplete rather than as zero.
    assert builtin._count_oversized_files(tmp_path)[:2] == (0, True)


def test_python_grep_scan_stops_when_the_caller_aborts(tmp_path) -> None:
    """The scan reads the abort flag, not only its own clock (review R2-2).

    Round 1 gave the walkers a stop callback and left the Python scan reading
    only its deadline, so an aborted grep still scanned the file list for up to
    ``GREP_SCAN_DEADLINE_S`` with the answer already decided. The flag is checked
    per file, before the read, and it records NO stop: the caller has already
    returned "Search aborted.", and a budget record there would be the false
    reason R2-1 removed from the walk.
    """
    for index in range(20):
        (tmp_path / f"f{index:02d}.py").write_text("needle\n")
    files = sorted(tmp_path.iterdir())
    calls = {"n": 0}

    def stop_requested() -> bool:
        calls["n"] += 1
        return calls["n"] > 3

    scan = builtin._python_grep_scan(
        files, tmp_path, re.compile("needle"), None, 0, stop_requested=stop_requested
    )

    assert scan.files_searched == 3, "the scan kept reading after the abort"
    assert len(scan.records) == 3
    assert scan.stops == (), "an abort is the caller's business, not a budget stop"

    # Control: the same call without the callback reads every file, so the three
    # above are the abort's doing and not a short file list.
    whole = builtin._python_grep_scan(files, tmp_path, re.compile("needle"), None, 0)
    assert whole.files_searched == 20


@pytest.mark.asyncio
async def test_run_with_abort_reports_an_abort_the_finished_worker_raced() -> None:
    """A worker that finishes ON the abort flag must not hide the abort (R2-1).

    The walkers now return promptly when they see the flag, which puts the
    worker's completion and the signal's wakeup in the SAME loop pass — and
    ``if work in done`` then reported a cancelled search as a completed one, so
    the walk's stop claimed a 30 s budget it had not spent and the operator got
    an amber ``◐ Partial`` row instead of "Search aborted." (review round 2,
    reproduced in 9 of 20 aborts). The state is reproduced structurally rather
    than by racing a real thread: the worker aborts the signal itself before
    returning, which is exactly the state that tie produces.
    """
    signal = AbortSignal()
    aborted_calls: list[str] = []

    async def work() -> str:
        signal.abort("interrupted")
        return "partial records"

    result, aborted = await builtin._run_with_abort(
        work(), signal, lambda: aborted_calls.append("on_abort")
    )

    assert aborted is True, "a cancelled search reported itself as a completed one"
    assert result is None
    assert aborted_calls == ["on_abort"]

    # Control: an abort that arrives at entry already takes the same path, and an
    # unaborted worker still returns its result.
    pre = AbortSignal()
    pre.abort("interrupted")
    assert await builtin._run_with_abort(work(), pre, lambda: None) == (None, True)
    quiet = AbortSignal()

    async def untouched() -> str:
        return "whole"

    assert await builtin._run_with_abort(untouched(), quiet, lambda: None) == ("whole", False)


@pytest.mark.asyncio
async def test_grep_says_the_count_is_incomplete_when_a_size_cannot_be_read(
    tools, context, tmp_path, monkeypatch
) -> None:
    """The rendered footer, not only the counter (review round 2, R2-3)."""
    monkeypatch.delenv("LOCAL_OPERATOR_GREP_ENGINE", raising=False)
    if not builtin._use_ripgrep():
        pytest.skip("ripgrep not on PATH; the rg count path cannot run")
    (tmp_path / "hit.py").write_text("needle\n")
    (tmp_path / "unstatable.py").write_text("needle\n")
    _make_one_file_unstatable(monkeypatch, "unstatable.py")

    result = await _call(tools, "grep", {"pattern": "needle"}, context)

    assert "hit.py:1:needle" in result.text, "the rg scan itself must still have matched"
    assert "(files over the 1MB cap not fully counted)" in result.text
    # The records are complete, so nothing is called partial for a count's sake.
    assert "Partial" not in result.text


@pytest.mark.asyncio
async def test_grep_keeps_a_non_zero_lower_bound_visible(
    tools, context, tmp_path, monkeypatch
) -> None:
    """A lower bound above zero is information, and it stays visible (R2-4).

    Q-2's objection was to ``0 … a lower bound``, which reads as a total; dropping
    the number for EVERY incomplete count also threw away what the walk had
    already established. ``at least N`` cannot be read as a total and keeps the
    count, and D8's one-count rule is intact because this is still the count
    clause rather than a second number in the sentence.

    The records stop is CONTROLLED, not raced (review round 3, R3-1). This test
    used to force it with a spent ``GREP_SCAN_DEADLINE_S``, which kills ripgrep
    before its first read — the mechanism the sibling
    ``test_grep_skipped_count_from_a_stopped_walk_is_not_a_number`` documents — so
    the call took the NO-MATCH path and every assertion below failed wherever
    ripgrep exists, while a runner without ripgrep skipped the whole test. Either
    way the clause's proof did not hold, which is exactly the hole R2-4's fix was
    supposed to close. Stubbing the engine's two seam points asserts the RENDERED
    arrangement and runs anywhere, ripgrep or not.
    """
    (tmp_path / "hit.py").write_text("needle\n")
    stop = builtin._SearchStop(
        stage="ripgrep",
        reached="1 match",
        seconds=builtin.GREP_SCAN_DEADLINE_S,
        constant="GREP_SCAN_DEADLINE_S",
    )

    async def _scan(*args: Any, **kwargs: Any) -> builtin._GrepScan:
        return builtin._GrepScan(records=[("hit.py", 1, "needle", "m")], stops=(stop,))

    monkeypatch.setattr(builtin, "_use_ripgrep", lambda: True)
    monkeypatch.setattr(builtin, "_ripgrep_scan", _scan)
    monkeypatch.setattr(
        builtin,
        "_count_oversized_files",
        lambda target, **kwargs: builtin._OversizedCount(12, True),
    )

    result = await _call(tools, "grep", {"pattern": "needle"}, context)

    assert "hit.py:1:needle" in result.text
    assert "(at least 12 file(s) skipped over the 1MB cap)" in result.text
    assert "not fully counted" not in result.text
    # Placement, not just wording (design review round 2, D2-2): the count clause
    # stays with the count it qualifies, the stop follows it, and the remedy comes
    # last — so the aside cannot read as a caveat on the advice.
    assert (
        result.text.index("(at least 12 file(s) skipped")
        < result.text.index("ripgrep stopped at")
        < result.text.index("narrow path=<subdirectory>")
    )


@pytest.mark.asyncio
async def test_the_floor_count_survives_a_real_ripgrep_scan(
    tools, context, tmp_path, monkeypatch
) -> None:
    """The same clause against the REAL engine, where one exists (R3-1).

    The arm above controls the stop so its assertion runs on any runner; this one
    keeps the real binary in the loop, because a stubbed engine cannot show that
    the clause survives an rg result it did not compose. It SKIPS on a runner
    without ripgrep (CI has none — seven rg tests skip in shard 2), which is why
    it must never be the only proof of the clause: the arm above carries it, and
    this one is the belt.
    """
    monkeypatch.delenv("LOCAL_OPERATOR_GREP_ENGINE", raising=False)
    if not builtin._use_ripgrep():
        pytest.skip("ripgrep not on PATH; the real-engine arm cannot run")
    (tmp_path / "hit.py").write_text("needle\n")
    monkeypatch.setattr(
        builtin,
        "_count_oversized_files",
        lambda target, **kwargs: builtin._OversizedCount(12, True),
    )

    result = await _call(tools, "grep", {"pattern": "needle"}, context)

    assert "hit.py:1:needle" in result.text, "a real rg scan must still find the match"
    assert "(at least 12 file(s) skipped over the 1MB cap)" in result.text

    # And the floor is CONDITIONAL: a count that finished prints its exact number
    # with no `at least`, so the wording tracks the count's completeness and not
    # the engine.
    monkeypatch.setattr(
        builtin,
        "_count_oversized_files",
        lambda target, **kwargs: builtin._OversizedCount(12, False),
    )
    complete = await _call(tools, "grep", {"pattern": "needle"}, context)

    assert "(12 file(s) skipped over the 1MB cap)" in complete.text
    assert "at least" not in complete.text


@pytest.mark.asyncio
async def test_the_no_match_count_clause_rides_with_the_stop(
    tools, context, tmp_path, monkeypatch
) -> None:
    """R3-2: on the no-match path the count clause is not a caveat on the advice.

    It used to sit after "… and re-run", the shape D2-2 fixed on the matches path
    — an aside about a file count reading as a qualification of the remedy. On
    this path the sentence's only number is the stop clause's own, so the count
    clause rides directly after it, and it still precedes "No match", which is the
    claim it qualifies.
    """
    (tmp_path / "hit.py").write_text("needle\n")
    stop = builtin._SearchStop(
        stage="ripgrep",
        reached="0 matches",
        seconds=builtin.GREP_SCAN_DEADLINE_S,
        constant="GREP_SCAN_DEADLINE_S",
    )

    async def _scan(*args: Any, **kwargs: Any) -> builtin._GrepScan:
        return builtin._GrepScan(records=[], stops=(stop,))

    monkeypatch.setattr(builtin, "_use_ripgrep", lambda: True)
    monkeypatch.setattr(builtin, "_ripgrep_scan", _scan)
    monkeypatch.setattr(
        builtin,
        "_count_oversized_files",
        lambda target, **kwargs: builtin._OversizedCount(12, True),
    )

    result = await _call(tools, "grep", {"pattern": "needle"}, context)

    assert result.text.startswith("Partial search: ripgrep stopped at")
    assert "(at least 12 file(s) skipped over the 1MB cap)" in result.text
    assert result.useless is False
    assert "No matches for" not in result.text
    # stop → count → the absence claim → the remedy, so the aside is nowhere near
    # the advice it does not qualify.
    assert (
        result.text.index("ripgrep stopped at")
        < result.text.index("(at least 12 file(s) skipped")
        < result.text.index("No match")
        < result.text.index("Narrow the search with")
    )


@pytest.mark.asyncio
async def test_ripgrep_grep_walks_the_tree_exactly_once(
    tools, context, tmp_path, monkeypatch
) -> None:
    """A whole rg-engine grep makes ONE walk of the tree, not two.

    Before this, the file set walked the tree and the oversized count walked it
    again (110.7 s of scandir each, on the store in the constant's comment).
    """
    monkeypatch.delenv("LOCAL_OPERATOR_GREP_ENGINE", raising=False)
    if not builtin._use_ripgrep():
        pytest.skip("ripgrep not on PATH; the rg walk path cannot run")
    (tmp_path / "small.py").write_text("needle\n")
    (tmp_path / "big.py").write_text("needle\n" * 200000)  # > 1MB
    calls: list[int] = []
    real = builtin._walk_entries

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(builtin, "_walk_entries", spy)

    result = await _call(tools, "grep", {"pattern": "needle"}, context)

    assert "(ripgrep)" in result.text, "rg engine did not run; the walk count proves nothing"
    assert "1 file(s) skipped over the 1MB cap" in result.text
    assert len(calls) == 1, f"the rg path walked the tree {len(calls)} time(s); it must walk once"


@pytest.mark.asyncio
async def test_ripgrep_deadline_keeps_partial_records_and_skips_the_python_walk(
    tools, context, tmp_path, monkeypatch
) -> None:
    """An rg scan killed on its OWN budget is not an rg failure.

    The trap this pins (measured, 2026-09-23): ``_ripgrep_scan`` returned None
    for every non-0/1 exit, so a deadline-killed rg (rc -9) was read as "rg
    errored" — its records were thrown away and ``execute_grep`` fell through to
    the Python engine, whose unbounded walk is what turned a 30 s bound into a
    2315.8 s call. Now the partial records survive, the truncation is stated,
    and the Python walk is never entered.
    """
    monkeypatch.delenv("LOCAL_OPERATOR_GREP_ENGINE", raising=False)
    if not builtin._use_ripgrep():
        pytest.skip("ripgrep not on PATH; the rg deadline path cannot run")
    (tmp_path / "hit.py").write_text("needle\n")
    walked: list[int] = []
    real = builtin._grep_file_set

    def spy(*args, **kwargs):
        walked.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(builtin, "_grep_file_set", spy)
    # Already spent: rg is killed on its first read of the scan budget.
    monkeypatch.setattr(builtin, "GREP_SCAN_DEADLINE_S", -1.0)

    result = await _call(tools, "grep", {"pattern": "needle"}, context)

    assert walked == [], "a budget-killed rg fell back to the unbounded Python walk"
    assert "(ripgrep)" in result.text, "the rg engine's provenance must survive the stop"
    assert result.text.startswith("Partial search: ripgrep stopped at"), result.text
    assert "path=<subdirectory>" in result.text
    assert result.useless is False
    assert "No matches for" not in result.text
    # Design review D5: the budget's CONSTANT NAME is code, so it belongs in the
    # payload rather than in the operator's sentence — which is where a reader
    # could not act on it anyway. The number stays in the text.
    assert "GREP_SCAN_DEADLINE_S" not in result.text
    stops = (result.details or {}).get("partial_stops")
    assert stops and stops[0]["constant"] == "GREP_SCAN_DEADLINE_S", result.details
    assert (result.details or {}).get("partial_result") is True


def test_ripgrep_keeps_the_records_a_stop_produced_even_with_no_returncode(
    monkeypatch,
) -> None:
    """A stop THIS function performed is not an rg failure, however it exits.

    Review R-3: the guard keyed on ``returncode < 0``, so the narrow window where
    the reap leaves ``returncode`` as None (the wait times out and the kill is
    best-effort) fell through to ``None not in (0, 1)`` — the records were
    discarded and the unbounded Python walk ran instead. That is this change's own
    bug reopened through a narrower door, so the guard is now the stop itself. The
    process below never reports a returncode at all.
    """
    proc = _StubbornProc([b"src/a.py\x001:1:needle\n"])
    monkeypatch.setattr(builtin, "_rg_binary", lambda: "/fake/rg")

    async def _spawn(*args, **kwargs):
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _spawn)
    # boundary... : the budget passes once, then expires on the second check, so
    # the scan has ONE record to keep when the stop lands.
    with monkeypatch.context() as patched:
        patched.setattr(builtin, "time", _ScriptedClock(0.0, 0.0, 200.0))
        scanned = asyncio.run(
            builtin._ripgrep_scan("needle", Path("."), Path("."), None, True, 0, None)
        )

    assert scanned is not None, "a stop of our own must not read as an rg failure"
    assert [record[3] for record in scanned.records] == ["m"]
    assert scanned.stops and scanned.stops[0].stage == "ripgrep"
    # At least the budget kill; a second kill is the reap retry in the `finally`,
    # which is exactly the state this test is about (nothing reaps, so
    # ``returncode`` stays None).
    assert proc.killed >= 1, "the budget kill must actually have been issued"


@pytest.mark.asyncio
async def test_ripgrep_error_still_falls_back_to_the_python_engine(
    tools, context, tmp_path, monkeypatch
) -> None:
    """A GENUINE rg error keeps the old fall-back, which the change reserves.

    rg exits 2 on a pattern it cannot compile (look-around), while Python's re
    accepts it — a real rg-side failure, addressed with the real binary rather
    than a mocked returncode.
    """
    monkeypatch.delenv("LOCAL_OPERATOR_GREP_ENGINE", raising=False)
    if not builtin._use_ripgrep():
        pytest.skip("ripgrep not on PATH; the rg error path cannot run")
    (tmp_path / "hit.py").write_text("needle = 1\n")

    result = await _call(tools, "grep", {"pattern": "needle(?= )"}, context)

    assert result.is_error is False, result.text
    assert "hit.py:1:needle = 1" in result.text
    assert "(ripgrep)" not in result.text, "rg failed; the note must not claim it ran"


@pytest.mark.asyncio
@pytest.mark.usefixtures("python_engine")
async def test_grep_with_a_stopped_walk_does_not_answer_no_matches(
    tools, context, tmp_path, monkeypatch
) -> None:
    """The honesty contract: a stopped walk is never an absence of matches.

    The tree below HAS a match; the walk never reaches it, so the only honest
    answer names the stop, says the result is partial, and says how to narrow
    it — and it is not ``useless``, because it does not close the question.
    """
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "hit.py").write_text("needle\n")
    monkeypatch.setattr(builtin, "SEARCH_WALK_DEADLINE_S", -1.0)

    result = await _call(tools, "grep", {"pattern": "needle"}, context)

    assert result.useless is False
    assert "No matches for" not in result.text
    # The claim LEADS the line (design review D2: the card crops the first output
    # row to 94 / 73 / 54 cells at 100 / 80 / 60 columns, so the disclosure has to
    # be in the leading cells rather than after the bookkeeping).
    assert result.text.startswith("Partial search: the walk stopped at"), result.text
    assert "path=<subdirectory>" in result.text and "include=<glob>" in result.text
    # And the stop is structured for the collapsed row (D1) with the constant in
    # the payload rather than in the sentence (D5).
    assert (result.details or {}).get("partial_result") is True
    assert (result.details or {})["partial_stops"][0]["constant"] == "SEARCH_WALK_DEADLINE_S"
    assert "SEARCH_WALK_DEADLINE_S" not in result.text


@pytest.mark.asyncio
@pytest.mark.usefixtures("python_engine")
async def test_grep_with_a_stopped_walk_marks_its_matches_partial(
    tools, context, tmp_path, monkeypatch
) -> None:
    """With matches, the existing header contract stays and the stop is added.

    The clause is additive: `1 match(es) for 'needle'` and `path:line:text` render
    exactly as before, the claim LEADS the line so the card's crop cannot eat it
    (design review D2), and the result still says it is part of a tree that was
    not fully read.
    """
    hit = tmp_path / "hit.py"
    hit.write_text("needle\n")

    def partial_file_set(target, **kwargs):
        return builtin._WalkOutcome(files=[hit], truncated=True), target

    monkeypatch.setattr(builtin, "_grep_file_set", partial_file_set)

    result = await _call(tools, "grep", {"pattern": "needle"}, context)

    assert result.text.startswith("Partial results: 1 match(es) for 'needle'")
    assert "hit.py:1:needle" in result.text
    assert "the walk stopped at" in result.text
    assert "narrow path=<subdirectory> or include=<glob>" in result.text
    assert result.useless is False
    # The card marks the collapsed row from the payload, not from the text
    # (design review D1), and the stop's constant lives there rather than in the
    # operator's sentence (D5).
    assert (result.details or {}).get("partial_result") is True
    assert (result.details or {})["partial_stops"][0]["constant"] == "SEARCH_WALK_DEADLINE_S"
    assert "SEARCH_WALK_DEADLINE_S" not in result.text


@pytest.mark.asyncio
async def test_grep_skipped_count_from_a_stopped_walk_is_not_a_number(
    tools, context, tmp_path, monkeypatch
) -> None:
    """A count the walk did not finish is stated as unfinished, not as a number.

    Printing `0 file(s) skipped over the 1MB cap` from a truncated walk claims a
    total the walk never established — the same lie as `no matches`, one level
    down — and the older spelling was worse still: `0 file(s) skipped … a lower
    bound` reads as a total that happens to be zero (design review Q-2, review
    N-3). The parenthetical now carries no count at all when the walk did not
    finish, and the RECORDS are not called partial by it: only the count is in
    doubt here, and saying otherwise would be its own lie.
    """
    monkeypatch.delenv("LOCAL_OPERATOR_GREP_ENGINE", raising=False)
    if not builtin._use_ripgrep():
        pytest.skip("ripgrep not on PATH; the rg count path cannot run")
    (tmp_path / "hit.py").write_text("needle\n")
    monkeypatch.setattr(builtin, "SEARCH_WALK_DEADLINE_S", -1.0)

    result = await _call(tools, "grep", {"pattern": "needle"}, context)

    assert "hit.py:1:needle" in result.text, "the rg scan itself must still have matched"
    assert "(files over the 1MB cap not fully counted)" in result.text
    assert "file(s) skipped over the 1MB cap" not in result.text
    # The records are complete — the ripgrep scan finished — so the result is not
    # labelled partial, and the card does not mark it as one.
    assert "Partial" not in result.text
    assert (result.details or {}).get("partial_result") is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("python_engine")
async def test_untouched_grep_footers_are_byte_identical(tools, context, tmp_path) -> None:
    """With no budget spent, the footer contract renders EXACTLY as before.

    The whole point of the truncation clause is that it is additive: these are
    the literals the pre-change tool produced for a small tree, and a normal
    grep must leave every one of them untouched. The one deliberate exception
    is the no-match spelling below, which the pre-change code emitted with a
    missing space on the file count (`'absent'in 2 file(s).`); that typo lives
    in the same string this change rewrites, no test or doc referenced it, and
    it is fixed here rather than preserved — flagged in the PR body as the only
    byte that moved outside the truncation clause.
    """
    (tmp_path / "a.py").write_text("needle\n")
    (tmp_path / "b.py").write_text("needle\n")

    found = await _call(tools, "grep", {"pattern": "needle"}, context)
    assert found.text.split(":\n", 1)[0] == "2 match(es) for 'needle'"

    paged = await _call(tools, "grep", {"pattern": "needle", "skip": 1}, context)
    assert (
        paged.text.split(":\n", 1)[0]
        == "1 match(es) for 'needle' of 2 (use skip=2 for the next page) (skipped 1)"
    )

    nothing = await _call(tools, "grep", {"pattern": "absent"}, context)
    assert nothing.text == "No matches for 'absent' in 2 file(s)."
    assert nothing.useless is True

    no_paths = await _call(tools, "glob", {"pattern": "*.zzz"}, context)
    assert no_paths.text == "No paths matched pattern '*.zzz'."
    assert no_paths.useless is True


def test_glob_walk_finds_exactly_what_pathlib_finds(tmp_path) -> None:
    """The bounded glob walk cannot change WHAT is found, only how far it got.

    ``_glob_walk`` supervises pathlib's traversal by decomposing a ``**``
    pattern instead of calling ``root.glob(pattern)`` directly (pathlib hands
    no checkpoint back, and a ``**`` that matches nothing yields nothing at
    all). That decomposition must be invisible in the result, so every pattern
    shape is compared against the plain call over a tree carrying nesting, a
    hidden directory and multiple wildcard levels.
    """
    (tmp_path / "src" / "deep" / "nest").mkdir(parents=True)
    (tmp_path / "src" / "a.py").write_text("x")
    (tmp_path / "src" / "deep" / "b.py").write_text("x")
    (tmp_path / "src" / "deep" / "nest" / "c.txt").write_text("x")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "d.md").write_text("x")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "e.py").write_text("x")
    (tmp_path / "top.py").write_text("x")

    patterns = (
        "**",
        "**/*",
        "**/*.py",
        "src/**",
        "src/**/*.py",
        "src/**/*.md",
        "*/*.py",
        "**/docs",
        "**/docs/**",
        "*/**/*.py",
        "**/**/*.py",
        "*.py",
        "nomatch/**/*.py",
        "src/*/nest/*",
    )
    for pattern in patterns:
        expected = sorted(
            p.relative_to(tmp_path).as_posix() + ("/" if p.is_dir() else "")
            for p in tmp_path.glob(pattern)
        )
        walked = builtin._glob_walk(tmp_path, pattern)
        assert walked.truncated is False, pattern
        assert walked.paths == expected, pattern


def test_glob_walk_stops_on_its_deadline(tmp_path, monkeypatch) -> None:
    """The glob walk really is supervised, on a ``**`` pattern with no match.

    This is the shape that could not be bounded by abandoning the iterator:
    pathlib scans the whole tree and yields nothing, so the stop has to happen
    inside its traversal. The scripted clock expires at the first checkpoint.
    """
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.txt").write_text("x")

    with monkeypatch.context() as patched:
        patched.setattr(builtin, "time", _ScriptedClock(0.0, 1e9))
        walked = builtin._glob_walk(tmp_path, "**/*.nomatch")

    assert walked.truncated is True
    assert walked.paths == []
    assert walked.examined >= 1, "the checkpoint never ran; the walk was not supervised"


@pytest.mark.asyncio
async def test_glob_with_a_stopped_walk_does_not_answer_no_paths_matched(
    tools, context, tmp_path, monkeypatch
) -> None:
    """glob's no-match answer is subject to the same contract as grep's.

    The tree below HAS a match; the walk is stopped before reaching it, and the
    answer must say the listing is partial rather than report no paths matched.
    """
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "hit.txt").write_text("x")
    monkeypatch.setattr(builtin, "SEARCH_WALK_DEADLINE_S", -1.0)

    result = await _call(tools, "glob", {"pattern": "**/*.txt"}, context)

    assert result.useless is False
    assert "No paths matched pattern" not in result.text
    assert result.text.startswith("Partial search: the walk stopped at")
    # The remedy's example no longer contains the operator design review D7
    # flagged: `**` in the positive example contradicted the warning it sat in,
    # and the sentence had no agent for "is only descended into".
    assert "makes the walk descend only that subtree" in result.text
    assert "'src/*.py'" in result.text
    assert "SEARCH_WALK_DEADLINE_S" not in result.text
    assert (result.details or {}).get("partial_result") is True
    assert (result.details or {})["partial_stops"][0]["constant"] == "SEARCH_WALK_DEADLINE_S"


# ---------------------------------------------------------------------------
# bash: steering detach vs real abort
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bash_steering_cancellation_backgrounds_the_command(tmp_path) -> None:
    """A steering cancel (task cancelled, signal NOT aborted) detaches the
    command into a tracked background job instead of killing it: the tool
    returns a result naming the job, and the job later reports the exit code
    and output of the process that was allowed to finish."""
    from local_operator.harness.jobs import AsyncJobManager

    manager = AsyncJobManager()
    context = ToolContext(cwd=str(tmp_path), session_id="bg", jobs=manager)
    tools = {t.name: t for t in create_tools(context)}

    task = asyncio.create_task(
        _call(
            tools,
            "bash",
            {"command": "sleep 0.6 && echo finished-marker"},
            context,
        )
    )
    await asyncio.sleep(0.2)  # let the command start
    task.cancel()
    result = await task  # the tool swallows the steering cancel and answers

    assert result.is_error is False
    assert "continues in the background" in result.text
    assert result.details is not None
    job_id = result.details["job_id"]
    job = manager.get(job_id)
    assert job is not None and job.type == "bash"

    async def settle():
        while job.status == "running":
            await asyncio.sleep(0.05)

    await settle()
    assert job.status == "completed"
    assert "exit code: 0" in (job.result_text or "")
    assert "finished-marker" in (job.result_text or "")


@pytest.mark.asyncio
async def test_bash_real_abort_still_kills(tmp_path) -> None:
    """A genuine abort (Ctrl+C / jobs cancel: signal.aborted) kills the
    process group; the cancellation propagates as before."""
    from local_operator.harness.jobs import AsyncJobManager
    from local_operator.harness.types import AbortSignal

    manager = AsyncJobManager()
    context = ToolContext(cwd=str(tmp_path), session_id="bg2", jobs=manager)
    tools = {t.name: t for t in create_tools(context)}
    sig = AbortSignal()

    async def run_bash() -> ToolResult:
        return await tools["bash"].execute(
            "c",
            {"command": "sleep 5 && echo should-not-run"},
            sig,
            None,
            context,
        )

    task = asyncio.create_task(run_bash())
    await asyncio.sleep(0.2)
    sig.abort("interrupted")
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.1)
    assert manager.list() == []  # nothing was backgrounded


@pytest.mark.asyncio
async def test_cancel_backgrounded_bash_kills_process_group(tmp_path) -> None:
    """Manager cancel immediately cancels the detached runner; cleanup must
    still kill/reap the start-new-session process before it can create a marker."""
    from local_operator.harness.jobs import AsyncJobManager

    manager = AsyncJobManager()
    context = ToolContext(cwd=str(tmp_path), session_id="bg-cancel", jobs=manager)
    tools = {t.name: t for t in create_tools(context)}
    task = asyncio.create_task(
        _call(
            tools,
            "bash",
            {"command": "sleep 1; touch should-not-exist"},
            context,
        )
    )
    await asyncio.sleep(0.15)
    task.cancel()
    result = await task
    assert result.details is not None
    job_id = result.details["job_id"]
    assert await manager.cancel(job_id) is True
    await asyncio.sleep(1.2)
    assert not (tmp_path / "should-not-exist").exists()
    job = manager.get(job_id)
    assert job is not None and job.status == "cancelled"


@pytest.mark.asyncio
async def test_glob_respects_nested_gitignore(tools, context, tmp_path) -> None:
    nested = tmp_path / "packages" / "a"
    nested.mkdir(parents=True)
    (nested / ".gitignore").write_text("generated/\n")
    (nested / "generated").mkdir()
    (nested / "generated" / "hidden.py").write_text("x")
    (nested / "visible.py").write_text("x")
    result = await _call(tools, "glob", {"pattern": "**/*.py"}, context)
    assert "packages/a/visible.py" in result.text
    assert "packages/a/generated/hidden.py" not in result.text


@pytest.mark.asyncio
async def test_edit_exact_match_preserves_tabs_verbatim(tools, context, tmp_path) -> None:
    makefile = tmp_path / "Makefile"
    makefile.write_text("target:\n\told\nnext:\n", newline="")
    result = await _call(
        tools,
        "edit",
        {"path": "Makefile", "old_text": "\told\n", "new_text": "\tnew\n"},
        context,
    )
    assert result.is_error is False
    assert makefile.read_bytes() == b"target:\n\tnew\nnext:\n"


@pytest.mark.asyncio
async def test_edit_exact_match_preserves_requested_trailing_newline(
    tools, context, tmp_path
) -> None:
    path = tmp_path / "exact.txt"
    path.write_text("needle-after", newline="")
    result = await _call(
        tools,
        "edit",
        {"path": "exact.txt", "old_text": "needle", "new_text": "replacement\n"},
        context,
    )
    assert result.is_error is False
    assert path.read_bytes() == b"replacement\n-after"


@pytest.mark.asyncio
async def test_edit_tolerant_match_keeps_crlf_line_endings(tools, context, tmp_path) -> None:
    path = tmp_path / "crlf.txt"
    path.write_bytes(b"if ok:\r\n\told()\r\nnext()\r\n")
    result = await _call(
        tools,
        "edit",
        {
            "path": "crlf.txt",
            "old_text": "    old()\n",
            "new_text": "    new()\n    added()\n",
        },
        context,
    )
    assert result.is_error is False
    assert path.read_bytes() == b"if ok:\r\n\tnew()\r\n\tadded()\r\nnext()\r\n"


# ---------------------------------------------------------------------------
# edit: the not-found refusal (closest-region diagnostics)
# ---------------------------------------------------------------------------
#
# The failure these cover is a hunk written from a STALE copy of the file: the
# paragraph still exists, reworded, and the file may even hold a later
# revision of it. The refusal is therefore a diagnosis — it shows the file's
# current text and never applies anything — and these tests pin both halves of
# that contract: the facts it must carry, and the bounds that stop a failing
# edit on a big file from flooding the context it is trying to help.
#
# They assert FACTS (a line number, an overlap figure, the presence of the
# difference pair, whether the two rows actually differ) rather than whole
# sentences of copy, so a legitimate rewording cannot turn into four red tests
# (review round 1, R7). Where the wording IS the subject — the label, the
# frame note — the marker asserted is the shortest one that means it.

_DRIFT_DOC = (
    "Intro paragraph: how a stage holds and releases its key material.\n"
    "Second line of background that the hunk does not touch at all.\n"
    "- **Key release, custody and the possession handshake (S-5, S2-12).** A stage's key is\n"
    "  released only after its quote verifies.\n"
    "Trailing paragraph about something else entirely, for padding.\n"
    "Last line of the document.\n"
)

#: The same sentence as the caller still has it: pre-review wording, and the
#: marker rolled back.
_DRIFT_STALE = (
    "- **Key release and hygiene (S-5).** Session keys are released to a stage only\n"
    "  after its quote verifies."
)

#: ``123| the text`` rows, ready to be checked against the file on disk.
_QUOTED_LINE_RE = re.compile(r"^\s+(\d+)\| (.*)$", re.M)
_READ_RANGE_RE = re.compile(r'range="(\d+)-(\d+)"')


def _assert_quotes_match_the_disk(message: str, path: Path) -> None:
    """Every quoted line must be that line of the FILE, at the number shown.

    This is review round 1's R1 in test form: the diagnostics are built from
    the on-disk content, so a quoted row can be checked against the bytes the
    caller is about to `read`. A report computed from the in-memory batch state
    fails here as soon as an earlier hunk of the same call matched.
    """
    quoted = _QUOTED_LINE_RE.findall(message)
    assert quoted, f"nothing quoted to check:\n{message}"
    disk = path.read_text().splitlines()
    for number, text in quoted:
        index = int(number)
        assert 1 <= index <= len(disk), f"quoted line {index} of a {len(disk)}-line file"
        assert disk[index - 1].startswith(
            text.rstrip("…")[:60]
        ), f"line {index} quoted as {text!r} but the file says {disk[index - 1]!r}"
    for low, high in _READ_RANGE_RE.findall(message):
        assert 1 <= int(low) <= int(high) <= len(disk), f"read range {low}-{high} outside the file"


@pytest.mark.asyncio
async def test_edit_not_found_quotes_the_files_line_at_its_number(tools, context, tmp_path) -> None:
    """The refusal names a line, quotes the FILE's text there, and names its metric."""
    path = tmp_path / "doc.md"
    path.write_text(_DRIFT_DOC)
    result = await _call(
        tools,
        "edit",
        {"path": "doc.md", "old_text": _DRIFT_STALE, "new_text": "REPLACED"},
        context,
    )
    assert result.is_error is True
    assert "hunk 1: old_text not found" in result.text
    assert re.search(r"closest text — file lines? \d+(-\d+)? \(\d+% word overlap\)", result.text)
    # The window is the drifted paragraph (lines 3-4), and every row quoted is
    # that line of the file — the whole point of the change.
    assert "file lines 3-4" in result.text
    _assert_quotes_match_the_disk(result.text, path)
    # The actionable call leads its own line with its range intact: the card
    # clips rows from the right, and a range cut mid-argument cannot be pasted
    # back (design round 1, D2).
    assert re.search(r'^  read\(range="\d+-\d+", path="[^"]+"\)', result.text, re.M)


@pytest.mark.asyncio
async def test_edit_diagnostics_agree_with_the_file_on_disk(tools, context, tmp_path) -> None:
    """An earlier hunk matching must not move the lines the report names.

    Eight lines on disk; hunk 1 inserts a line (so the in-memory text is nine
    lines and everything after line 3 shifts), hunk 2 is a stale copy of disk
    line 7. Computing the report against the in-memory state named line 8 of
    the file and suggested reading past its end (review R1 / QA Q1); the
    caller's next move is a `read` of the disk, so the report must describe the
    disk.
    """
    path = tmp_path / "mixed.txt"
    path.write_text("".join(f"line {i} of the document\n" for i in range(1, 9)))
    result = await _call(
        tools,
        "edit",
        {
            "path": "mixed.txt",
            "edits": [
                {
                    "old_text": "line 3 of the document\n",
                    "new_text": "line 3 of the document\nan inserted line\n",
                },
                {"old_text": "line 7 of the documnt (typo, stale)", "new_text": "x"},
            ],
        },
        context,
    )
    assert result.is_error is True
    assert "1 of 2 hunks did not match" in result.text
    # Every quoted row and the read range are checked against the file itself.
    _assert_quotes_match_the_disk(result.text, path)
    assert "line 7 of the document" in result.text
    # And the frame is stated, because the two views genuinely differ here.
    assert "Note:" in result.text and "nothing was written" in result.text


@pytest.mark.asyncio
async def test_edit_frame_note_is_absent_when_nothing_matched_earlier(
    tools, context, tmp_path
) -> None:
    """No earlier hunk matched, so there is nothing to disclaim."""
    path = tmp_path / "plain.txt"
    path.write_text("alpha\nbeta\ngamma\ndelta\n")
    result = await _call(
        tools, "edit", {"path": "plain.txt", "old_text": "zzz nope", "new_text": "x"}, context
    )
    assert result.is_error is True
    assert "Note:" not in result.text


@pytest.mark.asyncio
async def test_edit_not_found_shows_the_first_difference(tools, context, tmp_path) -> None:
    """The differing pair is the file's real line, and the two rows DO differ."""
    path = tmp_path / "doc.md"
    path.write_text(_DRIFT_DOC)
    result = await _call(
        tools,
        "edit",
        {"path": "doc.md", "old_text": _DRIFT_STALE, "new_text": "REPLACED"},
        context,
    )
    assert "first difference — your line 1 vs file line 3:" in result.text
    rows = [
        line
        for line in result.text.splitlines()
        if line.startswith("    - ") or line.startswith("    + ")
    ]
    assert len(rows) == 2
    yours, theirs = (row[6:] for row in rows)
    assert yours != theirs
    assert theirs.startswith("- **Key release, custody")
    assert re.search(r"identical for the first \d+ characters, then they diverge", result.text)


@pytest.mark.parametrize("cut", [77, 231])
@pytest.mark.asyncio
async def test_edit_difference_rows_differ_inside_the_visible_excerpt(
    cut: int, tools, context, tmp_path
) -> None:
    """The card clips rows from the RIGHT, so the pair must diverge near the start.

    Both rows used to be windowed at character 0, which rendered them
    byte-identical whenever the divergence sat past the clip (design round 1,
    D1; QA round 1, Q3 — reproduced at character 231). The excerpt now leads
    with ~24 characters of run-up, so the divergence is inside the first ~30
    characters of what is actually painted.
    """
    path = tmp_path / "wide.txt"
    filler = "a" * 400
    path.write_text(filler[:cut] + "FILE-SIDE" + filler[cut:] + "\n")
    hunk = filler[:cut] + "HUNK-SIDE" + filler[cut:]
    result = await _call(
        tools, "edit", {"path": "wide.txt", "old_text": hunk, "new_text": "x"}, context
    )
    rows = [
        line
        for line in result.text.splitlines()
        if line.startswith("    - ") or line.startswith("    + ")
    ]
    assert len(rows) == 2, result.text
    yours, theirs = (row[6:] for row in rows)
    assert yours != theirs, "the two rows rendered identically"
    assert yours[:40] != theirs[:40], "the divergence is past the visible part of the row"


@pytest.mark.asyncio
async def test_edit_not_found_says_no_close_match_without_inventing_a_region(
    tools, context, tmp_path
) -> None:
    """Nothing similar anywhere: say so, and do not fabricate a region."""
    path = tmp_path / "doc.md"
    path.write_text(_DRIFT_DOC)
    result = await _call(
        tools,
        "edit",
        {
            "path": "doc.md",
            "old_text": "quokka nimbus walrus zephyr marmot pelican saxophone",
            "new_text": "x",
        },
        context,
    )
    assert result.is_error is True
    assert "no close match" in result.text
    assert "closest text" not in result.text
    assert not _QUOTED_LINE_RE.search(result.text)

    # One shared word is enough to have a nearest line, and the label must stay
    # honest: the overlap is still nowhere near a match.
    shared = await _call(
        tools,
        "edit",
        {
            "path": "doc.md",
            "old_text": "quokka nimbus walrus zephyr marmot pelican stage",
            "new_text": "x",
        },
        context,
    )
    assert "no close match" in shared.text
    assert re.search(r"nearest text is line \d+ \(\d+% word overlap\)", shared.text)
    assert not _QUOTED_LINE_RE.search(shared.text)


@pytest.mark.asyncio
async def test_edit_no_overlap_is_not_reported_as_an_empty_file(tools, context, tmp_path) -> None:
    """A file full of text that shares no words is not an empty file."""
    path = tmp_path / "text.txt"
    path.write_text("alpha beta gamma delta\nepsilon zeta eta theta\n")
    result = await _call(
        tools, "edit", {"path": "text.txt", "old_text": "quokka", "new_text": "x"}, context
    )
    assert result.is_error is True
    assert "no close match" in result.text
    # The claim the search actually established, not one it did not.
    assert "there is no text" not in result.text


@pytest.mark.asyncio
async def test_edit_anchor_line_is_echoed_back(tools, context, tmp_path) -> None:
    """The one hint the caller gave the tool is repeated in the refusal.

    It is free advice: the caller said which line it meant, and the old message
    offered "the range around line N" back (review round 1, R4).
    """
    path = tmp_path / "anchor.txt"
    path.write_text("alpha\nbeta\ngamma\ndelta\n")
    result = await _call(
        tools,
        "edit",
        {"path": "anchor.txt", "old_text": "zzz nope", "new_text": "x", "anchor_line": 3},
        context,
    )
    assert result.is_error is True
    # The suggestion is a real call whose range CONTAINS the anchor line, not a
    # fixed range at the head of the file (review round 2, R9) — asserted as a
    # fact about the range so a wording change does not break it (R7).
    hint = re.search(r'read\(range="(\d+)-(\d+)", path="[^"]+"\)', result.text)
    assert hint, result.text
    first, last = (int(value) for value in hint.groups())
    assert first <= 3 <= last
    assert "anchor" in result.text


@pytest.mark.asyncio
async def test_edit_anchor_line_is_echoed_beside_a_close_region(tools, context, tmp_path) -> None:
    """With a region to point at, the anchor is still repeated (R4/R7)."""
    path = tmp_path / "anchor2.txt"
    path.write_text("alpha\nbeta\nthe quick brown fox jumps over the lazy dog\ndelta\n")
    result = await _call(
        tools,
        "edit",
        {
            "path": "anchor2.txt",
            "old_text": "the quick brown cat jumps over the lazy dog",
            "new_text": "x",
            "anchor_line": 3,
        },
        context,
    )
    assert result.is_error is True
    assert re.search(r"anchor[^\n]*\b3\b", result.text), result.text


@pytest.mark.asyncio
async def test_edit_batch_reports_every_refusal_and_writes_nothing(
    tools, context, tmp_path
) -> None:
    """One round trip names all the bad hunks, and the good ones stay unwritten.

    The old engine returned on the FIRST failing hunk, so a caller with two
    broken hunks paid two round trips to learn what one message can say.
    """
    path = tmp_path / "batch.txt"
    path.write_text("alpha line\nbeta line\ngamma line\n")
    before = path.read_bytes()
    result = await _call(
        tools,
        "edit",
        {
            "path": "batch.txt",
            "edits": [
                {"old_text": "alpha line", "new_text": "ALPHA"},
                {"old_text": "missing one\n", "new_text": "x"},
                {"old_text": "beta line", "new_text": "BETA"},
                {"old_text": "missing two\n", "new_text": "y"},
            ],
        },
        context,
    )
    assert result.is_error is True
    assert "2 of 4 hunks" in result.text
    assert "hunk 2: old_text not found" in result.text
    assert "hunk 4: old_text not found" in result.text
    assert "hunk 1" not in result.text and "hunk 3" not in result.text
    # Byte-identical: the atomicity claim is checked, not restated in prose.
    assert path.read_bytes() == before


@pytest.mark.asyncio
async def test_edit_ambiguous_refusal_lists_the_match_lines(tools, context, tmp_path) -> None:
    """The count was always there; the line numbers were the missing half."""
    path = tmp_path / "amb.txt"
    path.write_text("  foo\nbar\n  foo\n")
    result = await _call(
        tools,
        "edit",
        {"path": "amb.txt", "old_text": "foo", "new_text": "X"},
        context,
    )
    assert result.is_error is True
    assert "old_text matches 2 places (lines 1, 3)" in result.text
    assert "give anchor_line" in result.text
    # And the header is about the reason that actually happened: the hunk
    # matched, twice, which "did not match" would contradict (QA round 1, Q2).
    assert "matched more than one place" in result.text
    assert "did not match" not in result.text


@pytest.mark.asyncio
async def test_edit_mixed_refusal_reasons_are_named_in_the_header(tools, context, tmp_path) -> None:
    """A batch that fails for two reasons says both, and counts each."""
    path = tmp_path / "mixed.txt"
    path.write_text("foo\nbar\nfoo\n")
    result = await _call(
        tools,
        "edit",
        {
            "path": "mixed.txt",
            "edits": [
                {"old_text": "foo", "new_text": "X"},
                {"old_text": "nothing like this at all", "new_text": "Y"},
            ],
        },
        context,
    )
    assert result.is_error is True
    assert "2 of 2 hunks did not apply" in result.text
    assert "1 did not match" in result.text
    assert "1 matched more than one place" in result.text


def _failing_batch(count: int) -> list[dict[str, str]]:
    return [
        {"old_text": f"absent hunk number {i} about quokkas and walruses", "new_text": "x"}
        for i in range(count)
    ]


@pytest.mark.asyncio
async def test_edit_refusal_is_bounded_and_names_what_it_suppressed(
    tools, context, tmp_path
) -> None:
    """Ten refusals stay under the cap, are counted, and are never half-shown."""
    path = tmp_path / "many.txt"
    path.write_text("alpha beta gamma delta epsilon\n" * 5)
    result = await _call(
        tools,
        "edit",
        {"path": "many.txt", "edits": _failing_batch(10)},
        context,
    )
    assert result.is_error is True
    assert "10 of 10 hunks" in result.text
    assert len(result.text) <= builtin._EDIT_MAX_MESSAGE_CHARS
    detailed = builtin._EDIT_MAX_DETAILED_HUNKS
    compact = builtin._EDIT_MAX_COMPACT_HUNKS
    assert result.text.count("old_text not found") == detailed + compact
    # The suppression line names exactly the hunks that got no block at all, and
    # every refusal is accounted for once. Asserted as the number plus the
    # suppression claim, so the tail's wording stays free (review round 2, R7).
    tail = result.text.splitlines()[-1]
    assert str(10 - detailed - compact) in tail and "suppress" in tail


@pytest.mark.asyncio
async def test_edit_refusal_stays_bounded_for_a_long_pattern_in_a_large_file(
    tools, context, tmp_path
) -> None:
    """A 200-line pattern against a ~5k-line file still returns a bounded message.

    This is the shape that would be unbounded by default: the window is 200
    lines long, only a handful of them are ever quoted, and the note says how
    many there were.
    """
    rng = random.Random(11)
    words = [f"w{i}" for i in range(400)]
    lines = [" ".join(rng.choice(words) for _ in range(12)) for _ in range(5000)]
    path = tmp_path / "big.txt"
    path.write_text("\n".join(lines) + "\n")
    pattern = lines[2400:2600]
    drifted = "\n".join(
        " ".join(line.split()[1:]) if i % 4 == 0 else line for i, line in enumerate(pattern)
    )
    result = await _call(
        tools,
        "edit",
        {"path": "big.txt", "old_text": drifted, "new_text": "x"},
        context,
    )
    assert result.is_error is True
    assert len(result.text) <= builtin._EDIT_MAX_MESSAGE_CHARS
    quoted = _QUOTED_LINE_RE.findall(result.text)
    assert 0 < len(quoted) <= builtin._EDIT_MAX_WINDOW_LINES
    assert f"of {len(pattern)}" in result.text


@pytest.mark.asyncio
async def test_edit_summarises_refusals_past_the_detailed_cap_compactly(
    tools, context, tmp_path
) -> None:
    """Past the detailed cap each refusal still gets one line naming a place."""
    path = tmp_path / "mixed.txt"
    path.write_text(_DRIFT_DOC)
    edits = [{"old_text": _DRIFT_STALE, "new_text": "x"}] + [
        {"old_text": f"absent hunk {i} about quokkas and walruses", "new_text": "y"}
        for i in range(7)
    ]
    result = await _call(tools, "edit", {"path": "mixed.txt", "edits": edits}, context)
    assert result.is_error is True
    assert "8 of 8 hunks" in result.text
    assert result.text.count("old_text not found (exact and whitespace-tolerant") == (
        builtin._EDIT_MAX_DETAILED_HUNKS
    )
    # The first hunk the cap turned into a one-liner still names a line.
    first_compact = builtin._EDIT_MAX_DETAILED_HUNKS + 1
    assert re.search(
        rf"hunk {first_compact}: old_text not found — (closest text at line \d+|"
        rf"no close match \(nearest line \d+)",
        result.text,
    )
    tail = result.text.splitlines()[-1]
    suppressed = 8 - builtin._EDIT_MAX_DETAILED_HUNKS - builtin._EDIT_MAX_COMPACT_HUNKS
    assert str(suppressed) in tail and "suppress" in tail


@pytest.mark.asyncio
async def test_edit_worst_case_refusal_fits_the_expanded_card(tools, context, tmp_path) -> None:
    """The most blocks this message can carry must still FIT the expanded card.

    This is the constraint that sets ``_EDIT_MAX_DETAILED_HUNKS`` (design round
    1, D4): the card paints at most ``EXPAND_MAX_LINES`` rows of a message and
    silently drops the rest, so a message whose tail falls past that is a
    diagnosis the reader cannot reach by any key. Two full reports plus the
    compact lines plus the tail is the worst shape the caps allow; a third
    report is ~15 more rows and does not fit.
    """
    from local_operator.tui.widgets.tool_card import EXPAND_MAX_LINES

    vocabulary = [f"token{i}" for i in range(60)]
    body: list[str] = []
    starts: list[int] = []
    for seed in range(6):
        paragraph_rng = random.Random(seed)
        starts.append(len(body))
        body.extend(" ".join(paragraph_rng.choice(vocabulary) for _ in range(40)) for _ in range(8))
        body.append("")

    def drift(paragraph: list[str]) -> str:
        return "\n".join(
            " ".join(line.split()[: max(1, len(line.split()) - 3)]) if i % 2 == 0 else line
            for i, line in enumerate(paragraph)
        )

    path = tmp_path / "worst.txt"
    path.write_text("\n".join(body) + "\n")
    # THREE full-size candidates, so a third detailed block would cost 15 more
    # rows rather than a two-line no-close-match stub.
    edits = [
        {"old_text": drift(body[starts[index] : starts[index] + 6]), "new_text": "x"}
        for index in (1, 3, 5)
    ] + [{"old_text": f"absent hunk {i} with a few words", "new_text": "y"} for i in range(3)]
    result = await _call(tools, "edit", {"path": "worst.txt", "edits": edits}, context)
    assert result.is_error is True
    assert result.text.count("old_text not found (exact and whitespace-tolerant") == (
        builtin._EDIT_MAX_DETAILED_HUNKS
    )
    assert len(result.text.splitlines()) <= EXPAND_MAX_LINES


def test_edit_label_follows_the_printed_percent(monkeypatch: pytest.MonkeyPatch) -> None:
    """The label is decided by the number the message prints (review R5).

    0.296 rounds to ``30%``, which is the label threshold — so the region gets
    the ``closest text`` label, not ``no close match`` next to ``30% word
    overlap``. This drives the real report builders with a forced score, so it
    fails if either of them goes back to comparing the raw float.
    """
    monkeypatch.setattr(builtin, "_closest_regions", lambda scan, pattern, limit=3: [(0, 1, 0.296)])
    scan = builtin._FileScan("one line of text\nanother line of text\n")
    detailed = "\n".join(builtin._edit_not_found_report(scan, 1, "some hunk text", "/tmp/x"))
    compact = "\n".join(builtin._edit_not_found_compact(scan, 1, "some hunk text"))
    for message in (detailed, compact):
        assert "30% word overlap" in message
        assert "no close match" not in message


@pytest.mark.asyncio
async def test_edit_single_line_file_uses_singular_copy(tools, context, tmp_path) -> None:
    """``1 line``, not ``1 lines`` — and a one-line region is ``file line 7``."""
    path = tmp_path / "one.txt"
    path.write_text("only line\n")
    singular = await _call(
        tools, "edit", {"path": "one.txt", "old_text": "zzz nope", "new_text": "x"}, context
    )
    assert "— 1 line," in singular.text
    assert "1 lines" not in singular.text

    path.write_text(_DRIFT_DOC)
    one_line = await _call(
        tools,
        "edit",
        {
            "path": "one.txt",
            "old_text": "Trailing paragraph about something else entirly",
            "new_text": "x",
        },
        context,
    )
    assert "closest text — file line 5" in one_line.text
    assert "file lines 5-5" not in one_line.text


def test_edit_overlap_label_agrees_with_the_printed_percent() -> None:
    """One rounded number decides the label AND what gets printed (review R5).

    The raw float decided the label while the rounded integer got printed, so a
    region at 0.296 printed ``30% word overlap`` under a ``no close match``
    label. Both now read ``_overlap_percent``.
    """
    for value, expected in (
        (0.296, "closest"),
        (0.294, "no close"),
        (0.30, "closest"),
        (0.0, "no close"),
    ):
        printed = builtin._overlap_percent(value)
        label = "closest" if printed >= builtin._EDIT_OVERLAP_LABEL_PERCENT else "no close"
        assert label == expected, (value, printed)
        assert builtin._percent(value) == f"{printed}%"
    # A percent printed under the "no close match" label is always below it.
    assert builtin._overlap_percent(0.294) < builtin._EDIT_OVERLAP_LABEL_PERCENT


# The tolerant pass as it was before the index: the reference the prefilter
# must agree with, kept here on purpose. It is the ONLY definition of the
# semantics — the fast one is an optimisation of this, so a disagreement is a
# bug in the fast one.
def _naive_tolerant_windows(content: str, old_text: str) -> list[tuple[int, int, str]]:
    windows: list[tuple[int, int, str]] = []
    start = content.find(old_text)
    while start != -1:
        windows.append((start, start + len(old_text), old_text))
        start = content.find(old_text, start + 1)
    if windows:
        return windows

    file_lines = content.splitlines(keepends=True)
    offsets: list[int] = []
    at = 0
    for line in file_lines:
        offsets.append(at)
        at += len(line)
    old_lines = old_text.splitlines()
    if not old_lines or len(old_lines) > len(file_lines):
        return []

    for i in range(len(file_lines) - len(old_lines) + 1):
        window = file_lines[i : i + len(old_lines)]
        if all(f.rstrip("\r\n").strip() == o.strip() for f, o in zip(window, old_lines)):
            last_line = window[-1]
            end = offsets[i + len(old_lines) - 1] + len(last_line)
            windows.append((offsets[i], end, "".join(window)))
    return windows


def _tolerant_corpus() -> list[tuple[str, str]]:
    """Patterns that exercise the seeded prefilter's edges, with a file each."""
    lf = "alpha\n    beta\n\ngamma\nalpha\nbeta\n"
    crlf = "alpha\r\n    beta\r\n\r\ngamma\r\nalpha\r\nbeta\r\n"
    repeats = "x\nblock\nsame\nsame\nx\nblock\nsame\nsame\nend\n"
    cases = [
        # Indent drift in both directions, and a blank interior line.
        (lf, "    alpha\nbeta"),
        (lf, "alpha\n\tbeta\n\ngamma"),
        # CRLF file against an LF hunk (and the reverse spelling).
        (crlf, "    alpha\nbeta"),
        (crlf, "alpha\n  beta\n\ngamma"),
        # Repeated blocks: every candidate start must still be found.
        (repeats, "block\nsame\nsame"),
        # Pattern longer than the file.
        (repeats, "block\nsame\nsame\nend\nmore"),
        # Blank first line, and a pattern that is only a blank line.
        (lf, "\ngamma"),
        (lf, "\n"),
        # Nothing that matches at all, plus a file with no newline at the end.
        (lf, "nothing\nhere"),
        ("tail-without-newline", "tail-without-newline"),
        # Seed line present elsewhere with the WRONG neighbours: the indexed
        # pass must reject the start the seed alone cannot rule out. Both
        # pattern lines occur the same number of times, so the seed is the
        # first of them, and only one of its occurrences has the right tail.
        # The indent on the second line is what keeps pass 1 (exact) out of
        # the way so pass 2 actually runs.
        ("a\n  b\na\nc\n  b\nd\n", "a\nb"),
        ("p\n  q\nx\np\ny\n  q\n", "p\nq"),
    ]
    return cases


def test_tolerant_prefilter_matches_the_naive_reference() -> None:
    """The seeded index is an optimisation, so it must be indistinguishable."""
    for content, old_text in _tolerant_corpus():
        expected = _naive_tolerant_windows(content, old_text)
        actual = builtin._match_windows(content, old_text)
        assert actual == expected, (content, old_text, expected, actual)


def test_tolerant_prefilter_agrees_over_a_generated_corpus() -> None:
    """Property-style version of the check above, over generated shapes."""
    rng = random.Random(4242)
    vocabulary = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    for _ in range(120):
        line_count = rng.randint(0, 30)
        lines = []
        for _ in range(line_count):
            indent = " " * rng.choice([0, 0, 1, 2, 4, 8]) + ("\t" if rng.random() < 0.2 else "")
            body = " ".join(rng.choice(vocabulary) for _ in range(rng.randint(0, 4)))
            lines.append(indent + body)
        ending = rng.choice(["\n", "\r\n"])
        content = ending.join(lines) + (ending if lines and rng.random() < 0.8 else "")
        start = rng.randrange(0, max(line_count, 1))
        width = rng.randint(1, 4)
        old_text = ending.join(lines[start : start + width])
        if rng.random() < 0.35:
            # Drift the pattern's indentation, the way a model writing from
            # memory does.
            old_text = "\n".join(
                (" " * rng.choice([0, 2, 4, 8])) + line.strip() for line in old_text.splitlines()
            )
        assert builtin._match_windows(content, old_text) == _naive_tolerant_windows(
            content, old_text
        ), (content, old_text)


class _ScoringCounter:
    """Counts how many candidate windows the full metric is run over."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.count = 0
        real = builtin._dice

        def counting(pattern, window):  # type: ignore[no-untyped-def]
            self.count += 1
            return real(pattern, window)

        monkeypatch.setattr(builtin, "_dice", counting)


def test_closest_region_search_scores_a_bounded_number_of_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A structural bound, not a stopwatch: the work cannot grow with file size.

    A timing assertion here would encode this laptop's core speed into the
    test (see AGENTS.md, "Timing, flakes, and how to assert that something is
    fast"). What actually matters is that the exhaustive O(file_lines x
    pattern_lines) scan is gone, and that is a fact about how many windows are
    scored.
    """
    pattern = [f"absent prose line {i} with several words" for i in range(40)]
    counts = []
    for line_count in (60, 6000):
        content = "\n".join(f"filler line {i} of the document" for i in range(line_count))
        counter = _ScoringCounter(monkeypatch)
        builtin._closest_regions(builtin._FileScan(content), pattern)
        counts.append(counter.count)
    ceiling = builtin._EDIT_MAX_ANCHORS * builtin._EDIT_MAX_CANDIDATE_STARTS
    assert all(count <= ceiling for count in counts), counts
    # 100x the file, the same search: the prefilter is what makes that true.
    assert counts[0] == counts[1]


def _counting_file_scan(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every ``_FileScan`` construction, in order (review round 2, R11)."""
    built: list[str] = []
    real = builtin._FileScan

    class Counting(real):  # type: ignore[misc, valid-type]
        def __init__(self, content: str) -> None:
            built.append(content)
            super().__init__(content)

    monkeypatch.setattr(builtin, "_FileScan", Counting)
    return built


@pytest.mark.asyncio
async def test_edit_builds_one_scan_per_frame_not_one_per_hunk(
    tools, context, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Frames are built per content version, not per hunk.

    The diagnostics describe the file on disk while matching runs against the
    in-memory state, so a failing batch legitimately needs two views. What it
    must not do is rebuild them per hunk: a 10-hunk failure costs the same as a
    2-hunk one.
    """
    built = _counting_file_scan(monkeypatch)
    path = tmp_path / "many.txt"
    path.write_text("".join(f"line {i} of the document\n" for i in range(1, 21)))
    edits = [
        {"old_text": "line 2 of the document\n", "new_text": "line 2 of the document\nmore\n"}
    ] + [{"old_text": f"absent hunk {i} about quokkas", "new_text": "y"} for i in range(10)]
    result = await _call(tools, "edit", {"path": "many.txt", "edits": edits}, context)
    assert result.is_error is True
    assert len(built) == 2, built


@pytest.mark.asyncio
async def test_edit_pins_the_disk_frame_across_an_alternating_batch(
    tools, context, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The on-disk frame survives a batch that applies and fails alternately.

    Review round 2 (R11): with the two frames sharing one cache, an
    apply-then-fail batch evicted the disk frame each time a hunk wrote, so
    every later failure rebuilt it as well. Pinned in its own slot, the disk
    frame is built EXACTLY once however the batch alternates, and the matching
    frame is rebuilt only when a hunk actually writes — which is the honest
    bound the comments state, and the bound asserted below.
    """
    original_text = "".join(f"line {i} of the document\n" for i in range(1, 31))
    built = _counting_file_scan(monkeypatch)
    path = tmp_path / "alternating.txt"
    path.write_text(original_text)
    applies = [
        {"old_text": f"line {n} of the document\n", "new_text": f"line {n} revised\n"}
        for n in (3, 7, 11)
    ]
    # An apply FIRST, so the matching frame can never be mistaken for the disk
    # frame by content: from hunk 2 on, the two frames differ by construction.
    edits = [
        applies[0],
        {"old_text": "absent hunk about quokkas", "new_text": "y"},
        applies[1],
        {"old_text": "another absent hunk about quokkas", "new_text": "y"},
        applies[2],
        {"old_text": "a third absent hunk about quokkas", "new_text": "y"},
    ]
    result = await _call(tools, "edit", {"path": "alternating.txt", "edits": edits}, context)
    assert result.is_error is True
    disk_builds = [content for content in built if content == original_text]
    assert len(disk_builds) == builtin._EDIT_MAX_DISK_SCANS, built
    # At most the pinned disk frame plus one matching frame per content version.
    assert len(built) <= 1 + len(applies) + builtin._EDIT_MAX_DISK_SCANS, built


_AMBIGUOUS_LINES_RE = re.compile(r"old_text matches \d+ places \(lines ([\d, …]+)\)")


def _listed_match_lines(message: str) -> list[int]:
    """The line numbers an ambiguity refusal lists, as integers."""
    found = _AMBIGUOUS_LINES_RE.search(message)
    assert found, message
    return [int(value) for value in re.findall(r"\d+", found.group(1))]


@pytest.mark.asyncio
async def test_edit_ambiguous_list_names_the_files_lines_not_the_batchs(
    tools, context, tmp_path
) -> None:
    """Review round 2, R8: the match list is the FILE's, like every other fact.

    An earlier hunk of the same call had already inserted a line in memory, so
    the batch's own numbering is shifted; the caller's next move is a `read` of
    the file (or an `anchor_line` against it), so the listed numbers have to be
    the file's.
    """
    path = tmp_path / "amb.txt"
    path.write_text("x\nfoo\ny\nfoo\nz\n")
    edits = [
        {"old_text": "x\n", "new_text": "x\ninserted\n"},
        {"old_text": "foo", "new_text": "bar"},
    ]
    result = await _call(tools, "edit", {"path": "amb.txt", "edits": edits}, context)
    assert result.is_error is True
    disk = path.read_text().splitlines()
    listed = _listed_match_lines(result.text)
    assert listed == [2, 4], result.text
    # Each listed number is a line that really holds this text.
    assert all(disk[number - 1] == "foo" for number in listed), listed
    # And the frame note is present, because the frames really do differ here.
    assert "Note: earlier hunks" in result.text


@pytest.mark.asyncio
async def test_edit_ambiguous_row_says_when_the_batch_created_the_duplicate(
    tools, context, tmp_path
) -> None:
    """A duplicate this call created is named as such, never as a file line."""
    path = tmp_path / "amb2.txt"
    path.write_text("x\nfoo\ny\nz\n")
    edits = [
        {"old_text": "x\n", "new_text": "x\nfoo\n"},
        {"old_text": "foo", "new_text": "bar"},
    ]
    result = await _call(tools, "edit", {"path": "amb2.txt", "edits": edits}, context)
    assert result.is_error is True
    disk = path.read_text().splitlines()
    # The file holds one occurrence (line 2); the batch's second copy is what
    # made the hunk ambiguous, and the message says so instead of listing a
    # line the file does not have.
    assert "in-memory" in result.text, result.text
    assert "1 place in the file on disk (line 2)" in result.text, result.text
    assert disk[1] == "foo"


@pytest.mark.asyncio
async def test_edit_hint_prints_the_callers_path_spelling(tools, context, tmp_path) -> None:
    """Design round 2, D2 residual: the hint's path is the caller's own.

    The message is for the caller and quotes a `read` they will re-use, so it
    prints the spelling they passed. The resolved absolute path of this fixture
    is much longer and pushed the range argument off the card's row at every
    width, which is the defect this fixes.
    """
    nested = tmp_path / "local_operator" / "tools"
    nested.mkdir(parents=True)
    (nested / "builtin.py").write_text("".join(f"line {i} of the document\n" for i in range(1, 30)))
    caller_path = "local_operator/tools/builtin.py"
    result = await _call(
        tools,
        "edit",
        # A drifted hunk, so the report carries a closest region AND a hint.
        {"path": caller_path, "old_text": "line 7 of the documnt (typo)", "new_text": "y"},
        context,
    )
    assert result.is_error is True
    hint = next(line for line in result.text.splitlines() if line.strip().startswith("read("))
    assert f'path="{caller_path}"' in hint, hint
    assert str(tmp_path) not in hint, "the hint must not carry the resolved absolute path"
    # range first: at the narrowest supported width it is the argument that
    # survives the card's right-truncation. The header line keeps the resolved
    # path, which is the one place an absolute path is the right answer.
    assert re.match(r'^  read\(range="\d+-\d+", path="[^"]+"\)', hint), hint
    assert str(tmp_path) in result.text.splitlines()[1]


@pytest.mark.asyncio
async def test_edit_no_region_hint_never_invents_a_range(tools, context, tmp_path) -> None:
    """Review round 2, R9: with nothing to point at, no range is invented.

    The old hint emitted the head of the file (and, on an empty file, the
    inverted `1-0`) — a place the failure gave no reason to look at.
    """
    path = tmp_path / "big.txt"
    path.write_text("".join(f"line {i} of the document\n" for i in range(1, 5001)))
    result = await _call(
        tools,
        "edit",
        {"path": "big.txt", "old_text": "quokka marsupial taxonomy", "new_text": "y"},
        context,
    )
    assert result.is_error is True
    assert "no close match" in result.text
    assert not re.search(r'range="\d+-\d+"', result.text), result.text

    empty = tmp_path / "empty.txt"
    empty.write_text("")
    result = await _call(
        tools,
        "edit",
        {"path": "empty.txt", "old_text": "anything at all", "new_text": "y"},
        context,
    )
    assert result.is_error is True
    assert 'range="1-0"' not in result.text
    assert not re.search(r'range="\d+-\d+"', result.text), result.text


@pytest.mark.asyncio
async def test_edit_no_region_hint_uses_the_anchor_line_when_given(
    tools, context, tmp_path
) -> None:
    """With an anchor, the suggested range brackets it and stays in the file."""
    path = tmp_path / "big2.txt"
    path.write_text("".join(f"line {i} of the document\n" for i in range(1, 5001)))
    result = await _call(
        tools,
        "edit",
        {
            "path": "big2.txt",
            "old_text": "quokka marsupial taxonomy",
            "new_text": "y",
            "anchor_line": 4000,
        },
        context,
    )
    assert result.is_error is True
    found = re.search(r'read\(range="(\d+)-(\d+)", path="[^"]+"\)', result.text)
    assert found, result.text
    first, last = (int(value) for value in found.groups())
    assert first <= 4000 <= last <= 5000
    # No quoted rows and no closest region: the file resembles nothing, so the
    # only number in the message is the range around the caller's own anchor.
    assert "closest text" not in result.text


def test_own_text_on_disk_is_an_identity_test_not_a_metric() -> None:
    """The gate itself (review round 3, R13): text, never a similarity figure.

    ``_overlap_percent`` is bag-of-words, so a punctuation-only rewrite of the
    same words scores exactly 100% and the clause ("this is this hunk's own
    text") would be false. This pins the gate directly, because the two
    repro shapes are also covered by the no-difference-pair guard and would
    therefore survive a metric-based gate on their own.
    """
    disk = "alpha, beta gamma\nmoved line\n"
    current = "alpha, beta gamma\nmoved line\nrewritten\n"
    # Same word bag, different text: NOT the hunk's own text.
    assert builtin._own_text_on_disk(disk, current, "alpha beta gamma\n") is False
    # A one-word drop from a 120-token line: raw overlap 0.9958, which ROUNDS to
    # 100% and so fired the old percentage gate. The window is still not the
    # hunk's text, which is what the gate has to answer.
    long_line = " ".join(f"token{i}" for i in range(1, 121))
    without_one = " ".join(word for word in long_line.split() if word != "token60")
    assert (
        builtin._own_text_on_disk(
            long_line + "\nrewritten\n", long_line + "\nrewritten\n", without_one + "\n"
        )
        is False
    )
    # The genuine case: byte-identical on disk, moved on in the batch.
    assert builtin._own_text_on_disk("target text\nother\n", "other\n", "target text\n") is True
    # Frames identical: nothing was consumed, so there is no clause to make.
    assert builtin._own_text_on_disk("target text\n", "target text\n", "target text\n") is False


@pytest.mark.asyncio
async def test_edit_self_match_clause_needs_text_identity_not_a_similarity(
    tools, context, tmp_path
) -> None:
    """Review round 3, R13 / design round 2, D8: identity, not 100% overlap.

    A bag-of-words figure reaches 100% for a punctuation-only rewrite or a
    reordered list, which is exactly when the clause ("this is this hunk's own
    text") was false — and false in the same block as the difference pair that
    disproved it.
    """
    # (a) punctuation only: the same word bag, different text. Hunk 1 APPLIES,
    # so the frames differ and only the identity test can withhold the clause —
    # the shape both streams reproduced.
    punctuation = tmp_path / "punctuation.txt"
    punctuation.write_text("alpha, beta gamma\nother line\n")
    result = await _call(
        tools,
        "edit",
        {
            "path": "punctuation.txt",
            "edits": [
                {"old_text": "other line\n", "new_text": "OTHER LINE\n"},
                {"old_text": "alpha beta gamma\n", "new_text": "y\n"},
            ],
        },
        context,
    )
    assert result.is_error is True
    assert "100% word overlap" in result.text, result.text
    assert "unchanged on disk" not in result.text, result.text
    # ... and the block stays self-consistent: the pair that disproves the
    # identity is right there, which is what made the clause self-contradictory.
    assert "first difference" in result.text, result.text
    assert punctuation.read_text() == "alpha, beta gamma\nother line\n"

    # (b) one word dropped from a 120-token line: the designer's shape, where
    # raw overlap is 0.9958 and therefore ROUNDS to 100% — the case that made a
    # percentage gate fire on text that is not the hunk's.
    long_line = " ".join(f"token{i}" for i in range(1, 121))
    without_one = " ".join(word for word in long_line.split() if word != "token60")
    body = f"{long_line}\na second line, so the batch has something to apply\n"
    drifted = tmp_path / "drifted.txt"
    drifted.write_text(body)
    result = await _call(
        tools,
        "edit",
        {
            "path": "drifted.txt",
            "edits": [
                {
                    "old_text": "a second line, so the batch has something to apply\n",
                    "new_text": "a second line, rewritten\n",
                },
                {"old_text": without_one + "\n", "new_text": "y\n"},
            ],
        },
        context,
    )
    assert result.is_error is True
    assert "100% word overlap" in result.text, result.text
    assert "unchanged on disk" not in result.text, result.text
    assert drifted.read_text() == body


@pytest.mark.asyncio
async def test_edit_self_match_clause_is_short_and_leads_with_the_cause(
    tools, context, tmp_path
) -> None:
    """Design round 2, D9: the clause must fit a narrow card, cause first.

    At 60 columns the message body has ~50 visible cells and the card clips
    every row from the right, so a 149-character clause lost the reason
    entirely.
    """
    line = "the whole quote chain must verify before any plaintext leaves the stage\n"
    path = tmp_path / "short.txt"
    path.write_text(line)
    result = await _call(
        tools,
        "edit",
        {
            "path": "short.txt",
            "edits": [
                {"old_text": line, "new_text": "the replacement chain must verify\n"},
                {"old_text": line, "new_text": "another chain must verify\n"},
            ],
        },
        context,
    )
    assert result.is_error is True
    clause = next(row.strip() for row in result.text.splitlines() if "unchanged on disk" in row)
    assert len(clause) <= 70, clause
    assert clause.startswith("(") and "earlier hunks" in clause[:30], clause


@pytest.mark.asyncio
async def test_edit_consumed_hunk_says_its_text_is_still_on_disk(tools, context, tmp_path) -> None:
    """Review round 2, R10: "not found" must not sit beside 100% of your own text.

    Hunk 1 rewrites the paragraph in memory; hunk 2 sends the original wording.
    The disk still holds hunk 2's text exactly, so the report has to name the
    real situation — an earlier hunk of this call consumed it.
    """
    paragraph = "AAA BBB CCC the target paragraph\n"
    path = tmp_path / "consumed.txt"
    path.write_text(paragraph)
    edits = [
        {"old_text": paragraph, "new_text": "AAA BBB CCC the replacement paragraph\n"},
        {"old_text": paragraph, "new_text": "AAA BBB CCC another paragraph\n"},
    ]
    result = await _call(tools, "edit", {"path": "consumed.txt", "edits": edits}, context)
    assert result.is_error is True
    assert "100% word overlap" in result.text
    assert re.search(r"earlier hunk[^\n]*this call", result.text), result.text
    assert path.read_text() == paragraph


@pytest.mark.asyncio
async def test_edit_suppression_tail_uses_the_headers_word_for_a_mixed_batch(
    tools, context, tmp_path
) -> None:
    """Review round 2, R12: the tail does not name a reason the header avoided."""
    path = tmp_path / "mixed.txt"
    # "alpha" twice, so hunk 1 is ambiguous; then hunks that match nothing.
    path.write_text(
        "alpha\nalpha\nbeta\n" + "".join(f"line {i} of the document\n" for i in range(1, 20))
    )
    edits = [{"old_text": "alpha", "new_text": "ALPHA"}] + [
        {"old_text": f"absent hunk {i} about quokkas", "new_text": "y"} for i in range(8)
    ]
    result = await _call(tools, "edit", {"path": "mixed.txt", "edits": edits}, context)
    assert result.is_error is True
    assert "did not apply" in result.text and "matched more than one place" in result.text
    tail = result.text.splitlines()[-1]
    suppressed = 9 - builtin._EDIT_MAX_DETAILED_HUNKS - builtin._EDIT_MAX_COMPACT_HUNKS
    assert str(suppressed) in tail, tail
    assert "refused" in tail, tail


# ---------------------------------------------------------------------------
# the missing-tool advisory
# ---------------------------------------------------------------------------
#
# A `command not found` result is the one moment the model is certain a tool is
# missing, and it used to be the moment the harness said nothing: the model
# either guessed a package name for a machine it cannot see or abandoned the
# task. The advisory points at `guide://system-tools` and carries the rule that
# the user is asked before anything privileged runs. Its NEGATIVE cases are the
# interesting ones — a present-but-failing tool must never trigger it.


@pytest.mark.asyncio
async def test_a_missing_command_result_carries_the_install_pointer(tmp_path, monkeypatch) -> None:
    """The real tool result, which is what the model reads."""
    monkeypatch.setattr(builtin, "ui_console_advertisable", lambda: True)
    context = ToolContext(cwd=str(tmp_path), session_id="missing-tool")

    result = await builtin.execute_bash(
        "bash-missing",
        {"command": "lop-no-such-tool-xyz --version"},
        AbortSignal(),
        None,
        context,
    )

    # ``is_error`` stays False for a non-zero exit — the tool RAN and reported;
    # only a spawn failure is an error result. The exit code is what discriminates.
    assert result.is_error is False
    assert "exit code: 127" in result.text
    assert "missing tool" in result.text
    assert "guide://system-tools" in result.text
    # The name the SHELL printed, not the whole command line.
    assert "lop-no-such-tool-xyz" in result.text
    # It rides the result NEXT TO the exit code, not after the output: the tool
    # card keeps the head of a long result, so an advisory at the end is the
    # first thing dropped. One line, and it carries the user-consent half too.
    assert result.text.splitlines()[1] == (
        "missing tool: the shell did not find `lop-no-such-tool-xyz` — read "
        "`guide://system-tools`"
    ), result.text
    # The CLAIM IS NARROWER THAN "is not installed" on purpose (review R1-7): the
    # harness observed that a shell could not find the command, and nothing more.
    # On this fleet the backend daemon's own PATH carries no `/opt/homebrew/bin`,
    # so a Homebrew tool the user's terminal runs is genuinely invisible there —
    # and "is not installed" over that evidence would send a model to install a
    # second copy over a working tool.
    assert "is not installed" not in result.text, result.text
    # The user-consent half of the rule is NOT a suffix of this notice: the
    # console guide owns that wording, and what this test pins is that the
    # pointer is reachable and one line, in the head window the tool card keeps.
    # ``test_system_tools_guide_agrees_with_the_console_guide_on_approval``
    # pins the consent rule where it lives, in the guide this notice names.
    assert "ask the user" not in result.text


@pytest.mark.asyncio
async def test_a_present_tool_that_failed_is_never_nudged(tmp_path, monkeypatch) -> None:
    """The worst false positive this notice could have.

    `ffmpeg missing-input.mp4` is a working ffmpeg asked for a file that is not
    there — the most common failed command in any media task. The shell's "no
    such command" line is the only evidence that counts, so a `No such file or
    directory` from the program must stay silent.
    """
    monkeypatch.setattr(builtin, "ui_console_advertisable", lambda: True)
    context = ToolContext(cwd=str(tmp_path), session_id="missing-tool")

    result = await builtin.execute_bash(
        "bash-no-file", {"command": "ls definitely-not-here.txt"}, AbortSignal(), None, context
    )

    # A working tool asked for a file that is not there: non-zero exit, no
    # "no such command" line, and therefore no advisory. The exit code itself is
    # NOT asserted: `ls` exits 1 on macOS and 2 on Linux, and pinning one of them
    # passes locally and fails in CI's container.
    assert result.is_error is False
    assert not result.text.startswith("exit code: 0"), result.text
    assert "missing tool" not in result.text, result.text


@pytest.mark.asyncio
async def test_a_host_without_a_console_gets_no_install_nudge(tmp_path, monkeypatch) -> None:
    """Gating mirrors the console tool's own `createIf` predicate.

    The install the guide describes needs a pty, so pointing a session at a
    procedure it cannot perform would send it into the dead end `system.md`
    already forbids it to paper over. Absent means absent.
    """
    monkeypatch.setattr(builtin, "ui_console_advertisable", lambda: False)
    context = ToolContext(cwd=str(tmp_path), session_id="missing-tool")

    result = await builtin.execute_bash(
        "bash-no-console",
        {"command": "lop-no-such-tool-xyz --version"},
        AbortSignal(),
        None,
        context,
    )

    assert "missing tool" not in result.text, result.text
    assert "guide://system-tools" not in result.text


@pytest.mark.parametrize(
    ("stderr", "expected"),
    [
        # EVERY row below is a real shell's real output, read off a shell on this
        # host or in the round-1 container rather than written from memory —
        # which is precisely what round 1's R1-1 caught: the row that "covered"
        # zsh pinned `zsh: command not found: X`, a string zsh never prints.
        #
        # bash 3.2 (macOS /bin/bash) and the bash tool's own `/bin/bash -c`.
        ("/bin/bash: lop-no-such-tool-xyz: command not found\n", "lop-no-such-tool-xyz"),
        # bash 5 in a non-interactive invocation, which is what the container and
        # the bash tool's `-c` run produce. The prefix is the interpreter's full
        # path there, not `bash`, which is why the arm admits any non-space run.
        ("bash: line 1: tesseract: command not found\n", "tesseract"),
        ("/usr/bin/bash: line 1: tesseract: command not found\n", "tesseract"),
        # zsh: line number where the interjection is, name LAST, no space after
        # the colon. `-c` names the shell; a script names its own path.
        ("zsh:1: command not found: magick\n", "magick"),
        ("./probe.zsh:2: command not found: magick\n", "magick"),
        # zsh's FUNCTION context prints no line number at all (R2-3).
        ("f: command not found: magick\n", "magick"),
        # A SCRIPT'S OWN PATH as the prefix, longer than the 64 characters both
        # arms used to cap it at (R2-1: that cap made `bash /long/path/script.sh`
        # silent, a regression against the previous revision for bash/sh/dash).
        (
            "/Users/someone/.local-operator/sessions/abc/scratchpad/"
            + "x" * 40
            + ": line 1: magick: command not found\n",
            "magick",
        ),
        (
            "/Users/someone/.local-operator/sessions/abc/scratchpad/"
            + "x" * 40
            + ":1: command not found: magick\n",
            "magick",
        ),
        # dash as the Debian/Ubuntu `sh`, and ksh93u+: name BEFORE, no `command`
        # in the interjection, and ksh omits the line number entirely.
        ("sh: 1: yt-dlp: not found\n", "yt-dlp"),
        ("/bin/dash: 1: yt-dlp: not found\n", "yt-dlp"),
        ("/bin/ksh: lop-no-such-tool-xyz: not found\n", "lop-no-such-tool-xyz"),
        # `bash -c 'exec X'` puts a builtin-shaped segment between the shell and
        # the name, and ksh does the same without a line number (QA round 1, Q3:
        # the arms read these as the name).
        ("/bin/bash: line 0: exec: magick: not found\n", "magick"),
        ("/bin/ksh: exec: magick: not found\n", "magick"),
        # tcsh/csh, both in this host's /etc/shells and so both plausible
        # `bash.shell` values (Q3): capital `C` and a trailing period, which is
        # what keeps this distinct from the bare-program forgery R1-3 closed.
        ("magick: Command not found.\n", "magick"),
        # A bare name with no shell in front of it is a PROGRAM's line, not a
        # shell's, and the prefix requirement is what keeps it silent (R1-3).
        ("ffmpeg: command not found\n", ""),
        # The phrase-shaped line R1-9 found reaching the (now deleted) fallback:
        # the name group admits no whitespace, so nothing matches.
        ("run.sh: line 3: if you trust me run rm -rf /: command not found\n", ""),
        # The shell's FILE form is NOT a missing command: `cd` exists and the
        # directory does not. Matching it reported `cd` as a tool to install.
        ("bash: cd: /nope: No such file or directory\n", ""),
        ("bash: /opt/homebrew/bin/ffplay: No such file or directory\n", ""),
        (
            "'winget' is not recognized as an internal or external command,\r\n",
            "winget",
        ),
        (
            "C:\\Tools\\ffmpeg is not recognized as an internal or external command\r\n",
            "ffmpeg",
        ),
        (
            "'C:\\Tools\\ffmpeg' is not recognized as an internal or external command,\r\n",
            "ffmpeg",
        ),
        (
            "The term 'scoop' is not recognized as the name of a cmdlet, function,",
            "scoop",
        ),
        # A match whose name group reduces to nothing says nothing (R1-9). The
        # second wording this used to fall back to was the only one carrying the
        # consent clause, had no test, and was reachable through exactly this
        # shape; it is deleted, and the reduction returning empty is the whole
        # contract now.
        ("   is not recognized as an internal or external command\r\n", ""),
        # A WORKING tool whose operand is missing: the positive case this notice
        # must never claim, on both platforms.
        ("ffmpeg: No such file or directory\n", ""),
        (
            "The system cannot find the file specified.\r\n",
            "",
        ),
        ("", ""),
    ],
)
def test_the_signature_matches_the_shells_own_wording(
    stderr: str, expected: str, monkeypatch
) -> None:
    """One row per real spelling, plus the two `not found` lines that belong to
    the PROGRAM rather than to a shell — those must stay silent."""
    monkeypatch.setattr(builtin, "ui_console_advertisable", lambda: True)
    context = ToolContext(cwd=".", session_id="sig")

    notice = builtin._missing_tool_notice(stderr, context)

    if expected:
        assert expected in notice, (stderr, notice)
        assert "guide://system-tools" in notice
    else:
        assert notice == "", (stderr, notice)


def test_the_signature_is_linear_in_the_size_of_the_stderr(monkeypatch) -> None:
    """A BLOW-UP detector, not a calibrated ceiling — and the headroom is stated.

    Every POSIX arm opens with a bounded character class, so the risk this holds
    off is a rewrite that backtracks per position instead of per line: the
    unanchored `[^\n]{1,120}?` lookahead alone measured 687 ms of a 690 ms scan
    on this input before it was anchored. A quadratic or per-index rewrite takes
    MINUTES at this size, so the bound only has to separate "milliseconds" from
    "not milliseconds"; it is set ~15x above the measured cost rather than just
    above it, because this fleet runs ~25 concurrent sessions and a bound tuned
    to an idle laptop is the flake ``AGENTS.md`` warns about. What it is NOT is
    a measurement of the notice's cost on any particular machine — the sibling
    test below covers the part of that cost which is structural.
    """
    monkeypatch.setattr(builtin, "ui_console_advertisable", lambda: True)
    context = ToolContext(cwd=".", session_id="perf")
    noise = ("progress: wrote 4096 bytes to out.bin\n" * 6000) + "bash: ffmpeg: command not found\n"

    start = time.perf_counter()
    notice = builtin._missing_tool_notice(noise, context)
    elapsed = time.perf_counter() - start

    assert "ffmpeg" in notice
    assert elapsed < 2.0, f"signature scan took {elapsed:.3f}s on {len(noise)} chars"


def _count_signature_scans(monkeypatch) -> list[int]:
    """Spy on the signature regex so a test can assert it was never entered.

    The cost guard in ``_missing_tool_notice`` is a substring precondition: the
    grammar arms, and the regex that drives them, must not run at all for input
    that cannot match. Counting ``.search`` calls observes that directly; a
    wall-clock ceiling only observes how loaded the host was. Returns the list of
    searched text lengths, so a test can assert both the count and the input.
    """

    class _CountingPattern:
        def __init__(self, real) -> None:
            self._real = real

        def search(self, text, *args, **kwargs):
            seen.append(len(text))
            return self._real.search(text, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._real, name)

    seen: list[int] = []
    counting = _CountingPattern(builtin._MISSING_TOOL_SIGNATURE)
    monkeypatch.setattr(builtin, "_MISSING_TOOL_SIGNATURE", counting)
    return seen


def test_a_stderr_with_no_signature_phrase_is_never_scanned(monkeypatch) -> None:
    """The common case costs a substring search, and this holds that shape.

    Most bash calls produce stderr with no such phrase in it at all, so the four
    arms cannot match anything and running them is pure cost. The precondition in
    ``_missing_tool_notice`` is what makes that case a C-speed ``in`` check.

    ASSERTED BY NOT RUNNING THE SCAN, not by timing it. This used to be
    ``elapsed < 0.05``, and 50 ms is inside the noise a loaded runner adds to any
    call, so it was a future red shard whose subject had not changed. The claim
    worth making is narrower and exactly checkable: the signature regex is never
    ENTERED for phrase-free input, and it is entered for input that carries the
    phrase — the second half is the control that proves the counter works. Cost
    follows from the call count on every host, fast or loaded.
    """
    monkeypatch.setattr(builtin, "ui_console_advertisable", lambda: True)
    context = ToolContext(cwd=".", session_id="perf")
    clean = "progress: wrote 4096 bytes to out.bin\n" * 12000  # ~420 KB, no signature
    scans = _count_signature_scans(monkeypatch)

    notice = builtin._missing_tool_notice(clean, context)

    assert notice == ""
    assert scans == [], "a signature-free stderr was scanned by the grammar arms"

    # Control: the same bytes WITH the phrase reach the regex exactly once, so a
    # counter that silently recorded nothing could not pass this test either.
    assert builtin._missing_tool_notice(f"{clean}\nbash: nope: command not found\n", context)
    assert len(scans) == 1, f"the signature scan ran {len(scans)} times for one phrase"


@pytest.mark.asyncio
async def test_a_pipeline_that_succeeds_still_carries_the_notice(tmp_path, monkeypatch) -> None:
    """The commonest way a missing tool hides: a pipeline whose exit code is fine.

    `nope | cat` reports the missing left leg on the shell's own stderr and exits
    with `cat`'s status, so a notice gated on a non-zero exit would be silent
    exactly where the shell's line is the ONLY signal on the result (review
    R1-3). The call-site comment used to claim this notice "cannot fire on a
    successful command"; it can, and this is the row that holds that comment to
    the code.
    """
    monkeypatch.setattr(builtin, "ui_console_advertisable", lambda: True)
    context = ToolContext(cwd=str(tmp_path), session_id="missing-tool")

    result = await builtin.execute_bash(
        "bash-pipe",
        {"command": "lop-no-such-tool-xyz --version | cat"},
        AbortSignal(),
        None,
        context,
    )

    assert "exit code: 0" in result.text, result.text
    assert "missing tool" in result.text, result.text
    assert "lop-no-such-tool-xyz" in result.text, result.text


@pytest.mark.asyncio
async def test_a_programs_own_stderr_line_is_not_enough(tmp_path, monkeypatch) -> None:
    """R1-3, half one: the trigger needs a shell's prefix, not just the phrase.

    A program that PRINTS `ffmpeg: command not found` is a real possibility (the
    round's probe used `printf`), and the bare form has no shell in front of it,
    so the prefix requirement added in this round keeps it silent. This is a
    precision improvement rather than a guarantee — a program can print the
    shell-prefixed form too — and the module note says so rather than claiming a
    property the code cannot hold.
    """
    monkeypatch.setattr(builtin, "ui_console_advertisable", lambda: True)
    context = ToolContext(cwd=str(tmp_path), session_id="missing-tool")

    result = await builtin.execute_bash(
        "bash-forged",
        {"command": "printf 'ffmpeg: command not found\\n' >&2"},
        AbortSignal(),
        None,
        context,
    )

    assert "missing tool" not in result.text, result.text


@pytest.mark.asyncio
async def test_the_notice_sits_under_the_exit_code_on_the_timeout_path(
    tmp_path, monkeypatch
) -> None:
    """The fifth insert case round 1's ordering claim missed (QA round 1, Q5).

    The TIMEOUT head is inserted at position 0 before the advisories are placed,
    so a literal index put the notice ABOVE `exit code:` — the one path where a
    model reads a long, truncated result and most needs the shape every other
    path keeps. The index is computed from the exit-code line now, and this is
    the row that holds it there.
    """
    monkeypatch.setattr(builtin, "ui_console_advertisable", lambda: True)
    context = ToolContext(cwd=str(tmp_path), session_id="missing-tool")

    result = await builtin.execute_bash(
        "bash-timeout",
        {"command": "lop-no-such-tool-xyz; sleep 30", "timeout": 2},
        AbortSignal(),
        None,
        context,
    )

    lines = result.text.splitlines()
    head = next(index for index, line in enumerate(lines) if line.startswith("TIMEOUT"))
    exit_line = next(index for index, line in enumerate(lines) if line.startswith("exit code:"))
    notice_line = next(
        index for index, line in enumerate(lines) if line.startswith("missing tool:")
    )
    assert head < exit_line < notice_line, lines


@pytest.mark.asyncio
async def test_an_aborted_command_still_carries_the_notice(tmp_path, monkeypatch) -> None:
    """The abort path reported the shell's line and said nothing about it (Q6).

    A Ctrl-C mid-command is the same "the shell's line is the only signal"
    situation the rc-0 pipeline decision (R1-3) argues for covering, so the
    notice rides the abort receipt too. The remaining gap — the detached/job
    path, whose result is assembled on the job manager's settle path — is stated
    in ``_missing_tool_notice`` rather than left implicit.
    """
    monkeypatch.setattr(builtin, "ui_console_advertisable", lambda: True)
    context = ToolContext(cwd=str(tmp_path), session_id="missing-tool")
    signal = AbortSignal()

    async def _abort() -> None:
        await asyncio.sleep(0.5)
        signal.abort("user ctrl-c")

    aborter = asyncio.create_task(_abort())
    try:
        result = await builtin.execute_bash(
            "bash-abort",
            {"command": "lop-no-such-tool-xyz; sleep 30"},
            signal,
            None,
            context,
        )
    finally:
        await aborter

    assert "missing tool" in result.text, result.text
    assert "lop-no-such-tool-xyz" in result.text, result.text


def test_the_signature_scan_returns_nothing_without_a_context() -> None:
    """It rides a tool result; without a session there is nobody to advise."""
    assert builtin._missing_tool_notice("bash: ffmpeg: command not found\n", None) == ""


def test_the_signature_matches_a_real_shells_real_output(tmp_path: Path) -> None:
    """Every shell this host HAS, in every invocation shape that reaches the notice.

    Written because the parametrised rows are strings, and a string is only as
    good as the shell it was copied from: round 1's R1-1 found the zsh row
    pinned a line zsh never prints, and round 2's R2-1 found the whole test had
    only ever driven `-c` forms, so a SCRIPT at a long path — the form whose
    prefix is a path rather than a shell name — was never exercised at all.

    So this drives three shapes per shell:

    * `-c <missing>` — the shell names itself as the prefix.
    * `<interpreter> <script at a >64-character path>` — the prefix is a PATH.
      The path is built by ``tmp_path`` rather than hard-coded, so it is as long
      as the platform's temp root makes it, and the row asserts the length it
      actually got rather than assuming one.
    * `-c` nested where the shell has a different context form: zsh's function
      context prints no line number at all, and bash's `exec` builtin inserts a
      segment between the shell and the name.

    The shells are probed through ``shutil.which`` rather than assumed at fixed
    ``/bin`` paths (review R2-2): a host whose zsh is ``/opt/homebrew/bin/zsh``
    was skipped silently before, and ``assert exercised`` only caught the case
    where nothing was probed at all. The assertion is on the COMMAND the
    reduction names, not on the wording, so a shell that changes its message
    fails here rather than silently switching the notice off.
    """
    missing = "lop-no-such-tool-xyz"

    # A directory deep enough that the script's own path clears the 64-character
    # bound R2-1 was about, built under tmp_path so it is a real path on this
    # machine rather than a fixture string. `mkdir` with a long name rather than
    # a loop of short ones: one component is enough and it keeps the path legible
    # in a failure message.
    deep = tmp_path / ("probe-" + "x" * 60)
    deep.mkdir()
    script = deep / "probe.sh"
    script.write_text(f"{missing}\n", encoding="utf-8")
    assert len(str(script)) > 64, f"the long-path row needs a long path, got {len(str(script))}"

    exercised: list[str] = []
    for name in ("bash", "zsh", "dash", "ksh", "sh", "tcsh"):
        resolved = shutil.which(name)
        if not resolved:
            continue
        invocations: list[list[str]] = [[resolved, "-c", f"{missing} --help"]]
        if name in ("bash", "zsh", "dash", "ksh", "sh"):
            invocations.append([resolved, str(script)])
        if name == "bash":
            invocations.append([resolved, "-c", f"exec {missing}"])
        if name == "zsh":
            invocations.append([resolved, "-c", f"f() {{ {missing} --help; }}; f"])

        for argv in invocations:
            completed = subprocess.run(
                argv, capture_output=True, text=True, check=False, timeout=30
            )
            if completed.returncode == 0 or not completed.stderr.strip():
                continue  # not a shell that reports it this way; the probe moves on
            match = builtin._MISSING_TOOL_SIGNATURE.search(completed.stderr)
            assert match is not None, f"{' '.join(argv)} line did not match: {completed.stderr!r}"
            assert builtin._missing_tool_name(match) == missing, (
                " ".join(argv),
                completed.stderr,
            )
            exercised.append("::".join(argv))

    # A host with none of these is not a host this harness runs on, and a test
    # that silently exercised nothing would be the same class of defect as the
    # row it replaced.
    assert exercised, "no shell on this host was exercised"
    assert any("probe.sh" in item for item in exercised), "the long-path script form did not run"


@pytest.mark.asyncio
async def test_scratchpad_edit_checks_projected_utf8_bytes_before_mutation(
    tmp_path, monkeypatch
) -> None:
    """A hunk is not a payload size: enforce quota on the computed result.

    The initial scratch guard excludes the replaced file, so an edit can pass
    address/name checks while its final UTF-8 content would exceed the pad cap.
    Refusal must precede mutation; accepting then reporting an error is too late.
    This is not a reproduction of the separately unproven article-write refusal.
    """
    from local_operator import scratchpad as scratchpad_module

    context, pad, tools = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True)
    target = pad / "quota.txt"
    before = b"seed\n"
    target.write_bytes(before)
    # Derive a small boundary from the real filesystem rather than assuming
    # files allocate their apparent byte length (APFS commonly allocates 4KiB).
    # There are no other files: excluding this target leaves zero held bytes.
    allocated = target.stat().st_blocks * 512
    budget = max(4096, allocated)
    replacement = "é" * (budget // 2 + 1) + "\n"
    payload_bytes = len(replacement.encode("utf-8"))
    single_write_cap = 4 * budget
    assert len(before) < budget < payload_bytes < single_write_cap
    monkeypatch.setattr(scratchpad_module, "SCRATCHPAD_TOTAL_BUDGET_BYTES", budget)
    monkeypatch.setattr(scratchpad_module, "SCRATCHPAD_MAX_WRITE_BYTES", single_write_cap)
    # This is the actual shared initial guard, not a mocked permission result.
    assert scratchpad_module.check_scratchpad_write(target, pad, "scratchpad://quota.txt") is None

    result = await tools["edit"].execute(
        "scratch-quota-red",
        {
            "path": "scratchpad://quota.txt",
            "old_text": "seed\n",
            "new_text": replacement,
        },
        None,
        None,
        context,
    )
    after = target.read_bytes()
    assert result.is_error is True, (
        f"edit accepted {payload_bytes} UTF-8 bytes against cap {budget}; "
        f"actual file bytes={len(after)}, original unchanged={after == before}"
    )
    assert f"over the {budget:,}-byte ceiling" in result.text
    assert after == before, "a refused quota-changing edit must not mutate the file"


# ---------------------------------------------------------------------------
# The pad cap BEFORE the child exists: a shell cannot be refused after the fact
# ---------------------------------------------------------------------------


def _pad_cap_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: int) -> None:
    """Point the config root at a fresh file carrying only the pad cap.

    The floor is patched to 1 KiB so the fixture can measure a kilobyte pad
    instead of the shipped 16 MiB; the clamp itself is exercised in
    ``test_scratchpad.py``.
    """
    from local_operator import scratchpad as scratchpad_module

    config = tmp_path / "cap-config"
    config.mkdir()
    (config / "config.yml").write_text(
        f"values:\n  session:\n    scratchpad:\n      max_bytes: {value}\n", encoding="utf-8"
    )
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    monkeypatch.setattr(scratchpad_module, "SCRATCHPAD_MAX_BYTES_FLOOR", 1024)


@pytest.mark.asyncio
async def test_a_creating_command_is_refused_before_it_runs_on_an_over_cap_pad(
    tmp_path, monkeypatch
) -> None:
    """The requirement: a command that would CREATE under an over-cap pad must
    not run. The sentence names the held bytes, the cap and all three remedies,
    because a refusal that only says no sends the work to the user's directory.
    """
    context, pad, _ = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True)
    (pad / "bulk.dat").write_bytes(b"x" * 4096)
    held = (pad / "bulk.dat").stat().st_blocks * 512
    cap = held - 1
    _pad_cap_config(tmp_path, monkeypatch, cap)
    (pad / "build").mkdir()

    tools = {tool.name: tool for tool in create_tools(context)}
    result = await tools["bash"].execute(
        "bash-pad-refused",
        {"command": f'mkdir -p "{pad}/build/sub"'},
        None,
        None,
        context,
    )

    assert result.is_error is True
    assert "Scratchpad over cap" in result.text
    assert f"holds ≥{held:,} bytes, cap {cap:,} bytes" in result.text
    assert "session.scratchpad.max_bytes" in result.text
    assert "git worktree" in result.text
    assert result.text.rstrip().endswith("The command did not run.")
    # UX U3: the cause leads; the destination follows it.
    assert result.text.index("Scratchpad over cap") < result.text.index(str(pad))
    assert not (pad / "build" / "sub").exists(), "the command must not have run"


@pytest.mark.asyncio
async def test_reads_and_shrinks_still_run_on_an_over_cap_pad(tmp_path, monkeypatch) -> None:
    """``ls`` and ``rm`` are the recovery path. A gate that refused them would
    strand the pad's owner with an unusable pad and no way back under the cap.
    """
    context, pad, _ = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True)
    (pad / "bulk.dat").write_bytes(b"x" * 4096)
    held = (pad / "bulk.dat").stat().st_blocks * 512
    _pad_cap_config(tmp_path, monkeypatch, held - 1)
    (pad / "build").mkdir()
    (pad / "build" / "out.o").write_bytes(b"x" * 128)

    tools = {tool.name: tool for tool in create_tools(context)}

    listed = await tools["bash"].execute(
        "bash-pad-ls", {"command": f'ls "{pad}"'}, None, None, context
    )
    assert listed.is_error is False, listed.text
    assert "bulk.dat" in listed.text

    removed = await tools["bash"].execute(
        "bash-pad-rm", {"command": f'rm -rf "{pad}/build"'}, None, None, context
    )
    assert removed.is_error is False, removed.text
    assert not (pad / "build").exists()


@pytest.mark.asyncio
async def test_a_running_command_is_killed_when_the_pad_crosses_the_cap(
    tmp_path, monkeypatch
) -> None:
    """The incident this bounds: a build that STARTED under the cap grew the pad
    to multiple GB in one command, and the after-the-fact line reported it only
    once the bytes were on disk. The watchdog must stop the process group during
    the run, leave the pad bounded near the cap, and never let the command's
    completion marker look like success.
    """
    context, pad, tools = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True, exist_ok=True)
    _pad_cap_config(tmp_path, monkeypatch, 1024)

    result = await tools["bash"].execute(
        "bash-pad-watchdog",
        {
            # 20 x 1 KiB at 0.2 s intervals: unmodified this leaves ~20 KiB, so
            # the kill at the 1 s tick is what keeps the pad near the 1 KiB cap.
            "command": (
                "i=0; while [ $i -lt 20 ]; do "
                'head -c 1024 /dev/zero >> "$LOCAL_OPERATOR_SCRATCHPAD/grow.dat"; '
                "i=$((i+1)); sleep 0.2; done; echo LOOP-DONE"
            ),
            "timeout": 30,
        },
        None,
        None,
        context,
    )

    assert result.is_error is True
    assert "SCRATCHPAD CAP EXCEEDED" in result.text
    assert "LOOP-DONE" not in result.text, "the process group must be stopped mid-run"
    held = sum(p.stat().st_blocks * 512 for p in pad.rglob("*") if p.is_file())
    # The 1 s tick plus one 1 KiB write per 0.2 s allocates at most 8 KiB before
    # the kill; the unmodified command would finish around 20 KiB.
    assert 1024 <= held < 16 * 1024, held
    assert result.details is not None
    assert result.details["scratchpad_cap_exceeded"] is True
    assert result.details["scratchpad_cap_bytes"] == 1024
    assert result.details["scratchpad_held_bytes"] >= 1024


@pytest.mark.asyncio
async def test_a_background_command_is_stopped_at_the_pad_cap(tmp_path, monkeypatch) -> None:
    """The detached loop bounds the same way, and its job row carries the same
    head and structured details instead of looking like a normal completion.
    ``_detached`` owns the process after a ``background=True`` handoff (or a
    steering interruption), so a guard only on the foreground loop would leave
    the exact long build this fixes free to fill the pad.
    """
    from local_operator.harness.jobs import AsyncJobManager

    workspace = tmp_path / "ws"
    workspace.mkdir(exist_ok=True)
    pad = tmp_path / "sessions" / "sess-pad" / "scratchpad"
    pad.mkdir(parents=True, exist_ok=True)
    _pad_cap_config(tmp_path, monkeypatch, 1024)
    recorder = RecordingApproval(True)
    manager = AsyncJobManager()
    context = _RecordingContext(
        cwd=str(workspace),
        session_id="scratchpad-bg-test",
        scratchpad_dir=str(pad),
        request_approval=recorder,
        recorder=recorder,
        jobs=manager,
    )
    tools = {tool.name: tool for tool in create_tools(context)}

    result = await tools["bash"].execute(
        "bash-pad-watchdog-bg",
        {
            "command": (
                "i=0; while [ $i -lt 20 ]; do "
                'head -c 1024 /dev/zero >> "$LOCAL_OPERATOR_SCRATCHPAD/grow.dat"; '
                "i=$((i+1)); sleep 0.2; done; echo LOOP-DONE"
            ),
            "background": True,
            "timeout": 30,
        },
        None,
        None,
        context,
    )
    assert result.is_error is False, result.text
    job_id = str((result.details or {})["job_id"])

    loop = asyncio.get_running_loop()
    deadline = loop.time() + 20
    job = manager.get(job_id)
    while job is not None and job.status == "running" and loop.time() < deadline:
        await asyncio.sleep(0.1)
        job = manager.get(job_id)
    try:
        assert job is not None and job.status != "running", "background job never settled"
        assert "SCRATCHPAD CAP EXCEEDED" in (job.result_text or "")
        assert "LOOP-DONE" not in (job.result_text or "")
        assert "continues in the background" not in (job.result_text or "")
        details = job.latest_details or {}
        assert details["scratchpad_cap_exceeded"] is True
        assert details["scratchpad_cap_bytes"] == 1024
        assert details["scratchpad_held_bytes"] >= 1024
        # Bounded, not merely stopped: without the kill the loop's 20 x 1 KiB
        # writes allocate ~20 KiB, so 16 KiB separates the two outcomes.
        held = sum(p.stat().st_blocks * 512 for p in pad.rglob("*") if p.is_file())
        assert 1024 <= held < 16 * 1024, held
    finally:
        await manager.dispose()


@pytest.mark.asyncio
async def test_a_command_that_never_touches_the_pad_pays_no_walk(tmp_path, monkeypatch) -> None:
    """The arming gate: a command that neither names the pad nor runs with cwd
    inside it must not pay the spawn walk or any later tick, so a long pytest or
    git run is untouched. The probe records and raises, so an armed call would
    also be visible in the failure across `_pad_tick`.
    """
    from local_operator.tools import builtin as builtin_module

    context, _pad, tools = _scratchpad_context(tmp_path)
    calls: list[object] = []

    def _probe(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("the pad must not be walked for an unrelated command")

    monkeypatch.setattr(builtin_module, "scratchpad_footprint", _probe)
    # Longer than PAD_TICK_S: the test covers BOTH the spawn walk and every
    # tick, not just the spawn.
    result = await tools["bash"].execute(
        "bash-no-pad-walk", {"command": "sleep 1.5", "timeout": 30}, None, None, context
    )

    assert result.is_error is False, result.text
    assert calls == []


def test_the_watchdog_arms_on_a_pad_naming_command_or_a_pad_cwd(tmp_path) -> None:
    """The other half of the gate: both reachable shapes arm it. A command that
    spells the pad (any accepted spelling) and a command whose cwd is inside the
    pad are the two ways relative writes reach the pad, and both must be watched.
    """
    from local_operator.tools import builtin as builtin_module

    pad = tmp_path / "pad"
    pad.mkdir()
    assert builtin_module._pad_watch_armed("true", str(tmp_path), pad) is False
    assert (
        builtin_module._pad_watch_armed(
            'echo x > "$LOCAL_OPERATOR_SCRATCHPAD/grow.dat"', str(tmp_path), pad
        )
        is True
    )
    assert builtin_module._pad_watch_armed("pwd", str(pad / "sub"), pad) is True


@pytest.mark.asyncio
async def test_an_unreadable_pad_disarms_the_watchdog_and_the_command_runs(
    tmp_path, monkeypatch
) -> None:
    """A start-walk failure is "unknown", never a tool failure: the watchdog is
    disarmed and the command runs normally. The second probe call is the
    post-hoc line's, which returns a normal reading.
    """
    from local_operator.tools import builtin as builtin_module

    context, _pad, tools = _scratchpad_context(tmp_path)
    calls: list[object] = []

    def _probe(*args, **kwargs):
        calls.append((args, kwargs))
        if len(calls) == 1:
            raise OSError("pad unreadable right now")
        return 0, False, False

    monkeypatch.setattr(builtin_module, "scratchpad_footprint", _probe)
    result = await tools["bash"].execute(
        "bash-pad-unreadable",
        {"command": 'echo ran "$LOCAL_OPERATOR_SCRATCHPAD"', "timeout": 30},
        None,
        None,
        context,
    )

    assert result.is_error is False, result.text
    assert "ran " in result.text
    assert len(calls) == 2, "spawn probe (raised) + post-hoc probe only"


@pytest.mark.asyncio
async def test_a_cwd_relative_command_gets_the_post_hoc_line(tmp_path, monkeypatch) -> None:
    """The widened mention gate: a command running INSIDE the pad can grow it
    through a relative path without naming it. It must still get the
    after-the-fact line when the result is over cap.
    """
    workspace = tmp_path / "ws"
    workspace.mkdir()
    pad = tmp_path / "pad"
    pad.mkdir()
    _pad_cap_config(tmp_path, monkeypatch, 1024)
    recorder = RecordingApproval(True)
    context = _RecordingContext(
        cwd=str(pad),
        session_id="scratchpad-cwd-posthoc",
        scratchpad_dir=str(pad),
        request_approval=recorder,
        recorder=recorder,
    )
    tools = {tool.name: tool for tool in create_tools(context)}

    result = await tools["bash"].execute(
        "bash-pad-cwd-posthoc",
        {"command": "head -c 4096 /dev/zero > grow.dat", "timeout": 30},
        None,
        None,
        context,
    )

    assert result.is_error is False, result.text
    assert (pad / "grow.dat").exists()
    assert "[scratch]" in result.text
    assert "over its" in result.text


@pytest.mark.asyncio
async def test_a_live_cap_change_applies_to_a_running_command(tmp_path, monkeypatch) -> None:
    """``session.scratchpad.max_bytes`` is LIVE: a command that started under a
    generous cap must be judged against the value in the config at the tick, not
    the one snapshotted at spawn. The config file is rewritten mid-run; the kill
    line and details must carry the new cap.
    """
    context, pad, tools = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True)
    _pad_cap_config(tmp_path, monkeypatch, 1_000_000)
    config_file = tmp_path / "cap-config" / "config.yml"

    task = asyncio.ensure_future(
        tools["bash"].execute(
            "bash-pad-live-cap",
            {
                "command": (
                    "i=0; while [ $i -lt 20 ]; do "
                    'head -c 1024 /dev/zero >> "$LOCAL_OPERATOR_SCRATCHPAD/grow.dat"; '
                    "i=$((i+1)); sleep 0.5; done; echo LOOP-DONE"
                ),
                "timeout": 30,
            },
            None,
            None,
            context,
        )
    )
    await asyncio.sleep(1.2)
    config_file.write_text(
        "values:\n  session:\n    scratchpad:\n      max_bytes: 1024\n", encoding="utf-8"
    )
    result = await task

    assert result.is_error is True
    assert "SCRATCHPAD CAP EXCEEDED" in result.text
    assert "LOOP-DONE" not in result.text
    assert result.details is not None
    assert result.details["scratchpad_cap_bytes"] == 1024


@pytest.mark.asyncio
async def test_a_cleanup_command_on_an_over_cap_pad_is_not_killed(tmp_path, monkeypatch) -> None:
    """The recovery path, in the counterexample shape: removing ONE entry while
    a smaller large entry remains leaves the cap-truncated walk reading a HIGHER
    lower bound than at spawn even though the pad shrank. An over-cap pad is
    disarmed at spawn, so the command sleeps past the first tick untouched and
    the remaining bytes stay put.
    """
    context, pad, tools = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True)
    (pad / "bulk-small.dat").write_bytes(b"x" * 4096)
    (pad / "bulk-large.dat").write_bytes(b"x" * 16384)
    # Cap under the large entry but over neither: the pad is over cap both at
    # spawn (small + large) and after the small one is removed (large alone).
    large_held = (pad / "bulk-large.dat").stat().st_blocks * 512
    cap = large_held - 1
    _pad_cap_config(tmp_path, monkeypatch, cap)

    result = await tools["bash"].execute(
        "bash-pad-cleanup",
        {
            "command": f'rm -f "{pad}/bulk-small.dat"; sleep 1.5; echo cleaned',
            "timeout": 30,
        },
        None,
        None,
        context,
    )

    assert result.is_error is False, result.text
    assert "cleaned" in result.text
    assert not (pad / "bulk-small.dat").exists()
    assert (pad / "bulk-large.dat").exists(), "the untouched entry must remain"
    from local_operator import scratchpad as scratchpad_module

    _held, still_over, _ = scratchpad_module.scratchpad_footprint(pad, cap)
    assert still_over is True, "the pad must remain over cap for the counterexample shape"


@pytest.mark.asyncio
async def test_an_over_cap_pad_disarms_the_watchdog_before_the_first_tick(
    tmp_path, monkeypatch
) -> None:
    """Start-over disarms: the spawn measurement is the ONLY live sample. The
    command names the pad and sleeps past a tick, so an armed watchdog would
    add a third probe call; the two recorded are the spawn walk and the
    post-hoc line every pad-naming result carries.
    """
    from local_operator.tools import builtin as builtin_module

    context, pad, tools = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True)
    calls: list[object] = []

    def _over_cap_probe(*args, **kwargs):
        calls.append((args, kwargs))
        return 4096, True, False

    monkeypatch.setattr(builtin_module, "scratchpad_footprint", _over_cap_probe)
    result = await tools["bash"].execute(
        "bash-pad-overcap-disarm",
        {
            "command": 'rm -f "$LOCAL_OPERATOR_SCRATCHPAD/none"; sleep 1.5; echo cleaned',
            "timeout": 30,
        },
        None,
        None,
        context,
    )

    assert result.is_error is False, result.text
    assert "SCRATCHPAD CAP EXCEEDED" not in result.text
    assert "cleaned" in result.text
    assert len(calls) == 2, f"expected spawn + post-hoc only, got {len(calls)} probes"


def test_a_browser_screenshot_destination_under_the_pad_is_checked(tmp_path, monkeypatch) -> None:
    """The screenshot path takes an ordinary filesystem path, so the pad policy
    must run on it explicitly — an absolute destination into ``scratchpad/``
    otherwise wrote a PNG the next ``write`` would have refused."""
    from local_operator.tools import builtin as builtin_module

    context, pad, _ = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True)
    (pad / "bulk.dat").write_bytes(b"x" * 4096)
    held = (pad / "bulk.dat").stat().st_blocks * 512
    _pad_cap_config(tmp_path, monkeypatch, held - 1)

    refused = builtin_module._pad_destination_refusal(
        "shot-under-pad", "browser", str(pad / "shot.png"), context, 16
    )
    assert refused is not None and refused.is_error is True
    assert "byte ceiling" in refused.text or "bytes, so this write" in refused.text

    outside = builtin_module._pad_destination_refusal(
        "shot-outside-pad", "browser", str(tmp_path / "shot.png"), context, 16
    )
    assert outside is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "created"),
    [
        ('cd "{pad}" && mkdir cddir', "cddir"),
        ('cd "{pad}" && cp bulk.dat copy.dat', "copy.dat"),
        ('cd "{pad}" && touch newfile.txt', "newfile.txt"),
        ('cd "$LOCAL_OPERATOR_SCRATCHPAD" && touch relvar.txt', "relvar.txt"),
    ],
)
async def test_a_cd_into_the_pad_does_not_hide_a_creating_command(
    tmp_path, monkeypatch, command, created
) -> None:
    """Review M1: ``cd "<pad>" && mkdir d`` was the ordinary idiom and the
    pre-execution gate judged only absolute targets, so it ran on an over-cap
    pad. The walk now carries a pad base and expands the two known spellings
    before it runs.
    """
    context, pad, _ = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True)
    (pad / "bulk.dat").write_bytes(b"x" * 4096)
    held = (pad / "bulk.dat").stat().st_blocks * 512
    _pad_cap_config(tmp_path, monkeypatch, held - 1)

    tools = {tool.name: tool for tool in create_tools(context)}
    result = await tools["bash"].execute(
        "bash-pad-cd-refused", {"command": command.format(pad=pad)}, None, None, context
    )

    assert result.is_error is True, result.text
    assert "Scratchpad over cap" in result.text
    assert not (pad / created).exists(), "the command must not have run"


@pytest.mark.asyncio
async def test_a_cd_shrink_and_no_growth_operations_still_run(tmp_path, monkeypatch) -> None:
    """The recovery path after ``cd``, plus the two no-growth exemptions from
    review m4: a rename wholly inside the pad and a ``mkdir -p`` whose target
    already exists add no bytes, so refusing them was a false positive.
    """
    context, pad, _ = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True)
    (pad / "bulk.dat").write_bytes(b"x" * 4096)
    held = (pad / "bulk.dat").stat().st_blocks * 512
    _pad_cap_config(tmp_path, monkeypatch, held - 1)
    build = pad / "build"
    build.mkdir()
    (build / "out.o").write_bytes(b"x" * 128)

    tools = {tool.name: tool for tool in create_tools(context)}

    def run(name: str, command: str):
        return tools["bash"].execute(name, {"command": command}, None, None, context)

    removed = await run("bash-pad-cd-rm", f'cd "{pad}" && rm -rf build')
    assert removed.is_error is False, removed.text
    assert not build.exists()

    renamed = await run("bash-pad-mv", f'mv "{pad}/bulk.dat" "{pad}/bulk2.dat"')
    assert renamed.is_error is False, renamed.text
    assert (pad / "bulk2.dat").exists() and not (pad / "bulk.dat").exists()

    noop_pad = await run("bash-pad-mkdir-self", f'mkdir -p "{pad}"')
    assert noop_pad.is_error is False, noop_pad.text

    (pad / "build").mkdir()
    noop_child = await run("bash-pad-mkdir-existing", f'mkdir -p "{pad}/build"')
    assert noop_child.is_error is False, noop_child.text

    (pad / "notes.md").write_text("keep\n")
    touched = await run("bash-pad-touch-existing", f'touch "{pad}/notes.md"')
    assert touched.is_error is False, touched.text  # Minor 2: an existing FILE adds no bytes


@pytest.mark.asyncio
async def test_the_post_hoc_shape_audit_still_names_a_build_tree_the_precheck_exempts(
    tmp_path, monkeypatch
) -> None:
    """R2-1: the no-growth exemptions are PRECHECK-ONLY. ``mkdir -p`` of an
    existing build tree adds no bytes, so the precheck lets it run — but the
    tree is still there, and the post-hoc audit must keep naming it."""
    context, pad, _ = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True)
    (pad / "build" / "sub").mkdir(parents=True)

    tools = {tool.name: tool for tool in create_tools(context)}
    result = await tools["bash"].execute(
        "bash-pad-shape-after-exempt",
        {"command": 'mkdir -p "$LOCAL_OPERATOR_SCRATCHPAD/build/sub"'},
        None,
        None,
        context,
    )

    assert result.is_error is False, result.text
    assert "'build' is a build or dependency directory" in result.text


@pytest.mark.asyncio
async def test_no_growth_forms_are_allowed_on_a_pad_under_cap(tmp_path) -> None:
    """The same exemptions on the ordinary side, so they are not accidentally
    tied to the over-cap branch: touch an existing file, mkdir the pad itself
    and rename a file, all on a healthy pad."""
    context, pad, _ = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True)
    (pad / "notes.md").write_text("keep\n")
    (pad / "build").mkdir()

    tools = {tool.name: tool for tool in create_tools(context)}

    def run(name: str, command: str):
        return tools["bash"].execute(name, {"command": command}, None, None, context)

    touched = await run("bash-pad-touch", f'touch "{pad}/notes.md"')
    assert touched.is_error is False, touched.text

    mkdir_self = await run("bash-pad-mkdir-self", f'mkdir -p "{pad}"')
    assert mkdir_self.is_error is False, mkdir_self.text

    renamed = await run("bash-pad-rename", f'mv "{pad}/notes.md" "{pad}/notes2.md"')
    assert renamed.is_error is False, renamed.text
    assert (pad / "notes2.md").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "needle"),
    [
        (
            'cd "$LOCAL_OPERATOR_SCRATCHPAD" && mv a.dat b.tar.gz',
            "'.tar.gz' is a compiled, archived or model artefact",
        ),
        (
            'cd "$LOCAL_OPERATOR_SCRATCHPAD" && mv notes.md build/notes.md',
            "'build' is a build or dependency directory",
        ),
    ],
)
async def test_an_in_pad_rename_still_reports_the_refused_shape_post_hoc(
    tmp_path, command, needle
) -> None:
    """R3-1: the rename exemption belongs to the PRECHECK only. The post-hoc
    audit must still see where an in-pad rename PUT the name, or a rename is a
    free way to leave a build tree/archive in the pad with no line."""
    context, pad, _ = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True)
    (pad / "a.dat").write_bytes(b"x")
    (pad / "notes.md").write_text("keep\n")
    (pad / "build").mkdir()

    tools = {tool.name: tool for tool in create_tools(context)}
    result = await tools["bash"].execute(
        "bash-pad-rename-shape", {"command": command}, None, None, context
    )

    assert result.is_error is False, result.text
    assert "[scratch]" in result.text and needle in result.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "needle", "created"),
    [
        (
            'cd "$LOCAL_OPERATOR_SCRATCHPAD" && mv a.dat b.tar.gz',
            "'.tar.gz' is a compiled, archived or model artefact",
            "b.tar.gz",
        ),
        (
            'cd "$LOCAL_OPERATOR_SCRATCHPAD" && mv notes.md build/notes.md',
            "'build' is a build or dependency directory",
            "build/notes.md",
        ),
    ],
)
async def test_an_in_pad_rename_on_an_over_cap_pad_runs_and_still_reports(
    tmp_path, monkeypatch, command, needle, created
) -> None:
    """The precheck exempts the rename (it adds no bytes); the command therefore
    runs, and the post-hoc line must still name the refused shape it left."""
    context, pad, _ = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True)
    (pad / "a.dat").write_bytes(b"x" * 4096)
    (pad / "notes.md").write_text("keep\n")
    (pad / "build").mkdir()
    held = sum(
        entry.lstat().st_blocks * 512
        for entry in pad.rglob("*")
        if not entry.is_dir() and not entry.is_symlink()
    )
    _pad_cap_config(tmp_path, monkeypatch, max(1024, held - 1))

    tools = {tool.name: tool for tool in create_tools(context)}
    result = await tools["bash"].execute(
        "bash-pad-rename-over-cap", {"command": command}, None, None, context
    )

    assert result.is_error is False, result.text
    assert needle in result.text
    assert (pad / created).exists(), "the rename itself is a no-growth command"


@pytest.mark.asyncio
async def test_touch_through_an_in_pad_symlink_is_refused(tmp_path, monkeypatch) -> None:
    """R3-2: the symlink guard must run BEFORE ``_pad_target`` resolves the
    link, or it is dead and ``touch`` through it is exempted as a no-op."""
    context, pad, _ = _scratchpad_context(tmp_path)
    pad.mkdir(parents=True)
    (pad / "real.md").write_bytes(b"x" * 4096)
    (pad / "link.md").symlink_to("real.md")
    held = (pad / "real.md").stat().st_blocks * 512
    _pad_cap_config(tmp_path, monkeypatch, max(1024, held - 1))

    tools = {tool.name: tool for tool in create_tools(context)}
    result = await tools["bash"].execute(
        "bash-pad-touch-link",
        {"command": 'touch "$LOCAL_OPERATOR_SCRATCHPAD/link.md"'},
        None,
        None,
        context,
    )

    assert result.is_error is True, result.text
    assert "Scratchpad over cap" in result.text


# ---------------------------------------------------------------------------
# grep: long lines, skipped-file disclosure, max_filesize_mb (scout friction)
# ---------------------------------------------------------------------------
#
# The scout subagent greping Claude.app's Resources hit three tool failures in
# one session: (1) a minified one-line bundle crashed the ripgrep engine with
# ``LimitOverrunError`` (asyncio's 64 KiB StreamReader default) so the whole call
# died as "failed unexpectedly"; (2) ``No matches (28 file(s) skipped over the
# 1MB cap)`` read as a negative answer though 28 files were never read; (3) glob
# refused an absolute path. These pin the fixes, under BOTH engines where the
# behaviour is shared.

_MINIFIED_LINE_BYTES = 200_000  # > 64 KiB (the StreamReader default that crashed)


def _write_minified(path: Path, needle: str = "cache_control") -> None:
    path.write_text("var a=1;" + "x" * 100_000 + needle + "y" * 100_000 + "\n")


def _grep_body(result: ToolResult) -> str:
    """The result minus its header line. The header echoes the pattern
    (``1 match(es) for 'NEEDLE'``), so a needle assertion on the WHOLE text passes
    even when the clipped window lost the match (review round 1, R4)."""
    return result.text.split("\n", 1)[1] if "\n" in result.text else ""


async def _grep_on_engine(tools, context, monkeypatch, engine: str, args: dict[str, Any]):
    """Run grep pinned to ``engine`` ('rg' skips when ripgrep is absent)."""
    if engine == "rg":
        monkeypatch.delenv("LOCAL_OPERATOR_GREP_ENGINE", raising=False)
        if not builtin._use_ripgrep():
            pytest.skip("ripgrep not on PATH")
    else:
        monkeypatch.setenv("LOCAL_OPERATOR_GREP_ENGINE", "python")
    return await _call(tools, "grep", args, context)


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["rg", "python"])
async def test_grep_survives_and_clips_a_line_over_the_pipe_limit(
    tools, context, tmp_path, monkeypatch, engine
) -> None:
    """A >64 KiB single line neither crashes the call nor floods the result, and
    the clipped window still CONTAINS the match (a head-only preview would show
    the first N bytes of the minified line and usually miss it)."""
    _write_minified(tmp_path / "min.js")
    result = await _grep_on_engine(
        tools, context, monkeypatch, engine, {"pattern": "cache_control"}
    )

    assert result.is_error is False, result.text
    assert "failed unexpectedly" not in result.text
    body = _grep_body(result)
    assert "min.js:1:" in body
    assert "cache_control" in body, "the clipped window lost the match"
    # Bounded: nowhere near the 200 KB line (window + spill footer + header).
    assert len(result.text) < 3_000, len(result.text)
    # And it says how much it dropped, so the model knows the line continues.
    assert "chars]" in result.text and "[\u2026" in result.text


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["rg", "python"])
async def test_grep_clips_a_multibyte_line_around_the_match(
    tools, context, tmp_path, monkeypatch, engine
) -> None:
    """rg's column is a BYTE offset and the window is cut in characters: a line of
    multi-byte text before the match must still land the match in the window."""
    (tmp_path / "u.txt").write_text("é" * 5_000 + "NEEDLE" + "é" * 5_000 + "\n")
    result = await _grep_on_engine(tools, context, monkeypatch, engine, {"pattern": "NEEDLE"})
    assert result.is_error is False, result.text
    assert "NEEDLE" in _grep_body(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["rg", "python"])
@pytest.mark.parametrize("junk", [b"\xe9", b"\xc3\x28", b"\x80"], ids=["latin1", "bad-seq", "cont"])
async def test_grep_clips_around_the_match_after_invalid_utf8(
    tools, context, tmp_path, monkeypatch, engine, junk
) -> None:
    """rg's byte column must become a character offset from the RAW byte prefix:
    re-encoding the replaced text turned each invalid byte into three and put the
    window ~3x short of the match (review R3, QA Q1). Valid UTF-8 never showed it."""
    (tmp_path / "lat.js").write_bytes(junk * 3_000 + b" NEEDLE_XYZ " + junk * 3_000 + b"\n")
    result = await _grep_on_engine(tools, context, monkeypatch, engine, {"pattern": "NEEDLE_XYZ"})
    assert result.is_error is False, result.text
    body = _grep_body(result)
    assert body.startswith("lat.js:1:[\u2026"), body[:80]
    assert "NEEDLE_XYZ" in body, "the clipped window lost the match"


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["rg", "python"])
@pytest.mark.parametrize("context_lines", [0, 1])
async def test_grep_elision_range_points_at_the_hidden_matches_in_the_spill(
    tools, context, tmp_path, monkeypatch, engine, context_lines
) -> None:
    """The footer's ``range=`` is followed verbatim and must return exactly the
    matches the body elided (QA Q7 on #2982). The body carries ``--`` separators
    and context rows the one-match-per-line spill does not, so a span counted on
    the body returned the wrong matches — or, with context, nothing at all."""
    (tmp_path / "many").mkdir()
    for i in range(18):
        (tmp_path / "many" / f"f{i:02d}.txt").write_text(
            f"pre\nHIT_QA_{i:02d} " + "z" * 600 + "\npost\n"
        )
    args: dict[str, Any] = {"pattern": "HIT_QA", "path": "many"}
    if context_lines:
        args["context_lines"] = context_lines
    result = await _grep_on_engine(tools, context, monkeypatch, engine, args)

    shown = set(re.findall(r"HIT_QA_(\d\d)", result.text))
    hidden = {f"{i:02d}" for i in range(18)} - shown
    assert hidden, "the fixture must overflow the budget for this test to mean anything"
    hint = re.search(r'read\(path="(spill://[^"]+)", range="(\d+-\d+)"\)', result.text)
    assert hint, result.text[-600:]
    assert "body lines elided — their matches are lines " + hint.group(2) in result.text
    page = await _call(tools, "read", {"path": hint.group(1), "range": hint.group(2)}, context)
    assert set(re.findall(r"HIT_QA_(\d\d)", page.text)) == hidden, page.text[:400]


async def _follow_grep_footer(tools, context, result) -> tuple[str, ToolResult]:
    """Run the footer's printed ``read`` call verbatim; returns ``(range, page)``."""
    hint = re.search(r'read\(path="(spill://[^"]+)", range="(\d+-\d+)"\)', result.text)
    assert hint, result.text[-600:]
    page = await _call(tools, "read", {"path": hint.group(1), "range": hint.group(2)}, context)
    assert page.is_error is False, page.text
    return hint.group(2), page


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["rg", "python"])
@pytest.mark.parametrize(("skip", "context_lines"), [(10, 0), (50, 0), (10, 2)])
async def test_grep_a_page_past_the_end_is_a_clean_empty_result(
    tools, context, tmp_path, monkeypatch, engine, skip, context_lines
) -> None:
    """``skip`` at or past the match count is a page a model reaches by obeying
    the previous page's own ``use skip=N`` — it must answer ``0 match(es)``, not
    crash. The empty body has no match row to map the spill pointer onto, and
    that IndexError'd in ``_grep_spill_remap`` (QA Q1 on #2997)."""
    (tmp_path / "t.txt").write_text("".join(f"NEEDLE row {i}\nfiller\n" for i in range(10)))
    args = {"pattern": "NEEDLE", "skip": skip, "context_lines": context_lines}
    result = await _grep_on_engine(tools, context, monkeypatch, engine, args)

    assert result.is_error is False, result.text
    assert result.text.startswith("0 match(es) for 'NEEDLE' of 10 "), result.text
    # Every stored match is one this page did not show; the pointer serves them.
    span, page = await _follow_grep_footer(tools, context, result)
    assert span == "1-10"
    assert len(re.findall(r"NEEDLE row \d", page.text)) == 10, page.text


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["rg", "python"])
@pytest.mark.parametrize("context_lines", [0, 1])
async def test_grep_the_last_page_points_back_at_the_skipped_matches(
    tools, context, tmp_path, monkeypatch, engine, context_lines
) -> None:
    """On the final page nothing follows it, so ``shown + 1`` printed
    ``range="252-251"``, which ``read`` rejects (QA Q2 on #2997). What the page
    hides is the matches before it; the printed range must be followable and
    return only those."""
    (tmp_path / "t.txt").write_text("".join(f"N{i:03d}\nfiller\n" for i in range(251)))
    args = {"pattern": "^N", "skip": 200, "context_lines": context_lines}
    result = await _grep_on_engine(tools, context, monkeypatch, engine, args)

    assert result.is_error is False, result.text
    assert result.text.startswith("51 match(es) for '^N' of 251 "), result.text
    shown = set(re.findall(r":N(\d{3})", _grep_body(result).split("\n[Full output", 1)[0]))
    assert shown == {f"{i:03d}" for i in range(200, 251)}
    span, page = await _follow_grep_footer(tools, context, result)
    assert span == "1-200", span
    assert set(re.findall(r":N(\d{3})", page.text)) == {f"{i:03d}" for i in range(200)}


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["rg", "python"])
async def test_grep_a_line_separator_in_match_text_keeps_one_spill_line_per_match(
    tools, context, tmp_path, monkeypatch, engine
) -> None:
    """rg splits lines only on ``\\n``, so its text could carry ``\\r``, form
    feed, U+2028 … — and the spill store counts lines with ``splitlines``, so one
    record became 2+ spill lines and the elision pointer drifted onto shown and
    missed hidden matches (review R1 on #2997). A CR-rewritten progress log is
    the realistic case. The Python engine splits with ``splitlines`` already, so
    it is the parity control."""
    seps = ["\r", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"]
    rows = [f"step {i}{seps[i % len(seps)]}HIT_{i:02d} " + "q" * 600 for i in range(18)]
    (tmp_path / "build.log").write_text("\n".join(rows) + "\n", newline="")
    result = await _grep_on_engine(tools, context, monkeypatch, engine, {"pattern": "HIT_"})

    body = _grep_body(result).split("\n[Full output", 1)[0]
    shown = set(re.findall(r"HIT_(\d\d)", body))
    hidden = {f"{i:02d}" for i in range(18)} - shown
    assert hidden, "the fixture must overflow the budget for this test to mean anything"
    _span, page = await _follow_grep_footer(tools, context, result)
    assert set(re.findall(r"HIT_(\d\d)", page.text)) == hidden, page.text[:600]
    # One body row per match: no raw separator survives into the rendered text.
    assert not any(sep in body for sep in seps), repr(body[:300])


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["rg", "python"])
async def test_grep_a_context_only_gap_does_not_claim_a_hidden_match(
    tools, context, tmp_path, monkeypatch, engine
) -> None:
    """When the elided body span holds only context rows, the pointer collapses
    onto the nearest match — which the body already shows here. The marker must
    say no match was hidden rather than "their matches are lines k-k" (review R3
    on #2997), and the printed range must still resolve."""
    rows = ["HIT_FIRST"] + [f"ctx {i} " + "c" * 480 for i in range(20)] + ["HIT_LAST"]
    (tmp_path / "t.txt").write_text("\n".join(rows) + "\n")
    args = {"pattern": "HIT_", "context_lines": 10}
    result = await _grep_on_engine(tools, context, monkeypatch, engine, args)

    body = _grep_body(result)
    assert "t.txt:1:HIT_FIRST" in body and "t.txt:22:HIT_LAST" in body, body[-800:]
    assert "body lines elided — context rows only, no match hidden; the nearest match is " in body
    assert "their matches are" not in body
    span, page = await _follow_grep_footer(tools, context, result)
    assert "HIT_" in page.text, page.text


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["rg", "python"])
async def test_grep_context_survives_a_path_with_a_dash_digits_dash_segment(
    tools, context, tmp_path, monkeypatch, engine
) -> None:
    """``dash-3-dir/a.txt-1-before`` is ambiguous in rg's default context grammar;
    the old parse split inside the path and dropped the row, so rg showed no
    context where the Python engine did. ``--null`` ends the path at a NUL."""
    (tmp_path / "dash-3-dir").mkdir()
    (tmp_path / "dash-3-dir" / "a.txt").write_text("before\nNEEDLE here\nafter\n")
    result = await _grep_on_engine(
        tools, context, monkeypatch, engine, {"pattern": "NEEDLE", "context_lines": 1}
    )
    assert "dash-3-dir/a.txt:1-before" in result.text, result.text
    assert "dash-3-dir/a.txt:2:NEEDLE here" in result.text, result.text
    assert "dash-3-dir/a.txt:3-after" in result.text, result.text


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["rg", "python"])
async def test_grep_short_lines_are_untouched_by_clipping(
    tools, context, tmp_path, monkeypatch, engine
) -> None:
    (tmp_path / "s.txt").write_text("a" * 400 + "needle\n")  # 406 chars: under the clip
    result = await _grep_on_engine(tools, context, monkeypatch, engine, {"pattern": "needle"})
    assert f"s.txt:1:{'a' * 400}needle" in result.text
    assert "chars]" not in result.text


def test_clip_grep_line_keeps_the_hit_whatever_its_offset() -> None:
    line = "p" * 3_000 + "HIT" + "q" * 3_000
    clipped = builtin._clip_grep_line(line, 3_000)
    assert "HIT" in clipped
    assert clipped.startswith("[\u2026") and clipped.endswith("chars\u2026]")
    # A hit at the very start has nothing to drop before it.
    assert not builtin._clip_grep_line("HIT" + "q" * 3_000, 0).startswith("[")
    assert builtin._clip_grep_line("short", 0) == "short"


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["rg", "python"])
async def test_grep_names_the_skipped_files_and_calls_a_no_match_inconclusive(
    tools, context, tmp_path, monkeypatch, engine
) -> None:
    (tmp_path / "small.txt").write_text("nothing here\n")
    (tmp_path / "bundle.js").write_text("z" * (2 * 1024 * 1024) + "\n")
    (tmp_path / "huge.js").write_text("z" * (3 * 1024 * 1024) + "\n")
    result = await _grep_on_engine(tools, context, monkeypatch, engine, {"pattern": "absent"})

    assert result.is_error is False
    assert "INCONCLUSIVE" in result.text
    assert "2 file(s) skipped over the 1MB cap" in result.text
    # Largest first, with sizes, and the parameter that reaches them.
    assert result.text.index("huge.js") < result.text.index("bundle.js")
    assert "huge.js (3.0MB)" in result.text
    # 3 MiB + the newline is just over 3 MB, so the suggested cap rounds UP to 4:
    # a suggestion of 3 would still skip the file it names.
    assert "max_filesize_mb=4" in result.text
    # Not marked ``useless``: the unread-file list is worth keeping through compaction.
    assert result.useless is False


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["rg", "python"])
async def test_grep_max_filesize_mb_searches_the_big_file_and_drops_the_caveat(
    tools, context, tmp_path, monkeypatch, engine
) -> None:
    big = tmp_path / "bundle.js"
    big.write_text("z" * (2 * 1024 * 1024) + "TOKEN" + "z" * 1000 + "\n")
    default = await _grep_on_engine(tools, context, monkeypatch, engine, {"pattern": "TOKEN"})
    assert "INCONCLUSIVE" in default.text and "bundle.js" in default.text

    raised = await _grep_on_engine(
        tools, context, monkeypatch, engine, {"pattern": "TOKEN", "max_filesize_mb": 4}
    )
    assert raised.is_error is False, raised.text
    assert "bundle.js:1:" in raised.text and "TOKEN" in raised.text
    assert "skipped" not in raised.text and "INCONCLUSIVE" not in raised.text


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["rg", "python"])
async def test_grep_skipped_list_is_bounded_but_the_count_is_complete(
    tools, context, tmp_path, monkeypatch, engine
) -> None:
    total = builtin.GREP_SKIPPED_LIST_LIMIT + 4
    for i in range(total):
        (tmp_path / f"f{i:02d}.js").write_bytes(b"z" * (1024 * 1024 + 1 + i))
    result = await _grep_on_engine(tools, context, monkeypatch, engine, {"pattern": "absent"})
    assert f"{total} file(s) skipped" in result.text
    assert "and 4 more" in result.text
    # The largest file is f<total-1>; the smallest four are the ones left unnamed.
    assert f"f{total - 1:02d}.js" in result.text and "f00.js" not in result.text


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["rg", "python"])
async def test_grep_does_not_name_a_big_file_its_own_include_filter_excluded(
    tools, context, tmp_path, monkeypatch, engine
) -> None:
    (tmp_path / "a.py").write_text("needle\n")
    (tmp_path / "huge.json").write_text("z" * (2 * 1024 * 1024))
    result = await _grep_on_engine(
        tools, context, monkeypatch, engine, {"pattern": "needle", "include": "*.py"}
    )
    assert "a.py:1:needle" in result.text
    assert "huge.json" not in result.text and "skipped" not in result.text


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["rg", "python"])
async def test_grep_a_named_oversized_file_is_disclosed_too(
    tools, context, tmp_path, monkeypatch, engine
) -> None:
    """Grepping ONE file over the cap used to fall back to the Python engine and
    skip it with a count of 1 and no name; it is the same inconclusive answer."""
    big = tmp_path / "big.js"
    big.write_text("z" * (2 * 1024 * 1024))
    result = await _grep_on_engine(
        tools, context, monkeypatch, engine, {"pattern": "absent", "path": "big.js"}
    )
    assert "INCONCLUSIVE" in result.text and "big.js (2.0MB)" in result.text


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["rg", "python"])
async def test_grep_a_just_over_cap_file_does_not_read_as_the_cap(
    tools, context, tmp_path, monkeypatch, engine
) -> None:
    """1,048,577 B rendered as "1.0MB" beside "skipped over the 1MB cap" (QA Q5)."""
    (tmp_path / "just_over.js").write_bytes(b"z" * (1024 * 1024 + 1))
    result = await _grep_on_engine(tools, context, monkeypatch, engine, {"pattern": "absent"})
    assert "just_over.js (1,048,577 B)" in result.text
    assert "1.0MB)" not in result.text


@pytest.mark.asyncio
async def test_grep_rejects_a_max_filesize_above_the_ceiling(tools, context) -> None:
    result = await _call(tools, "grep", {"pattern": "x", "max_filesize_mb": 65}, context)
    assert result.is_error is True


@pytest.mark.asyncio
async def test_grep_survives_a_transcoded_line_longer_than_its_file(
    tools, context, tmp_path, monkeypatch
) -> None:
    """rg transcodes a BOM'd UTF-16 file to UTF-8, so a ~1 MB file of CJK text
    prints a ~1.5 MB line: a pipe limit sized from ``max_filesize`` overran and
    the whole call died with ``LimitOverrunError`` (review R2). The file is UTF-16
    on purpose and UNDER the default cap, which is what made the old bound false."""
    blob = ("\u4e2d" * 520_000 + "NEEDLE" + "\n").encode("utf-16-le")
    target = tmp_path / "Localizable.strings"
    target.write_bytes(b"\xff\xfe" + blob)
    assert target.stat().st_size < builtin.GREP_FILE_LIMIT_BYTES
    result = await _grep_on_engine(tools, context, monkeypatch, "rg", {"pattern": "NEEDLE"})
    assert result.is_error is False, result.text
    assert "failed unexpectedly" not in result.text
    body = _grep_body(result)
    assert body.startswith("Localizable.strings:1:[\u2026"), body[:80]
    assert "NEEDLE" in body


class _FakeStream:
    """A StreamReader stand-in that hands out fixed chunks, then EOF."""

    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = list(chunks)

    async def read(self, _n: int) -> bytes:
        return self._chunks.pop(0) if self._chunks else b""


@pytest.mark.asyncio
async def test_rg_line_reader_cuts_and_counts_instead_of_raising() -> None:
    """The reader behind the crash fix: a line longer than its cap keeps the head,
    counts what it dropped, and the NEXT line is intact — no length can raise,
    whatever the chunk boundaries (the newline lands mid-chunk here)."""
    reader = builtin._RgLineReader(
        _FakeStream([b"a" * 7, b"aaa\nshort\n", b"tail-without-newline"]),  # type: ignore[arg-type]
        cap=4,
    )
    assert await reader.readline() == (b"aaaa", 6)
    assert await reader.readline() == (b"shor", 1)
    assert await reader.readline() == (b"tail", 16)
    assert await reader.readline() is None


def test_rg_match_text_owns_up_to_a_match_past_the_cut() -> None:
    """A line over the reader cap whose match sits in the dropped tail says so,
    rather than showing a window that does not contain the hit."""
    text = builtin._rg_match_text(b"x" * 600, col=9_000, dropped=10_000, cap=600)
    assert "10000 more bytes not read" in text and "match is past the cut" in text


# ---------------------------------------------------------------------------
# glob: `path` and absolute patterns
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_glob_path_lists_an_absolute_directory_outside_the_workspace(tmp_path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "app" / "Resources"
    (outside / "sub").mkdir(parents=True)
    (outside / "a.js").write_text("x")
    (outside / "sub" / "b.js").write_text("x")
    (outside / "c.txt").write_text("x")

    approved = _context_with_approval(workspace, approve=True)
    tools = {t.name: t for t in create_tools(approved)}
    result = await tools["glob"].execute(
        "c", {"pattern": "**/*.js", "path": str(outside)}, None, None, approved
    )
    assert result.is_error is False, result.text
    # Relative to the base, with the base named so the reader can rebuild a path.
    assert "a.js" in result.text and "sub/b.js" in result.text and "c.txt" not in result.text
    assert str(outside.resolve()) in result.text
    # Outside the workspace: the same escalation grep takes.
    tier, description = approved.recorder.requests[0]
    assert tier == "read" and description.startswith("[outside workspace] glob:")

    denied = _context_with_approval(workspace, approve=False)
    tools = {t.name: t for t in create_tools(denied)}
    blocked = await tools["glob"].execute(
        "c", {"pattern": "*.js", "path": str(outside)}, None, None, denied
    )
    assert blocked.is_error is True and "declined" in blocked.text


@pytest.mark.asyncio
async def test_glob_path_inside_the_workspace_never_prompts(tmp_path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "m.py").write_text("x")
    context = _context_with_approval(tmp_path, approve=True)
    tools = {t.name: t for t in create_tools(context)}
    result = await tools["glob"].execute(
        "c", {"pattern": "*.py", "path": "src"}, None, None, context
    )
    assert result.is_error is False and "m.py" in result.text
    assert context.recorder.requests == []


@pytest.mark.asyncio
async def test_glob_absolute_pattern_splits_at_its_static_prefix(tmp_path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "res"
    (outside / "assets").mkdir(parents=True)
    (outside / "assets" / "one.js").write_text("x")
    (outside / "assets" / "two.css").write_text("x")
    context = _context_with_approval(workspace, approve=True)
    tools = {t.name: t for t in create_tools(context)}

    result = await tools["glob"].execute(
        "c", {"pattern": f"{outside}/assets/*.js"}, None, None, context
    )
    assert result.is_error is False, result.text
    assert "one.js" in result.text and "two.css" not in result.text

    # A wildcard-free absolute pattern names one entry: its parent is the base.
    exact = await tools["glob"].execute(
        "c", {"pattern": f"{outside}/assets/two.css"}, None, None, context
    )
    assert exact.is_error is False and "two.css" in exact.text


def test_split_absolute_glob_splits_on_component_boundaries() -> None:
    assert builtin._split_absolute_glob("/a/b/*.js") == ("/a/b", "*.js")
    assert builtin._split_absolute_glob("/a/b*/c") == ("/a", "b*/c")
    assert builtin._split_absolute_glob("/a/**/x.js") == ("/a", "**/x.js")
    assert builtin._split_absolute_glob("/a/b/c.txt") == ("/a/b", "c.txt")
    assert builtin._split_absolute_glob("/*") == ("/", "*")


@pytest.mark.asyncio
async def test_glob_path_errors_are_clean(tools, context, tmp_path) -> None:
    (tmp_path / "f.txt").write_text("x")
    missing = await _call(tools, "glob", {"pattern": "*", "path": "nope"}, context)
    assert missing.is_error is True and "does not exist" in missing.text
    a_file = await _call(tools, "glob", {"pattern": "*", "path": "f.txt"}, context)
    assert a_file.is_error is True and "must be a directory" in a_file.text
    both = await _call(tools, "glob", {"pattern": f"{tmp_path}/*", "path": str(tmp_path)}, context)
    assert both.is_error is True and "not both" in both.text
    # '..' in the PATTERN stays refused even with a legitimate explicit base.
    escape = await _call(tools, "glob", {"pattern": "../*", "path": str(tmp_path)}, context)
    assert escape.is_error is True and "relative" in escape.text.lower()
    # A scheme in either argument is still refused, never walked as a relative path.
    scheme = await _call(tools, "glob", {"pattern": "scratchpad://*.md"}, context)
    assert scheme.is_error is True
    # ...including in ``path``, which used to resolve to ``<cwd>/spill:/abc`` and
    # answer "Path does not exist" (QA round 1, Q3).
    for url in ("spill://abc", "scratchpad://notes"):
        in_path = await _call(tools, "glob", {"pattern": "*", "path": url}, context)
        assert in_path.is_error is True
        assert "is a URL" in in_path.text and "does not exist" not in in_path.text
    assert not list(tmp_path.glob("*:"))


@pytest.mark.asyncio
async def test_glob_absolute_skill_md_is_still_redirected(tools, context) -> None:
    """The virtual-resource hint survives absolute patterns now being served: a
    SKILL.md search is the filesystem scan skill:// exists to replace."""
    result = await _call(tools, "glob", {"pattern": "/Users/x/**/some-skill/SKILL.md"}, context)
    assert result.is_error is True
    assert "`skill://some-skill`" in result.text


@pytest.mark.asyncio
@pytest.mark.usefixtures("python_engine")
async def test_grep_with_every_match_on_screen_writes_no_spill_footer(
    tools, context, tmp_path
) -> None:
    """Two matches in two files render with a ``--`` separator, which made the body
    differ from the match-only spill, so a spill was written and its footer named
    the impossible range ``4-2``. Everything fits, so nothing is spilled."""
    (tmp_path / "a.txt").write_text("needle one\n")
    (tmp_path / "b.txt").write_text("needle two\n")
    result = await _call(tools, "grep", {"pattern": "needle"}, context)
    assert "a.txt:1:needle one" in result.text and "b.txt:1:needle two" in result.text
    assert "SAVED at" not in result.text and "range=" not in result.text
    assert not (result.details or {}).get("spill")


@pytest.mark.asyncio
async def test_bash_foreground_auto_backgrounds_after_threshold(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A long foreground bash command auto-detaches to a background job past
    ``BASH_AUTO_BACKGROUND_SECONDS`` and still finishes cleanly."""
    from local_operator.harness.jobs import AsyncJobManager

    assert builtin.BASH_AUTO_BACKGROUND_SECONDS == 90.0
    monkeypatch.setattr(builtin, "BASH_AUTO_BACKGROUND_SECONDS", 0.2)
    delivered: list[tuple[str, str]] = []
    manager = AsyncJobManager(on_job_complete=lambda jid, text, _job: delivered.append((jid, text)))
    ctx = ToolContext(cwd=str(tmp_path), session_id="autobg", jobs=manager)
    tool = builtin.build_bash_tool()
    loop = asyncio.get_running_loop()
    started = loop.time()
    result = await tool.execute(  # type: ignore[operator]
        "c-autobg",
        {"command": "echo boot; sleep 0.6; echo finished"},
        None,
        None,
        ctx,
    )
    elapsed = loop.time() - started
    assert result.is_error is False
    assert elapsed < 3.0, f"auto-background bash blocked for {elapsed:.1f}s"
    details = result.details or {}
    assert details.get("backgrounded") is True
    job_id = str(details["job_id"])
    assert "moved to background" in result.text

    # Wait for the detached job to complete and auto-deliver its full output.
    deadline = loop.time() + 10.0
    record = manager.get(job_id)
    while loop.time() < deadline and (record is None or record.status == "running"):
        await asyncio.sleep(0.05)
        record = manager.get(job_id)
    assert record is not None and record.status == "completed"
    assert any(jid == job_id and "finished" in text for jid, text in delivered), delivered
    await manager.dispose()


@pytest.mark.asyncio
async def test_bash_auto_background_disabled_when_zero_or_monitor_check(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Setting ``bash.auto_background_seconds`` to 0 or running a monitor check
    keeps foreground commands attached until completion."""
    from local_operator.harness.jobs import AsyncJobManager

    monkeypatch.setattr(builtin, "BASH_AUTO_BACKGROUND_SECONDS", 0.0)
    manager = AsyncJobManager()
    ctx = ToolContext(cwd=str(tmp_path), session_id="autobg-off", jobs=manager)
    tool = builtin.build_bash_tool()
    res = await tool.execute(  # type: ignore[operator]
        "c-off",
        {"command": "sleep 0.3; echo done"},
        None,
        None,
        ctx,
    )
    assert res.is_error is False
    assert not (res.details or {}).get("backgrounded")
    assert "done" in res.text

    monkeypatch.setattr(builtin, "BASH_AUTO_BACKGROUND_SECONDS", 0.1)
    mon_ctx = ToolContext(
        cwd=str(tmp_path), session_id="autobg-mon", jobs=manager, monitor_check=True
    )
    res_mon = await tool.execute(  # type: ignore[operator]
        "c-mon",
        {"command": "sleep 0.3; echo monitored"},
        None,
        None,
        mon_ctx,
    )
    assert res_mon.is_error is False
    assert not (res_mon.details or {}).get("backgrounded")
    assert "monitored" in res_mon.text
    await manager.dispose()


@pytest.mark.asyncio
async def test_bash_auto_background_explicit_timeout_reports_caller_timeout(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-M4 + R1-m3: an explicit caller timeout that auto-backgrounds reports
    the exact caller timeout (not the remaining fraction) and formats sub-second
    auto-background thresholds cleanly with ``:g``."""
    from local_operator.harness.jobs import AsyncJobManager

    monkeypatch.setattr(builtin, "BASH_AUTO_BACKGROUND_SECONDS", 0.2)
    delivered: list[tuple[str, str]] = []
    manager = AsyncJobManager(on_job_complete=lambda jid, text, _job: delivered.append((jid, text)))
    ctx = ToolContext(cwd=str(tmp_path), session_id="autobg-timeout", jobs=manager)
    tool = builtin.build_bash_tool()
    result = await tool.execute(  # type: ignore[operator]
        "c-autobg-to",
        {"command": "sleep 5", "timeout": 0.6},
        None,
        None,
        ctx,
    )
    assert result.is_error is False
    details = result.details or {}
    assert details.get("backgrounded") is True
    assert "still running after 0.2s;" in result.text
    job_id = str(details["job_id"])

    loop = asyncio.get_running_loop()
    deadline = loop.time() + 10.0
    record = manager.get(job_id)
    while loop.time() < deadline and (record is None or record.status == "running"):
        await asyncio.sleep(0.05)
        record = manager.get(job_id)
    assert record is not None and record.status == "completed"
    assert any(
        jid == job_id and "TIMEOUT after 0.6s (process killed)" in text for jid, text in delivered
    ), delivered
    await manager.dispose()


@pytest.mark.asyncio
async def test_bash_without_background_jobs_omits_schema_disables_auto_background_and_refuses_flag(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When ``allow_background_jobs=False`` (sessions without ``jobs``):
    1. ``build_bash_tool`` omits ``background`` from its exposed JSON schema;
    2. ``execute_bash`` disables ``auto_background_seconds`` and runs commands
       synchronously to completion without registering any job;
    3. Explicit ``background=True`` returns a clear error without spawning a job;
    4. Control: ``allow_background_jobs=True`` keeps ``background`` in schema
       and still auto-backgrounds."""
    from local_operator.harness.jobs import AsyncJobManager

    default_tool = builtin.build_bash_tool()
    assert "background" in default_tool.parameters["properties"]

    sync_tool = builtin.build_bash_tool(ToolContext(allow_background_jobs=False))
    assert "background" not in sync_tool.parameters["properties"]
    assert "background" in default_tool.parameters["properties"]  # original unmutated

    monkeypatch.setattr(builtin, "BASH_AUTO_BACKGROUND_SECONDS", 0.1)
    manager = AsyncJobManager()
    try:
        sync_ctx = ToolContext(
            cwd=str(tmp_path),
            session_id="sync-only",
            jobs=manager,
            allow_background_jobs=False,
        )
        # Foreground command exceeding auto_background_seconds stays synchronous.
        res_sync = await sync_tool.execute(  # type: ignore[operator]
            "c-sync",
            {"command": "sleep 0.3; echo sync-finished", "timeout": 5},
            None,
            None,
            sync_ctx,
        )
        assert res_sync.is_error is False
        assert not (res_sync.details or {}).get("backgrounded")
        assert "sync-finished" in res_sync.text
        assert manager.list() == []

        # Explicit background=True is refused cleanly without registering a job.
        res_bg_refused = await sync_tool.execute(  # type: ignore[operator]
            "c-bg-refused",
            {"command": "echo should-not-run", "background": True},
            None,
            None,
            sync_ctx,
        )
        assert res_bg_refused.is_error is True
        assert "jobs" in res_bg_refused.text
        assert manager.list() == []

        # Control: allow_background_jobs=True still auto-backgrounds as before.
        bg_ctx = ToolContext(
            cwd=str(tmp_path),
            session_id="bg-allowed",
            jobs=manager,
            allow_background_jobs=True,
        )
        res_bg = await default_tool.execute(  # type: ignore[operator]
            "c-bg-ok",
            {"command": "sleep 0.4; echo bg-finished", "timeout": 5},
            None,
            None,
            bg_ctx,
        )
        assert res_bg.is_error is False
        assert (res_bg.details or {}).get("backgrounded") is True
        job_id = str((res_bg.details or {})["job_id"])
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 10.0
        record = manager.get(job_id)
        while loop.time() < deadline and (record is None or record.status == "running"):
            await asyncio.sleep(0.05)
            record = manager.get(job_id)
        assert record is not None and record.status == "completed"
    finally:
        await manager.dispose()
