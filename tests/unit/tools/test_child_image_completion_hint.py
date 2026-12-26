"""Completed subagents' recent image frames reach parents via ``wait`` and delivery.

Measured on post-release transcripts: 60% of image-producing subagent turns handed
back backticked ``.png`` strings and zero inline images, because ``wait`` and
background job delivery carried only text and ``hub peek`` only listed images
inside the peeked window. These tests pin the shared whole-transcript recency
primitive, its pure formatter, and both parent delivery paths.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any

import pytest

from local_operator.harness import comms as comms_module
from local_operator.harness.comms import (
    CHILD_IMAGE_HINT_MAX_CHARS,
    _peek_image_paths,
    child_image_hint_for_session_dir,
    format_child_image_hint,
    recent_child_image_paths,
)
from local_operator.harness.jobs import AsyncJobManager
from local_operator.harness.types import (
    ImageContent,
    Message,
    TextContent,
    ToolCall,
    ToolContext,
)
from local_operator.session import compression
from local_operator.session.session import Session, _job_delivery_image_hint_for
from local_operator.session.transcript import Transcript
from local_operator.tools import builtin as builtin_module
from local_operator.tools.builtin import _job_summary, execute_wait
from tests import fd_readiness

EXPECTED_GUIDANCE = (
    "`read` key frames here to display them in this session, and embed them inline as "
    "`![caption](/abs/path.png)`."
)


def _entry(payload: Any, entry_type: str = "message") -> Any:
    return SimpleNamespace(type=entry_type, payload=payload)


def _image_step(call_id: str, path: str) -> list[Any]:
    return [
        _entry(
            {
                "role": "assistant",
                "tool_calls": [{"id": call_id, "name": "read", "arguments": {"path": path}}],
            }
        ),
        _entry(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "content": [
                    {"text": f"Image {path} (100x100 PNG)"},
                    {"type": "image", "data": "aGk=", "mime_type": "image/png"},
                ],
            }
        ),
    ]


def _bash_step(step: int, output: str = "ok") -> list[Any]:
    return [
        _entry(
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": f"b{step}", "name": "bash", "arguments": {"command": "pytest"}}
                ],
            }
        ),
        _entry(
            {
                "role": "tool",
                "tool_call_id": f"b{step}",
                "content": [{"text": output}],
            }
        ),
    ]


async def _write_child_transcript(directory: Path, image_paths: list[str], bash_steps: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "created_at.json").write_text("1700000000.0", encoding="utf-8")
    journal = Transcript(directory)
    try:
        await journal.append_message(Message.user("check the UI and run tests"))
        for idx, path in enumerate(image_paths):
            call_id = f"shot-{idx}"
            await journal.append_message(
                Message.assistant(
                    "", tool_calls=[ToolCall(id=call_id, name="read", arguments={"path": path})]
                )
            )
            await journal.append_message(
                Message(
                    role="tool",
                    tool_name="read",
                    tool_call_id=call_id,
                    content=[
                        TextContent(text=f"Image {path} (1440x900 PNG, 20 KB)"),
                        ImageContent(data="aGVsbG8=", mime_type="image/png"),
                    ],
                )
            )
        # Long tail of text-only test/git steps after the early screenshots.
        for step in range(bash_steps):
            call_id = f"bash-{step}"
            await journal.append_message(
                Message.assistant(
                    "",
                    tool_calls=[
                        ToolCall(id=call_id, name="bash", arguments={"command": "pytest -q"})
                    ],
                )
            )
            await journal.append_message(
                Message(
                    role="tool",
                    tool_name="bash",
                    tool_call_id=call_id,
                    content=[TextContent(text=f"tests passed {step}")],
                )
            )
        await journal.append_message(Message.assistant("All checks finished."))
    finally:
        journal.close()


def test_recent_child_image_paths_last_n_distinct_and_odd_rows() -> None:
    """Returns the last ``limit`` distinct paths in chronological (last-sighting)
    order, uncapped distinct total, and ignores non-image "saved to" noise."""
    entries: list[Any] = [
        None,
        "odd-non-entry",
        _entry({"role": "user", "content": [{"text": "go"}]}),
        _entry(None),
        _entry("not-a-dict"),
        SimpleNamespace(type="compaction", payload={"role": "tool", "content": []}),
    ]
    for i in range(6):
        entries.extend(_image_step(f"c{i}", f"/tmp/shots/frame-{i}.png"))
    # Non-image shell caption noise and odd blocks must not count as images.
    entries.extend(_bash_step(1, "wrote config: saved to /tmp/config.json (12 bytes)"))
    entries.append(
        _entry(
            {
                "role": "tool",
                "tool_call_id": "no-such",
                "content": [
                    "odd-block",
                    {"text": "Image /tmp/shots/caption-only.png (10x10 PNG)"},
                    {"text": "saved to /tmp/shots/caption-only.png (500 bytes)."},
                ],
            }
        )
    )
    # Re-reading frame-0 at the end makes it most recently inspected again.
    entries.extend(_image_step("c0-again", "/tmp/shots/frame-0.png"))

    paths, total = recent_child_image_paths(entries, limit=4)
    # Distinct paths: frame-0..5 + caption-only = 7. Last sightings in order:
    # frame-1, frame-2, frame-3, frame-4, frame-5, caption-only, frame-0 -> last 4.
    assert total == 7
    assert paths == [
        "/tmp/shots/frame-4.png",
        "/tmp/shots/frame-5.png",
        "/tmp/shots/caption-only.png",
        "/tmp/shots/frame-0.png",
    ]
    assert recent_child_image_paths(entries, limit=0) == ([], 7)
    assert recent_child_image_paths([], limit=4) == ([], 0)


def test_peek_image_paths_window_behavior_preserved() -> None:
    entries: list[Any] = []
    for i in range(7):
        entries.extend(_image_step(f"c{i}", f"/tmp/img/{i}.png"))
    windowed, total_window = _peek_image_paths(entries, 1, 4)
    # Steps 1..4: assistant c0 (1), tool c0 (2), assistant c1 (3), tool c1 (4).
    assert windowed == ["/tmp/img/0.png", "/tmp/img/1.png"]
    assert total_window == 2
    all_paths, all_total = _peek_image_paths(entries, 1, 100)
    assert len(all_paths) == 5 and all_total == 7  # PEEK_IMAGE_PATH_LIMIT cap kept


def test_format_child_image_hint_empty_two_lines_and_hard_cap() -> None:
    assert format_child_image_hint([], 0) == ""
    assert format_child_image_hint(["  "], 1) == ""

    hint = format_child_image_hint(["/tmp/a.png", "/tmp/b.png"], 5)
    lines = hint.splitlines()
    assert len(lines) == 2
    assert lines[0] == "subagent image frames: /tmp/a.png, /tmp/b.png (+3 more)"
    assert lines[1] == EXPECTED_GUIDANCE
    assert len(hint) <= CHILD_IMAGE_HINT_MAX_CHARS

    # Four huge paths plus many omitted frames must ellipsize, never exceed cap,
    # and keep line 2 intact (never sliced mid-sentence).
    huge = [f"/tmp/{'x' * 400}/{i}.png" for i in range(4)]
    capped = format_child_image_hint(huge, 12)
    assert len(capped) <= CHILD_IMAGE_HINT_MAX_CHARS
    cap_lines = capped.splitlines()
    assert len(cap_lines) == 2
    assert cap_lines[0].startswith("subagent image frames: ")
    assert "more)" in cap_lines[0] or "…" in cap_lines[0]
    assert cap_lines[1] == EXPECTED_GUIDANCE


def test_job_summary_optional_image_hint_preserves_spill(monkeypatch: pytest.MonkeyPatch) -> None:
    job = SimpleNamespace(
        id="j1",
        label="qa",
        type="task",
        status="completed",
        result_text="looks good",
        error_text="",
        model_label="",
        requested_model_label="",
    )
    plain_text, plain_details = _job_summary(job, None)
    assert plain_text == "job j1 (qa) [completed]\nlooks good"
    assert plain_details is None

    hint = format_child_image_hint(["/tmp/a.png"], 1)
    text, details = _job_summary(job, None, image_hint=hint, image_paths=["/tmp/a.png"])
    assert text == plain_text + "\n" + hint
    assert details == {"image_paths": ["/tmp/a.png"]}

    # When spill_truncate spills, its spill key survives alongside image_paths.
    monkeypatch.setattr(
        builtin_module,
        "spill_truncate",
        lambda text, tool, ctx: ("bounded", {"spill": {"handle": "spill://1"}}),
    )
    spilled_text, spilled_details = _job_summary(
        job, None, image_hint=hint, image_paths=["/tmp/a.png"]
    )
    assert spilled_text == "bounded"
    assert spilled_details == {
        "spill": {"handle": "spill://1"},
        "image_paths": ["/tmp/a.png"],
    }


def _runner(delay: float, result: str) -> Any:
    async def run(job_id: str, signal: Any, report_progress: Any) -> str:
        await asyncio.sleep(delay)
        return result

    return run


class _FakeComms:
    def __init__(self, mapping: dict[str, Path | None]) -> None:
        self.mapping = mapping
        self.calls: list[str] = []

    def session_dir_of(self, job_id: str) -> Path | None:
        self.calls.append(job_id)
        return self.mapping.get(job_id)


@pytest.mark.asyncio
async def test_execute_wait_surfaces_early_child_images_past_window(tmp_path: Path) -> None:
    shot_a = str(tmp_path / "shots" / "early-home.png")
    shot_b = str(tmp_path / "shots" / "early-done.png")
    child_dir = tmp_path / "child"
    await _write_child_transcript(child_dir, [shot_a, shot_b], bash_steps=15)

    manager = AsyncJobManager()
    try:
        job_id = manager.register("task", "qa-child", _runner(0.0, "done — frames in shots/"))
        comms = _FakeComms({job_id: child_dir})
        context = ToolContext(cwd=str(tmp_path), jobs=manager, subagent_comms=comms)
        result = await execute_wait(
            "wc", {"job_id": job_id, "wait_ms": 10_000}, None, None, context
        )

        assert result.is_error is False
        assert "subagent image frames:" in result.text
        assert shot_a in result.text and shot_b in result.text
        assert result.details is not None
        assert result.details["job_id"] == job_id
        assert result.details["status"] == "completed"
        assert result.details["image_paths"] == [shot_a, shot_b]
        assert comms.calls == [job_id]

        # A text-only task job (transcript with no images) is byte-identical and
        # carries no image_paths key.
        text_dir = tmp_path / "text-child"
        await _write_child_transcript(text_dir, [], bash_steps=4)
        text_job = manager.register("task", "text-child", _runner(0.0, "all green"))
        comms.mapping[text_job] = text_dir
        text_result = await execute_wait(
            "wc2", {"job_id": text_job, "wait_ms": 10_000}, None, None, context
        )
        assert text_result.text == f"job {text_job} (text-child) [completed]\nall green"
        assert "image_paths" not in (text_result.details or {})

        # A bash job never consults subagent comms and is byte-identical.
        calls_before = list(comms.calls)
        bash_job = manager.register("bash", "shell", _runner(0.0, "build ok"))
        bash_result = await execute_wait(
            "wc3", {"job_id": bash_job, "wait_ms": 10_000}, None, None, context
        )
        assert bash_result.text == f"job {bash_job} (shell) [completed]\nbuild ok"
        assert "image_paths" not in (bash_result.details or {})
        assert comms.calls == calls_before

        # Completed task job whose transcript dir vanished degrades cleanly.
        gone_job = manager.register("task", "gone", _runner(0.0, "ok"))
        comms.mapping[gone_job] = tmp_path / "missing-dir"
        gone_result = await execute_wait(
            "wc4", {"job_id": gone_job, "wait_ms": 10_000}, None, None, context
        )
        assert gone_result.text == f"job {gone_job} (gone) [completed]\nok"
        assert "image_paths" not in (gone_result.details or {})
        assert not (tmp_path / "missing-dir").exists(), "missing dir must not be created"
    finally:
        await manager.dispose()


def _stub_session_for_delivery(comms: Any) -> tuple[Any, list[Any], list[Any]]:
    stub = SimpleNamespace()
    stub._subagent_comms = comms
    stub._leaving_deliveries = False
    delivered: list[Any] = []
    tasks: list[Any] = []

    async def _prompt_messages(messages: list[Any], *, opener: str = "") -> None:
        delivered.append((list(messages), opener))

    def _spawn_background(coro: Any) -> None:
        tasks.append(asyncio.get_running_loop().create_task(coro))

    stub._job_delivery_image_hint = MethodType(Session._job_delivery_image_hint, stub)
    stub._job_result_message = Session._job_result_message
    stub._prompt_messages = _prompt_messages
    stub._spawn_background = _spawn_background
    return stub, delivered, tasks


@pytest.mark.asyncio
async def test_background_delivery_appends_hint_and_keeps_text_consistent(
    tmp_path: Path,
) -> None:
    shot_a = str(tmp_path / "shots" / "step1.png")
    shot_b = str(tmp_path / "shots" / "step2.png")
    child_dir = tmp_path / "child-bg"
    await _write_child_transcript(child_dir, [shot_a, shot_b], bash_steps=12)

    manager = AsyncJobManager()
    try:
        job_id = manager.register("task", "ui-qa", _runner(0.0, "report body"))
        comms = _FakeComms({job_id: child_dir})
        stub, delivered, tasks = _stub_session_for_delivery(comms)
        job = SimpleNamespace(
            id=job_id,
            label="ui-qa",
            type="task",
            status="completed",
            result_text="report body",
            model_label="",
            requested_model_label="",
        )
        await Session._deliver_job_results(stub, [(job_id, "report body", job)])
        if tasks:
            await asyncio.gather(*tasks)

        assert len(delivered) == 1
        messages, opener = delivered[0]
        assert opener == "job_result" and len(messages) == 1
        details = messages[0].details
        expected_hint, expected_paths = child_image_hint_for_session_dir(child_dir)
        expected_delivery = f"background job 'ui-qa' completed:\nreport body\n{expected_hint}"
        assert details["text"] == expected_delivery
        assert shot_a in details["text"] and shot_b in details["text"]
        assert details["image_paths"] == expected_paths == [shot_a, shot_b]
        assert details["job_id"] == job_id

        # Held rows also keep details["text"] == delivery alongside held=True.
        held_msg = Session._job_result_message(
            job_id,
            "report body",
            job,
            held=True,
            image_hint=expected_hint,
            image_paths=expected_paths,
        )
        assert held_msg.details["held"] is True
        assert held_msg.details["text"] == expected_delivery
        assert held_msg.details["image_paths"] == expected_paths

        # Children without images and missing transcript dirs omit cleanly.
        empty_dir = tmp_path / "child-no-img"
        await _write_child_transcript(empty_dir, [], bash_steps=2)
        comms.mapping["no-img"] = empty_dir
        plain_job = SimpleNamespace(
            id="no-img",
            label="plain",
            type="task",
            status="completed",
            result_text="done",
        )
        hint, paths = await Session._job_delivery_image_hint(stub, plain_job)
        assert (hint, paths) == ("", [])
        baseline = Session._job_result_message("no-img", "done", plain_job).details
        with_hint = Session._job_result_message(
            "no-img", "done", plain_job, image_hint=hint, image_paths=paths
        ).details
        assert with_hint == baseline
        assert "image_paths" not in with_hint

        missing_job = SimpleNamespace(
            id="missing",
            label="gone",
            type="task",
            status="completed",
            result_text="done",
        )
        missing_path = tmp_path / "no-such-transcript"
        comms.mapping["missing"] = missing_path
        assert await Session._job_delivery_image_hint(stub, missing_job) == ("", [])
        assert not missing_path.exists()

        # Raising session_dir_of or non-task/non-completed jobs never raise.
        class _RaisingComms:
            def session_dir_of(self, job_id: str) -> Path:
                raise RuntimeError("ledger gone")

        raising_comms = _RaisingComms()
        assert await _job_delivery_image_hint_for(raising_comms, missing_job) == ("", [])
        # Non-path session_dir values from a duck-typed comms object are ignored.
        assert await _job_delivery_image_hint_for(
            SimpleNamespace(session_dir_of=lambda _jid: ""), missing_job
        ) == ("", [])
        calls_before = list(comms.calls)
        bash_job = SimpleNamespace(id="b1", type="bash", status="completed")
        assert await Session._job_delivery_image_hint(stub, bash_job) == ("", [])
        assert comms.calls == calls_before
    finally:
        await manager.dispose()


def _task_job(job_id: str, label: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=job_id,
        label=label,
        type="task",
        status="completed",
        result_text=f"{label} report",
        model_label="",
        requested_model_label="",
        consumed=False,
    )


def _stub_delivery_batch(
    comms: Any,
    *,
    on_disk_ids: set[str],
) -> tuple[Any, list[Any], list[Any], list[Any], list[Any]]:
    stub = SimpleNamespace()
    stub._subagent_comms = comms
    stub._leaving_deliveries = False
    stub._job_id = None
    stub._disposed = False
    stub._deferred_job_results = {}
    delivered: list[Any] = []
    held_calls: list[Any] = []
    tasks: list[Any] = []
    hint_calls: list[Any] = []

    async def _counting_hint(self: Any, job: Any) -> tuple[str, list[str]]:
        hint_calls.append(job)
        return await Session._job_delivery_image_hint(self, job)

    async def _prompt_messages(messages: list[Any], *, opener: str = "") -> None:
        delivered.append((list(messages), opener))

    def _spawn_background(coro: Any) -> None:
        tasks.append(asyncio.get_running_loop().create_task(coro))

    async def _hold(results: Any, held: Any) -> None:
        held_calls.append((list(results), list(held)))

    stub._transcript = SimpleNamespace(has_entry=lambda mid: mid in on_disk_ids)
    stub._job_delivery_image_hint = MethodType(_counting_hint, stub)
    stub._job_result_message = Session._job_result_message
    stub._prompt_messages = _prompt_messages
    stub._spawn_background = _spawn_background
    stub._hold_job_results_for_next_turn = _hold
    return stub, delivered, held_calls, tasks, hint_calls


@pytest.mark.asyncio
async def test_deliver_job_results_only_reads_hints_for_minted_rows(tmp_path: Path) -> None:
    shot = str(tmp_path / "shots" / "minted.png")
    child_dir = tmp_path / "child-minted"
    await _write_child_transcript(child_dir, [shot], bash_steps=2)
    jobs = [_task_job("j1", "one"), _task_job("j2", "two")]
    results = [("j1", "one report", jobs[0]), ("j2", "two report", jobs[1])]
    comms = _FakeComms({"j1": child_dir, "j2": child_dir})
    m1 = Session._job_result_message("j1", "one report", jobs[0])
    m2 = Session._job_result_message("j2", "two report", jobs[1])

    # Case 1: live delivery with prebuilt messages never mints rows -> zero hint reads.
    stub, delivered, held_calls, tasks, hint_calls = _stub_delivery_batch(comms, on_disk_ids=set())
    await Session._deliver_job_results(stub, results, messages=[m1, m2])
    if tasks:
        await asyncio.gather(*tasks)
        tasks.clear()
    assert hint_calls == []
    assert delivered[-1] == ([m1, m2], "job_result")

    # Empty batch early-outs before any hint read.
    await Session._deliver_job_results(stub, [])
    assert hint_calls == []

    # Case 2: leaving latch with all rows already on transcript reuses them verbatim.
    stub._leaving_deliveries = True
    stub._transcript = SimpleNamespace(has_entry=lambda mid: True)
    await Session._deliver_job_results(stub, results, messages=[m1, m2])
    assert hint_calls == []
    assert held_calls[-1][1] == [m1, m2]

    # Case 3: leaving latch with one unjournaled row reads hints ONLY for that row.
    stub._transcript = SimpleNamespace(has_entry=lambda mid: mid == m1.id)
    await Session._deliver_job_results(stub, results, messages=[m1, m2])
    assert hint_calls == [jobs[1]]
    held = held_calls[-1][1]
    assert held[0] is m1
    assert held[1].details["held"] is True
    assert held[1].details["image_paths"] == [shot]

    # Case 4: live delivery minting fresh rows still attaches every hint.
    stub._leaving_deliveries = False
    hint_calls.clear()
    await Session._deliver_job_results(stub, results)
    if tasks:
        await asyncio.gather(*tasks)
        tasks.clear()
    assert hint_calls == [jobs[0], jobs[1]]
    fresh_messages = delivered[-1][0]
    assert all(msg.details["image_paths"] == [shot] for msg in fresh_messages)


@pytest.mark.asyncio
async def test_deliver_deferred_job_results_discards_without_image_hint_reads() -> None:
    job = _task_job("j1", "deferred")
    message = Session._job_result_message("j1", job.result_text, job)
    stub, delivered, _held, tasks, hint_calls = _stub_delivery_batch(
        _FakeComms({}), on_disk_ids=set()
    )

    # Discarded path 1: a child session's leftovers are already in its own transcript.
    stub._job_id = "child-1"
    stub._deferred_job_results = {"j1": (job, job.result_text, message)}
    await Session._deliver_deferred_job_results(stub)
    assert hint_calls == [] and delivered == [] and stub._deferred_job_results == {}

    # Discarded path 2: disposed session off the leaving latch delivers nothing.
    stub._job_id = None
    stub._disposed = True
    stub._deferred_job_results = {"j1": (job, job.result_text, message)}
    await Session._deliver_deferred_job_results(stub)
    assert hint_calls == [] and delivered == []

    # Discarded path 3: every leftover was consumed via wait -> empty batch early-out.
    stub._disposed = False
    job.consumed = True
    stub._deferred_job_results = {"j1": (job, job.result_text, message)}
    await Session._deliver_deferred_job_results(stub)
    assert hint_calls == [] and delivered == []
    if tasks:
        await asyncio.gather(*tasks)


def test_child_image_hint_read_only_skips_writer_lock(tmp_path: Path) -> None:
    """A live child holding the writer lock never delays our hint read (no 5s wait)."""
    shot = str(tmp_path / "shots" / "locked.png")
    child_dir = tmp_path / "child-locked"
    asyncio.run(_write_child_transcript(child_dir, [shot], bash_steps=3))
    expected_count = 1 + 2 * 1 + 2 * 3 + 1
    assert compression.writer_holders(child_dir) == 0

    repo_root = str(Path(comms_module.__file__).resolve().parents[2])
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_root + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    env["LOCAL_OPERATOR_CONFIG_DIR"] = str(tmp_path / "writer-config")
    writer_code = (
        "import sys\n"
        "from local_operator.session.transcript import Transcript\n"
        "writer = Transcript(sys.argv[1])\n"
        "print('locked' if writer._writer_lock_held else 'unlocked', flush=True)\n"
        "sys.stdin.read()\n"
        "writer.close()\n"
    )
    started = time.monotonic()
    proc = subprocess.Popen(
        [sys.executable, "-c", writer_code, str(child_dir)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    ro_ids: list[str] = []
    try:
        assert proc.stdout is not None
        ready = fd_readiness.readable([proc.stdout], 15.0)
        assert ready, "writer-lock subprocess failed to open Transcript"
        line = proc.stdout.readline().strip()
        assert line == "locked", f"unexpected writer lock status: {line!r}"

        # Subprocess holds the OS flock; parent has 0 holds before and after our read.
        assert compression.writer_holders(child_dir) == 0
        read_start = time.monotonic()
        hint, paths = child_image_hint_for_session_dir(child_dir)
        read_elapsed = time.monotonic() - read_start
        assert paths == [shot] and shot in hint
        assert read_elapsed < 2.0, f"hint read blocked on writer lock for {read_elapsed:.2f}s"
        assert compression.writer_holders(child_dir) == 0

        view = Transcript(child_dir, read_only=True)
        try:
            assert view._prefix is None
            ro_ids = [entry.id for entry in view.entries()]
        finally:
            view.close()
        assert len(ro_ids) == expected_count
        assert compression.writer_holders(child_dir) == 0
    finally:
        if proc.stdin is not None and not proc.stdin.closed:
            proc.stdin.close()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                pipe.close()

    # Once the subprocess releases its writer lock, writer and read-only views match.
    writer_view = Transcript(child_dir)
    try:
        assert [entry.id for entry in writer_view.entries()] == ro_ids
    finally:
        writer_view.close()
    assert compression.writer_holders(child_dir) == 0
    assert time.monotonic() - started < 3.0, "lock-contention test must stay fast (<3s)"
