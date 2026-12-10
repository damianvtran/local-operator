"""Agent tool: preview-first contract, path refusal and real import smoke."""

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.loop import AgentLoop, LoopContext
from local_operator.harness.types import (
    CustomMessage,
    Message,
    StreamEndEvent,
    ToolContext,
)
from local_operator.harness_import.jobs import JOBS
from local_operator.harness_import.service import (
    HarnessImportService,
    target_session_id,
)
from local_operator.harness_import.sources.omp import encode_cwd
from local_operator.harness_import.types import ImportResult
from local_operator.memory import MemoryIdentity, MemoryStore
from local_operator.session.transcript import Transcript
from local_operator.tools.harness_import_tool import _PREVIEWS, execute_harness_import
from local_operator.tools.registry import TOOL_BUILDERS
from tests.unit.harness.test_loop import ScriptedStream, make_config, tool_call_delta

FIXTURES = Path(__file__).resolve().parents[1] / "harness_import" / "fixtures"
SOURCE = "omp"
SESSION_ID = "omp-synthetic"


@pytest.fixture
def import_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    config = tmp_path / "config"
    home.mkdir()
    config.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    for name in (
        "CLAUDE_CONFIG_DIR",
        "CODEX_HOME",
        "PI_CODING_AGENT_DIR",
        "PI_CONFIG_DIR",
        "OMP_PROFILE",
        "PI_PROFILE",
    ):
        monkeypatch.delenv(name, raising=False)
    agent = home / ".omp" / "agent"
    agent.mkdir(parents=True)
    shutil.copytree(FIXTURES / "omp" / "sessions", agent / "sessions")
    JOBS.jobs.clear()
    _PREVIEWS.clear()
    return home, config


def _context() -> ToolContext:
    return ToolContext(cwd=".", session_id="agent-import-test")


async def _call(args: dict[str, Any]):
    return await execute_harness_import("call-1", args, None, None, _context())


async def _agent_call(context: ToolContext, args: dict[str, Any]):
    # Stub only the provider. The registered tool, approval runner and service
    # are the same ones used by an agent, including tool schema validation.
    tool = TOOL_BUILDERS["harness_import"](context)
    assert tool is not None
    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="call-1", name=tool.name, args=json.dumps(args)),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamEndEvent(stop_reason="stop")],
        ]
    )
    loop_context = LoopContext(tools=[tool], tool_context=context)
    results = []
    async for event in AgentLoop().run(
        [Message.user("Import the requested conversations")],
        loop_context,
        make_config(stream),
        None,
    ):
        if event.type == "tool_execution_end":
            results.append(event.result)
    assert len(results) == 1
    return results[0]


async def _wait_for_job(started) -> str:
    assert not started.is_error, started.text
    job_id = _details(started)["job_id"]
    job = JOBS.get(job_id)
    assert job is not None and job.task is not None
    await job.task
    return job_id


def _two_sources(home: Path) -> tuple[Path, Path]:
    shutil.copytree(FIXTURES / "claude", home / ".claude")
    claude = home / ".claude" / "projects" / "encoded" / "sess-claude.jsonl"
    omp = home / ".omp" / "agent" / "sessions" / "--tmp--" / "omp-synthetic.jsonl"
    return claude, omp


def _text(result) -> str:
    return result.text


def _details(result) -> dict[str, Any]:
    assert result.details is not None
    return result.details


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assert_no_paths(value: Any, *, allow: set[str] | None = None) -> None:
    allow = allow or set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key in allow:
                continue
            _assert_no_paths(item)
    elif isinstance(value, list):
        for item in value:
            _assert_no_paths(item)
    elif isinstance(value, str):
        for marker in ("/Users/", "/private/", "/tmp/", "~/.omp", "~/.claude", "~/.codex"):
            assert marker not in value, value


@pytest.mark.asyncio
async def test_tool_registers_with_no_path_parameter():
    tool = TOOL_BUILDERS["harness_import"](_context())
    assert tool is not None
    assert tool.name == "harness_import"
    assert "preview first" in tool.description
    assert "path" not in tool.parameters["properties"]
    tier = tool.call_approval_tier
    assert tier is not None
    assert tier({"op": "sources"}) == "read"
    assert tier({"op": "import"}) == "write"


@pytest.mark.asyncio
async def test_sources_and_sessions_write_nothing(import_home):
    home, config = import_home
    before = sorted(path.relative_to(home) for path in home.rglob("*"))
    sources = await _call({"op": "sources"})
    assert not sources.is_error
    assert any(row["source"] == SOURCE for row in _details(sources)["sources"])
    sessions = await _call({"op": "sessions", "source": SOURCE})
    assert not sessions.is_error
    assert _details(sessions)["sessions"][0]["source_id"] == SESSION_ID
    _assert_no_paths(_details(sources))
    _assert_no_paths(_details(sessions))
    after = sorted(path.relative_to(home) for path in home.rglob("*"))
    assert before == after
    assert not (config / "sessions").exists()


@pytest.mark.asyncio
async def test_preview_writes_nothing_and_mints_a_token(import_home):
    home, config = import_home
    preview = await _call({"op": "preview", "source": SOURCE})
    assert not preview.is_error
    assert _details(preview)["preview_token"].startswith("prev-")
    assert _details(preview)["total_sessions"] == 1
    assert _details(preview)["message_counts_estimated"] is True
    assert _details(preview)["sessions"][0]["source_id"] == SESSION_ID
    assert "Nothing has been imported" in _text(preview)
    _assert_no_paths(_details(preview))
    assert not (config / "sessions").exists()
    assert not (config / "imports").exists()


@pytest.mark.asyncio
async def test_import_requires_confirm_selection_and_preview(import_home):
    home, config = import_home
    no_confirm = await _call({"op": "import", "source": SOURCE, "all": True})
    assert no_confirm.is_error and "confirm=true" in _text(no_confirm)

    confirm = await _call({"op": "import", "source": SOURCE, "confirm": True})
    assert confirm.is_error and "no default-all" in _text(confirm)

    preview = await _call({"op": "preview", "source": SOURCE})
    token = _details(preview)["preview_token"]
    no_token = await _call({"op": "import", "source": SOURCE, "all": True, "confirm": True})
    assert no_token.is_error and "preview_token" in _text(no_token)

    wrong = await _call(
        {
            "op": "import",
            "source": SOURCE,
            "session_ids": {SOURCE: ["different"]},
            "confirm": True,
            "preview_token": token,
        }
    )
    assert wrong.is_error and "differ from the previewed" in _text(wrong)
    assert not (config / "sessions").exists()


@pytest.mark.parametrize(
    ("selector", "reason"),
    [
        ({"all": True}, "needs a source"),
        ({"sources": [SOURCE]}, "no default-all"),
        ({"all": True, "sources": []}, "non-empty list"),
        ({"all": True, "sources": [SOURCE, SOURCE]}, "distinct sources"),
        ({"all": True, "source": SOURCE, "sources": [SOURCE]}, "never both"),
        ({"sources": [SOURCE], "session_ids": {SOURCE: [SESSION_ID]}}, "do not also pass"),
        ({"source": SOURCE, "session_ids": {"claude": [SESSION_ID]}}, "only that source"),
        ({"session_ids": {SOURCE: [SESSION_ID], "claude": []}}, "non-empty list"),
        ({"all": True, "sources": [SOURCE, "unknown"]}, "unknown source"),
        ({"session_ids": {SOURCE: [SESSION_ID], "unknown": [SESSION_ID]}}, "unknown source"),
    ],
)
@pytest.mark.asyncio
async def test_ambiguous_empty_and_unknown_scopes_are_refused(import_home, selector, reason):
    _, config = import_home
    for op in ("preview", "import"):
        result = await _call({"op": op, "confirm": True, **selector})
        assert result.is_error and reason in result.text
    assert not JOBS.jobs and not list(config.iterdir())


@pytest.mark.asyncio
async def test_preview_expiration_refuses_admission(import_home, monkeypatch):
    _, config = import_home
    monkeypatch.setattr("local_operator.tools.harness_import_tool.PREVIEW_TTL_SECONDS", 0)
    preview = await _call({"op": "preview", "source": SOURCE})
    result = await _call(
        {
            "op": "import",
            "source": SOURCE,
            "all": True,
            "confirm": True,
            "preview_token": _details(preview)["preview_token"],
        }
    )
    assert result.is_error and "preview first" in result.text
    assert not JOBS.jobs and not list(config.iterdir())


@pytest.mark.asyncio
async def test_path_argument_is_refused(import_home):
    result = await _call({"op": "sessions", "source": SOURCE, "path": "/tmp/anything"})
    assert result.is_error
    assert "invalid arguments" in _text(result)


@pytest.mark.asyncio
async def test_explicit_import_replay_and_source_immutability(import_home):
    home, config = import_home
    source = home / ".omp" / "agent" / "sessions" / "--tmp--" / "omp-synthetic.jsonl"
    before_hash = _sha(source)
    preview = await _call(
        {
            "op": "preview",
            "source": SOURCE,
            "session_ids": {SOURCE: [SESSION_ID]},
        }
    )
    token = _details(preview)["preview_token"]
    started = await _call(
        {
            "op": "import",
            "source": SOURCE,
            "session_ids": {SOURCE: [SESSION_ID]},
            "confirm": True,
            "preview_token": token,
        }
    )
    assert not started.is_error
    job_id = _details(started)["job_id"]
    job = JOBS.get(job_id)
    assert job is not None and job.task is not None
    await job.task
    status = await _call({"op": "status", "job_id": job_id})
    assert not status.is_error
    result = _details(status)["result"]
    assert result["state"] == "done"
    target_id = result["sessions"][0]["target_session_id"]
    target = config / "sessions" / target_id
    assert target.is_dir()
    history = Transcript(target).build_llm_history()
    assert len(history) == 5
    assert _sha(source) == before_hash
    assert not list(source.parent.glob("*.jsonl-shm"))
    _assert_no_paths(_details(status), allow={"instruction_review_path", "memory_review_path"})

    second_preview = await _call(
        {
            "op": "preview",
            "source": SOURCE,
            "session_ids": {SOURCE: [SESSION_ID]},
        }
    )
    second = await _call(
        {
            "op": "import",
            "source": SOURCE,
            "session_ids": {SOURCE: [SESSION_ID]},
            "confirm": True,
            "preview_token": _details(second_preview)["preview_token"],
        }
    )
    second_job = JOBS.get(_details(second)["job_id"])
    assert second_job is not None and second_job.task is not None
    await second_job.task
    second_status = await _call({"op": "status", "job_id": _details(second)["job_id"]})
    assert _details(second_status)["result"]["sessions"][0]["outcome"] == "skipped_already_imported"
    assert _sha(source) == before_hash


@pytest.mark.asyncio
async def test_agent_loop_one_approval_binds_two_source_batch(import_home):
    home, config = import_home
    claude, omp = _two_sources(home)
    source_digests = {path: _sha(path) for path in (claude, omp)}
    selector = {"sources": ["omp", "claude"], "all": True, "include_memory": False}
    cards: list[tuple[str, str]] = []

    async def deny(name: str, summary: str) -> bool:
        cards.append((name, summary))
        return False

    owner = ToolContext(cwd=str(home), session_id="agent-import-test", request_approval=deny)
    preview = await _agent_call(owner, {"op": "preview", **selector})
    assert not preview.is_error, preview.text
    assert _details(preview)["total_sessions"] == 2
    assert not cards
    request = {
        "op": "import",
        "confirm": True,
        **selector,
        "preview_token": _details(preview)["preview_token"],
    }
    denied = await _agent_call(owner, request)
    assert denied.is_error and "User denied approval" in denied.text
    assert len(cards) == 1 and cards[0][0] == "harness_import"
    assert "claude, omp" in cards[0][1] and "2 sessions" in cards[0][1]
    assert "include_memory=false" in cards[0][1] and "Synthetic" not in cards[0][1]
    assert not JOBS.jobs and not list(config.iterdir())

    async def approve_invalid(name: str, summary: str) -> bool:
        # A copied token never reveals the owner's preview on the native card.
        assert "claude, omp" not in summary and "2 sessions" not in summary
        return True

    outsider = owner.model_copy(
        update={"session_id": "other-agent", "request_approval": approve_invalid}
    )
    stolen = await _agent_call(outsider, request)
    assert stolen.is_error and "preview first" in stolen.text
    owner.request_approval = approve_invalid
    changed = await _agent_call(owner, {**request, "include_memory": True})
    assert changed.is_error and "differ from the previewed request" in changed.text
    assert not JOBS.jobs and not list(config.iterdir())

    late = omp.with_name("late-arrival.jsonl")

    async def approve(name: str, summary: str) -> bool:
        # This new source ID arrives *inside* the approval window. Make sure
        # it is really visible to the adapter before letting the worker run.
        cards.append((name, summary))
        late.write_bytes(omp.read_bytes().replace(b"omp-synthetic", b"late-arrival"))
        source_digests[late] = _sha(late)
        current = await HarnessImportService(config).list_sessions("omp")
        assert {row.source_id for row in current} == {SESSION_ID, "late-arrival"}
        return True

    owner.request_approval = approve
    job_id = await _wait_for_job(await _agent_call(owner, request))
    status = await _agent_call(owner, {"op": "status", "job_id": job_id})
    assert len(cards) == 2 and cards[1] == cards[0]  # One deny, one yes; reads never ask.
    result = _details(status)["result"]
    assert result["state"] == "done"
    assert [(row["source"], row["source_id"], row["outcome"]) for row in result["sessions"]] == [
        ("claude", "sess-claude", "imported"),
        ("omp", SESSION_ID, "imported"),
    ]
    assert result["compactions"] == 3
    target_digests = {}
    for row, summary in zip(
        result["sessions"], ("SUMMARY TWO: synthetic later work", "OMP SUMMARY"), strict=True
    ):
        directory = config / "sessions" / row["target_session_id"]
        history = Transcript(directory).build_llm_history()
        assert isinstance(history[0], CustomMessage) and history[0].details["summary"] == summary
        assert any(isinstance(message, Message) and message.role == "user" for message in history)
        target_digests[directory / "transcript.jsonl"] = _sha(directory / "transcript.jsonl")
    assert not (config / "sessions" / target_session_id("omp", "late-arrival")).exists()
    replay = await _call(request)
    assert replay.is_error and "preview first" in replay.text

    exact = {
        "session_ids": {"claude": ["sess-claude"], "omp": [SESSION_ID]},
        "include_memory": False,
    }
    fresh = await _call({"op": "preview", **exact})
    replay_job = await _wait_for_job(
        await _call(
            {
                "op": "import",
                **exact,
                "confirm": True,
                "preview_token": _details(fresh)["preview_token"],
            }
        )
    )
    replay_status = await _call({"op": "status", "job_id": replay_job})
    assert [row["outcome"] for row in _details(replay_status)["result"]["sessions"]] == [
        "skipped_already_imported",
        "skipped_already_imported",
    ]
    assert {path: _sha(path) for path in source_digests} == source_digests
    assert {path: _sha(path) for path in target_digests} == target_digests


@pytest.mark.asyncio
async def test_missing_ids_are_reported_and_never_widen_selection(import_home):
    home, config = import_home
    _, omp = _two_sources(home)
    selector = {"session_ids": {"claude": ["sess-claude"], "omp": [SESSION_ID, "old-id"]}}
    preview = _details(await _call({"op": "preview", **selector}))
    assert preview["total_sessions"] == 2
    assert [
        (row["source"], row["session_id"])
        for row in preview["warnings"]
        if row["code"] == "session_not_found"
    ] == [("omp", "old-id")]

    # Replace the one approved omp identity with a different one at the same
    # path. The approved Claude identity must still be imported on its own.
    omp.write_bytes(omp.read_bytes().replace(b"omp-synthetic", b"different-id"))
    job_id = await _wait_for_job(
        await _call(
            {"op": "import", **selector, "confirm": True, "preview_token": preview["preview_token"]}
        )
    )
    result = _details(await _call({"op": "status", "job_id": job_id}))["result"]
    assert [row["source"] for row in result["sessions"]] == ["claude"]
    assert [
        (row["source"], row["session_id"])
        for row in result["warnings"]
        if row["code"] == "session_not_found"
    ] == [("omp", SESSION_ID)]
    assert [path.name for path in (config / "sessions").iterdir()] == [
        target_session_id("claude", "sess-claude")
    ]


@pytest.mark.asyncio
async def test_two_sources_keep_colliding_memory_targets_and_artifacts_separate(import_home):
    home, config = import_home
    claude, omp = _two_sources(home)
    project = home / "shared-project"
    claude.write_text(claude.read_text().replace("/tmp/synthetic-project", str(project)))
    omp.write_text(
        omp.read_text()
        .replace("/tmp/synthetic-omp", str(project))
        .replace(SESSION_ID, "sess-claude")
    )
    fixture_files = {
        project / ".claude" / "agent-memory" / "notes.md": "- Claude thread note\n",
        home / ".claude" / "memory" / "notes.md": "- Claude untethered note\n",
        home / ".claude" / "CLAUDE.md": "# Private review instructions\n",
        home
        / ".omp"
        / "agent"
        / "memories"
        / encode_cwd(str(project))
        / "learned.md": "- Omp cwd note\n",
        home
        / ".omp"
        / "agent"
        / "memories"
        / "elsewhere"
        / "learned.md": "- Omp untethered note\n",
    }
    for path, text in fixture_files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    selector = {"session_ids": {"claude": ["sess-claude"], "omp": ["sess-claude"]}}
    preview = _details(await _call({"op": "preview", **selector, "include_instructions": False}))
    assert not preview["instruction_review_paths"]
    preview = _details(await _call({"op": "preview", **selector}))
    job_id = await _wait_for_job(
        await _call(
            {"op": "import", **selector, "confirm": True, "preview_token": preview["preview_token"]}
        )
    )
    result = _details(await _call({"op": "status", "job_id": job_id}))["result"]
    assert result["memory_imported"] == 2
    for source, note in (("claude", "Claude thread note"), ("omp", "Omp cwd note")):
        target = target_session_id(source, "sess-claude")
        store = MemoryStore(config, MemoryIdentity(session_id=target), config / "sessions" / target)
        assert [row["body"] for row in store.search("note", scope="session")] == [note]
        path = Path(result["memory_review_paths"][source])
        assert path.parent == config / "imports"
        assert f"{note.split()[0]} untethered note" in path.read_text()
    assert set(result["memory_review_paths"]) == {"claude", "omp"}
    instructions = result["instruction_review_paths"]["claude"]
    assert instructions == result["instruction_review_path"]
    assert "Private review instructions" in Path(instructions).read_text()


@pytest.mark.asyncio
async def test_tool_cancel_reaches_the_running_job(import_home, monkeypatch):
    """A fresh service per call must not cancel a throwaway event.

    The fake import only returns after the service instance OWNING the job sees
    its cancellation event. The old wiring passed a new service to cancel, so
    this test would hang and time out instead of reporting cancelled.
    """
    home, config = import_home

    async def slow_import(self, request, progress=None):
        while not self._cancel.is_set():
            await asyncio.sleep(0.01)
        return ImportResult(job_id="slow", state="cancelled")

    monkeypatch.setattr(HarnessImportService, "import_sessions", slow_import)
    preview = await _call({"op": "preview", "source": SOURCE})
    started = await _call(
        {
            "op": "import",
            "source": SOURCE,
            "all": True,
            "confirm": True,
            "preview_token": _details(preview)["preview_token"],
        }
    )
    job_id = _details(started)["job_id"]
    job = JOBS.get(job_id)
    assert job is not None and job.task is not None
    cancelled = await _call({"op": "cancel", "job_id": job_id})
    assert not cancelled.is_error
    await asyncio.wait_for(job.task, timeout=2)
    status = await _call({"op": "status", "job_id": job_id})
    assert _details(status)["state"] == "cancelled"
    assert not (config / "sessions").exists()


@pytest.mark.asyncio
async def test_jobs_are_scoped_to_the_calling_agent_session(import_home, monkeypatch):
    home, config = import_home

    async def slow_import(self, request, progress=None):
        while not self._cancel.is_set():
            await asyncio.sleep(0.01)
        return ImportResult(job_id="slow", state="cancelled")

    monkeypatch.setattr(HarnessImportService, "import_sessions", slow_import)
    preview = await _call({"op": "preview", "source": SOURCE})
    started = await _call(
        {
            "op": "import",
            "source": SOURCE,
            "all": True,
            "confirm": True,
            "preview_token": _details(preview)["preview_token"],
        }
    )
    job_id = _details(started)["job_id"]
    other = ToolContext(cwd=".", session_id="another-agent")
    hidden = await execute_harness_import(
        "call-2", {"op": "status", "job_id": job_id}, None, None, other
    )
    assert hidden.is_error and "no import job" in _text(hidden)
    hidden_cancel = await execute_harness_import(
        "call-3", {"op": "cancel", "job_id": job_id}, None, None, other
    )
    assert hidden_cancel.is_error
    owner_cancel = await _call({"op": "cancel", "job_id": job_id})
    assert not owner_cancel.is_error
    job = JOBS.get(job_id)
    assert job is not None and job.task is not None
    await asyncio.wait_for(job.task, timeout=2)


@pytest.mark.asyncio
async def test_preview_redacts_titles_and_strips_private_glyphs(import_home):
    home, config = import_home
    body = home / ".omp" / "agent" / "sessions" / "--tmp--" / "omp-synthetic.jsonl"
    lines = body.read_text(encoding="utf-8").splitlines()
    title = {"type": "title", "title": "\U000f0016 ghp_" + "A" * 36, "v": 1}
    lines[0] = json.dumps(title)
    body.write_text("\n".join(lines) + "\n", encoding="utf-8")
    preview = await _call({"op": "preview", "source": SOURCE})
    sessions = await _call({"op": "sessions", "source": SOURCE})
    for result in (preview, sessions):
        row = _details(result)["sessions"][0]
        assert "ghp_" not in row["title"]
        assert "\U000f0016" not in row["title"]
        assert "[redacted]" in row["title"] or row["title"].startswith("synthetic")


@pytest.mark.asyncio
async def test_all_and_session_ids_are_refused_together(import_home):
    ambiguous = await _call(
        {
            "op": "preview",
            "source": SOURCE,
            "session_ids": {SOURCE: [SESSION_ID]},
            "all": True,
        }
    )
    assert ambiguous.is_error and "never both" in _text(ambiguous)
    preview = await _call(
        {
            "op": "preview",
            "source": SOURCE,
            "session_ids": {SOURCE: [SESSION_ID]},
        }
    )
    result = await _call(
        {
            "op": "import",
            "source": SOURCE,
            "session_ids": {SOURCE: [SESSION_ID]},
            "all": True,
            "confirm": True,
            "preview_token": _details(preview)["preview_token"],
        }
    )
    assert result.is_error
    assert "never both" in _text(result)


@pytest.mark.asyncio
async def test_import_reports_the_instruction_review_path(import_home):
    home, config = import_home
    shutil.copytree(FIXTURES / "claude", home / ".claude")
    (home / ".claude" / "CLAUDE.md").write_text(
        "# Synthetic instructions\n- Use fake text only.\n", encoding="utf-8"
    )
    (home / ".claude" / "memory").mkdir()
    (home / ".claude" / "memory" / "notes.md").write_text(
        "- synthetic untethered work state\n", encoding="utf-8"
    )
    preview = await _call(
        {
            "op": "preview",
            "source": "claude",
            "session_ids": {"claude": ["sess-claude"]},
        }
    )
    assert not preview.is_error
    started = await _call(
        {
            "op": "import",
            "source": "claude",
            "session_ids": {"claude": ["sess-claude"]},
            "confirm": True,
            "preview_token": _details(preview)["preview_token"],
        }
    )
    job = JOBS.get(_details(started)["job_id"])
    assert job is not None and job.task is not None
    await job.task
    status = await _call({"op": "status", "job_id": _details(started)["job_id"]})
    review_path = _details(status)["result"]["instruction_review_path"]
    assert review_path.endswith("instructions/claude.md")
    assert Path(review_path).is_file()
    memory_path = _details(status)["result"]["memory_review_path"]
    assert memory_path.endswith("memory-review-claude.jsonl")
    assert Path(memory_path).is_file()
    assert "Instructions saved for review at" in _text(status)
    assert "Untethered memory saved for review at" in _text(status)


@pytest.mark.asyncio
async def test_discovery_and_preview_make_no_network_calls(import_home, monkeypatch):
    import socket

    def refuse(*args, **kwargs):
        raise AssertionError("harness_import must not open a network connection")

    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    assert not (await _call({"op": "sources"})).is_error
    assert not (await _call({"op": "sessions", "source": SOURCE})).is_error
    assert not (await _call({"op": "preview", "source": SOURCE})).is_error


@pytest.mark.asyncio
async def test_preview_and_sessions_strip_paths_from_titles(import_home):
    home, config = import_home
    body = home / ".omp" / "agent" / "sessions" / "--tmp--" / "omp-synthetic.jsonl"
    lines = body.read_text(encoding="utf-8").splitlines()
    lines[0] = json.dumps(
        {"type": "title", "title": "Investigate /Users/damian/secret/file.txt", "v": 1}
    )
    body.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for result in (
        await _call({"op": "preview", "source": SOURCE}),
        await _call({"op": "sessions", "source": SOURCE}),
    ):
        title = _details(result)["sessions"][0]["title"]
        assert "/Users/" not in title
        assert "<path>" in title


@pytest.mark.asyncio
async def test_cancel_in_the_queued_window_is_preserved(import_home):
    """Cancel before the task first runs must survive into import_sessions.

    This calls JOBS.cancel synchronously after start, so the event is set while
    the job is still queued. The old service cleared it at import_sessions()
    entry and imported; the fix clears only at JOBS.start().
    """
    home, config = import_home
    preview = await _call({"op": "preview", "source": SOURCE})
    started = await _call(
        {
            "op": "import",
            "source": SOURCE,
            "all": True,
            "confirm": True,
            "preview_token": _details(preview)["preview_token"],
        }
    )
    job_id = _details(started)["job_id"]
    job = JOBS.get(job_id)
    assert job is not None and job.task is not None
    cancelled = JOBS.cancel(job_id, session_key="agent-import-test")
    assert cancelled["cancelled"] is True
    await job.task
    status = await _call({"op": "status", "job_id": job_id})
    assert _details(status)["state"] == "cancelled"
    assert not (config / "sessions").exists()
