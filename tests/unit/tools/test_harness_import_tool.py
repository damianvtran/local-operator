"""Agent tool: preview-first contract, path refusal and real import smoke."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any, Callable

import pytest

from local_operator.harness.loop import AgentLoop, LoopContext
from local_operator.harness.types import (
    ChatRequest,
    CustomMessage,
    Message,
    ModelSpec,
    StreamEndEvent,
    ToolContext,
    ToolExecutionEndEvent,
    ToolResult,
)
from local_operator.harness_import import manifest
from local_operator.harness_import.jobs import JOBS
from local_operator.harness_import.service import (
    HarnessImportService,
    target_session_id,
)
from local_operator.harness_import.sources.chatgpt import ChatGPTAdapter
from local_operator.harness_import.sources.omp import OmpAdapter, encode_cwd
from local_operator.harness_import.types import ImportResult, SourceSession
from local_operator.memory import MemoryIdentity, MemoryStore
from local_operator.providers.clients import _messages_to_openai_responses
from local_operator.redaction_shapes import REDACTION_MARKER
from local_operator.session.transcript import Transcript
from local_operator.tools.harness_import_tool import _PREVIEWS, execute_harness_import
from local_operator.tools.registry import TOOL_BUILDERS
from local_operator.variables import VariableStore
from tests.unit.harness.test_loop import make_config, tool_call_delta

FIXTURES = Path(__file__).resolve().parents[1] / "harness_import" / "fixtures"
SOURCE = "omp"
SESSION_ID = "omp-synthetic"
_WIRE_HANDLE = re.compile(r"(?m)^Preview handle: (prev-[0-9a-f]{16})$")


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


async def _agent_wire(
    context: ToolContext,
    args: dict[str, Any],
    *,
    follow: Callable[[str], dict[str, Any] | None] | None = None,
    history: list[Message | CustomMessage] | None = None,
    provider_inputs: list[dict[str, Any]] | None = None,
) -> tuple[list[ToolResult], dict[str, str]]:
    # Stub the provider, not the path to it: only the actual Responses wire
    # text can drive the next call. ToolResult.details is host-only.
    tool = TOOL_BUILDERS["harness_import"](context)
    assert tool is not None
    wire: dict[str, str] = {}

    async def stream(request: ChatRequest, _signal):
        payload = _messages_to_openai_responses(request.messages, request.model, request=request)
        if provider_inputs is not None:
            provider_inputs.extend(payload)
        for item in payload:
            if item.get("type") == "function_call_output":
                output = item["output"]
                assert isinstance(output, str)
                wire[item["call_id"]] = output
        if not wire:
            step = args
        elif len(wire) == 1 and follow is not None:
            step = follow(wire["call-1"])
        else:
            step = None
        if step is None:
            yield StreamEndEvent(stop_reason="stop")
            return
        yield tool_call_delta(
            0, id=f"call-{len(wire) + 1}", name="harness_import", args=json.dumps(step)
        )
        yield StreamEndEvent(stop_reason="toolUse")

    # Exercise the same masking passes as a full session without real variables.
    variables = VariableStore(env={})
    results: list[ToolResult] = []
    async for event in AgentLoop().run(
        [*(history or ()), Message.user("Import the requested conversations")],
        LoopContext(tools=[tool], tool_context=context),
        make_config(
            stream,
            model=ModelSpec(provider="openai", model_id="gpt-4.1"),
            redact_tool_result=variables.redact,
            redact_tool_arguments=variables.redact_arguments,
        ),
        None,
    ):
        if isinstance(event, ToolExecutionEndEvent):
            results.append(event.result)
    return results, wire


async def _agent_call(context: ToolContext, args: dict[str, Any]) -> ToolResult:
    results, _ = await _agent_wire(context, args)
    (result,) = results
    return result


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


def _next_args(text: str) -> dict[str, Any]:
    match = re.search(r"(?m)^Next page: harness_import\((\{.*\})\)", text)
    assert match, text
    return json.loads(match[1])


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
    assert all(tier({"op": op}) == "read" for op in ("sources", "sessions", "preview", "status"))
    assert tier({"op": "import"}) == "write"


@pytest.mark.asyncio
async def test_sources_and_sessions_write_nothing(import_home):
    home, config = import_home
    before = sorted(path.relative_to(home) for path in home.rglob("*"))
    sources = await _call({"op": "sources"})
    assert not sources.is_error
    assert any(row["source"] == SOURCE for row in _details(sources)["sources"])
    (sessions,), wire = await _agent_wire(_context(), {"op": "sessions", "source": SOURCE})
    assert not sessions.is_error
    row = _details(sessions)["sessions"][0]
    assert row["source_id"] == SESSION_ID
    assert f'"{SESSION_ID}"' in wire["call-1"] and row["title"] in wire["call-1"]
    _assert_no_paths(wire)
    _assert_no_paths(_details(sources))
    _assert_no_paths(_details(sessions))
    after = sorted(path.relative_to(home) for path in home.rglob("*"))
    assert before == after
    assert not (config / "sessions").exists()


@pytest.mark.asyncio
async def test_session_pages_reach_every_id_in_a_large_inventory(import_home, monkeypatch):
    _, config = import_home
    # Repeat a live inventory read, including timestamp ties. A page is not a
    # cap on which opaque IDs the model can discover and select.
    rows = [
        SourceSession(
            "omp", f"fixture-{i:04d}", Path(f"/foreign/session-{i}.jsonl"), title=f"Row {i}"
        )
        for i in reversed(range(1207))
    ]

    async def inventory(_service, source, *, include_subagents=False, browse=False):
        assert source == SOURCE and include_subagents and browse
        return list(rows)

    monkeypatch.setattr(HarnessImportService, "list_sessions", inventory)
    args: dict[str, Any] = {"op": "sessions", "source": SOURCE, "include_subagents": True}
    first = await _call(args)
    assert "showing 1–20 of 1207" in first.text
    assert _next_args(first.text) == {**args, "offset": 20, "limit": 20}
    assert len(_details(first)["sessions"]) == 20

    args["limit"] = 100
    ids: list[str] = []
    pages = 0
    while True:
        result = await _call(args)
        pages += 1
        seen = re.findall(r'^- "(fixture-[0-9]+)":', result.text, re.MULTILINE)
        assert 0 < len(seen) <= 100 and "/foreign/" not in result.text
        assert seen == [row["source_id"] for row in _details(result)["sessions"]]
        ids.extend(seen)
        if "Next page:" not in result.text:
            break
        args = _next_args(result.text)
        assert args["offset"] == len(ids) and args["include_subagents"] is True
    assert pages == 13 and "showing 1201–1207 of 1207" in result.text
    assert ids == [f"fixture-{i:04d}" for i in range(1207)]
    assert not list(config.iterdir())


@pytest.mark.parametrize("page", [{"offset": -1}, {"limit": 0}, {"limit": 101}])
@pytest.mark.asyncio
async def test_session_page_bounds_refuse_invalid_reads(import_home, page):
    result = await _call({"op": "sessions", "source": SOURCE, **page})
    assert result.is_error and "invalid arguments" in result.text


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
    assert "imported: 0; resumed: 0; skipped (already imported): 1" in second_status.text
    assert _sha(source) == before_hash


@pytest.mark.parametrize("allow", [True, False], ids=["approve", "deny"])
@pytest.mark.asyncio
async def test_agent_import_follows_token_from_openai_responses_wire(import_home, allow):
    home, config = import_home
    _two_sources(home)
    selector = {"sources": ["omp", "claude"], "all": True, "include_memory": False}
    approvals: list[str] = []

    async def approve(name: str, _summary: str) -> bool:
        approvals.append(name)
        assert not JOBS.jobs and not list(config.iterdir())
        return allow

    def follow(preview: str) -> dict[str, Any] | None:
        assert not approvals and not JOBS.jobs
        token = _WIRE_HANDLE.search(preview)
        if token is not None:
            return dict(op="import", confirm=True, preview_token=token[1], **selector)
        return None

    owner = ToolContext(cwd=str(home), session_id="wire-import-test", request_approval=approve)
    results, wire = await _agent_wire(owner, {"op": "preview", **selector}, follow=follow)
    assert len(results) == 2 and approvals == ["harness_import"], wire
    assert set(wire) == {"call-1", "call-2"}
    if not allow:
        assert results[1].is_error and "User denied approval" in wire["call-2"]
        assert not JOBS.jobs and not list(config.iterdir())
        return

    job_id = re.search(r"\bimp-[0-9a-f]{12}\b", wire["call-2"])
    assert job_id and not results[1].is_error, wire["call-2"]
    job = JOBS.get(job_id[0], session_key=owner.session_id)
    assert job is not None and job.task is not None
    await job.task
    assert len(JOBS.jobs) == 1
    for source, source_id, summary in (
        ("claude", "sess-claude", "SUMMARY TWO: synthetic later work"),
        ("omp", SESSION_ID, "OMP SUMMARY"),
    ):
        history = Transcript(config / "sessions" / target_session_id(source, source_id))
        compaction, *messages = history.build_llm_history()
        assert isinstance(compaction, CustomMessage) and compaction.details["summary"] == summary
        assert any(isinstance(message, Message) and message.role == "user" for message in messages)


@pytest.mark.asyncio
async def test_agent_loop_one_chatgpt_approval_imports_only_previewed_ids(import_home):
    home, config = import_home
    inbox = config / "imports" / "inbox" / "chatgpt"
    inbox.mkdir(parents=True)
    fixture = FIXTURES / "chatgpt" / "conversations-000.json"
    shard = inbox / fixture.name
    shutil.copyfile(fixture, shard)
    selector = {"source": "chatgpt", "all": True, "include_memory": False}
    approvals: list[str] = []
    late_shard = inbox / "conversations-001.json"

    async def approve(name: str, summary: str) -> bool:
        assert name == "harness_import"
        approvals.append(summary)
        assert not JOBS.jobs and not (config / "sessions").exists()
        # An arrival after preview must not expand a source-scoped approval.
        late = json.loads(shard.read_bytes())[1]
        late["conversation_id"] = "late-paper"
        late_shard.write_text(json.dumps([late]), encoding="utf-8")
        return True

    def follow(preview: str) -> dict[str, Any]:
        assert not approvals and not JOBS.jobs
        token = _WIRE_HANDLE.search(preview)
        assert token and "2 matched session(s)" in preview
        assert "Alternate branches omitted" in preview and "SUMMARY MARKER" not in preview
        return dict(op="import", confirm=True, preview_token=token[1], **selector)

    owner = ToolContext(cwd=str(home), session_id="chatgpt-wire-test", request_approval=approve)
    results, wire = await _agent_wire(owner, {"op": "preview", **selector}, follow=follow)
    assert len(approvals) == 1 and "2 selected: ChatGPT" in approvals[0]
    assert "omp" not in approvals[0] and "Paper shapes" not in approvals[0]
    assert len(results) == 2 and not results[1].is_error, wire
    job_id = await _wait_for_job(results[1])
    status = await _agent_call(owner, {"op": "status", "job_id": job_id})
    assert len(JOBS.jobs) == 1 and "imported: 2" in status.text
    rows = _details(status)["result"]["sessions"]
    assert {(row["source"], row["source_id"]) for row in rows} == {
        ("chatgpt", "paper-fold"),
        ("chatgpt", "paper-cut"),
    }
    assert {path.name for path in (config / "sessions").iterdir()} == {
        target_session_id("chatgpt", "paper-fold"),
        target_session_id("chatgpt", "paper-cut"),
    }
    fold = Transcript(config / "sessions" / target_session_id("chatgpt", "paper-fold"))
    assert [msg.text for msg in fold.build_llm_history() if isinstance(msg, Message)] == [
        "How do I fold this?",
        "Fold **once** (`a < b`).",
    ]
    assert shard.read_bytes() == fixture.read_bytes()


@pytest.mark.asyncio
async def test_agent_loop_binds_staged_content_but_imports_unchanged_sibling(
    import_home, monkeypatch
):
    home, config = import_home
    inbox = config / "imports" / "inbox" / "chatgpt"
    inbox.mkdir(parents=True)
    shard = inbox / "conversations.json"
    fold, cut = json.loads((FIXTURES / "chatgpt" / "conversations-000.json").read_bytes())
    promoted = {**cut, "conversation_id": "promoted", "current_node": "missing"}
    unchanged = {**cut, "conversation_id": "unchanged"}
    records = [fold, promoted, unchanged]
    shard.write_text(json.dumps(records), encoding="utf-8")
    initial_digests = {hashlib.sha256(json.dumps(row).encode()).hexdigest() for row in records}
    selector = {"source": "chatgpt", "all": True, "include_memory": True}
    memory_cohorts: list[set[str]] = []
    real_read_memory = ChatGPTAdapter.read_memory

    def observe_memory(adapter, sessions):
        memory_cohorts.append({row.source_id for row in sessions})
        return real_read_memory(adapter, sessions)

    monkeypatch.setattr(ChatGPTAdapter, "read_memory", observe_memory)
    restaged_marker = "SYNTHETIC_UNAPPROVED_REPLAY"
    approvals: list[str] = []

    async def approve(_name: str, summary: str) -> bool:
        assert not JOBS.jobs and not (config / "sessions").exists()
        approvals.append(summary)
        # A same-ID rewrite AND an unsupported -> full change while the card
        # is open must both fail, without pinning the whole shard's identity.
        fold["mapping"]["active-answer"]["message"]["metadata"]["model_dil_v2"][
            "fallbackMarkdown"
        ] = restaged_marker
        promoted["current_node"] = cut["current_node"]
        shard.write_text(json.dumps(list(reversed(records))), encoding="utf-8")
        return True

    def follow(preview: str) -> dict[str, Any]:
        token = _WIRE_HANDLE.search(preview)
        assert token and "3 matched session(s)" in preview and "1 matched without" in preview
        assert not approvals and not (config / "sessions").exists()
        return dict(op="import", confirm=True, preview_token=token[1], **selector)

    owner = ToolContext(cwd=str(home), session_id="restaging-wire", request_approval=approve)
    results, wire = await _agent_wire(owner, {"op": "preview", **selector}, follow=follow)
    assert len(results) == 2 and len(approvals) == 1 and "3 selected: ChatGPT" in approvals[0]
    job_id = await _wait_for_job(results[1])
    status_results, status_wire = await _agent_wire(owner, {"op": "status", "job_id": job_id})
    (status,) = status_results
    reported = _details(status)["result"]
    assert memory_cohorts == [{"paper-fold", "promoted", "unchanged"}, {"unchanged"}]
    assert {row["source_id"]: row["outcome"] for row in reported["sessions"]} == {
        "paper-fold": "failed",
        "promoted": "failed",
        "unchanged": "imported",
    }
    assert {
        row["session_id"]
        for row in reported["warnings"]
        if row["code"] == "snapshot_changed_since_preview"
    } == {"paper-fold", "promoted"}
    assert {p.name for p in (config / "sessions").iterdir()} == {
        target_session_id("chatgpt", "unchanged")
    }
    public = json.dumps([_details(results[0]), wire, status_wire, reported])
    assert restaged_marker not in public
    final_digests = {hashlib.sha256(json.dumps(row).encode()).hexdigest() for row in records}
    assert all(digest not in public for digest in initial_digests | final_digests)
    assert "snapshot_digest" not in public and "snapshot_identities" not in public
    assert json.loads(shard.read_bytes()) == list(reversed(records))


@pytest.mark.asyncio
async def test_agent_import_replays_only_visible_redacted_chatgpt_text(import_home):
    home, config = import_home
    inbox = config / "imports" / "inbox" / "chatgpt"
    inbox.mkdir(parents=True)
    shard = inbox / "conversations.json"
    raw = json.loads((FIXTURES / "chatgpt" / "conversations-000.json").read_bytes())[0]
    nodes = raw["mapping"]
    assignment_value = "Z" * 40  # Synthetic shape, not a real credential.
    nodes["prompt"]["message"]["content"]["parts"] = [
        "Line one.\nLine two.\nOPENAI_API_",
        {"content_type": "text", "text": "KEY=" + assignment_value[:19]},
        assignment_value[19:] + "\n\nOrdinary ",
        "multipart text.",
    ]
    answer = nodes["active-answer"]["message"]
    answer["channel"] = "final"
    answer["metadata"]["model_dil_v2"]["fallbackMarkdown"] = " \n "
    answer["content"]["parts"] = ["Plain answer.\n", "Emoji: \ud83d", "\ude00; lone: \ud800"]
    private_markers = ("SYNTH_PRIVATE_ANALYSIS", "SYNTH_AMBIGUOUS_CHANNEL")
    for node, parent, channel, text in (
        ("commentary", "active-answer", "commentary", "Visible commentary."),
        ("ambiguous", "commentary", "scratchpad", private_markers[1]),
        ("analysis-leaf", "ambiguous", "analysis", private_markers[0]),
    ):
        nodes[node] = {
            "id": node,
            "parent": parent,
            "message": {
                "author": {"role": "assistant"},
                "recipient": "all",
                "channel": channel,
                "content": {"content_type": "text", "parts": [text]},
            },
        }
    raw["current_node"] = "analysis-leaf"
    shard.write_text(json.dumps([raw]), encoding="utf-8")
    before = _sha(shard)
    selector = {"source": "chatgpt", "all": True, "include_memory": False}
    approvals: list[str] = []

    async def approve(_name: str, summary: str) -> bool:
        assert not JOBS.jobs and not (config / "sessions").exists()
        approvals.append(summary)
        return True

    def follow(preview: str) -> dict[str, Any]:
        token = _WIRE_HANDLE.search(preview)
        assert token and not approvals
        return dict(op="import", confirm=True, preview_token=token[1], **selector)

    owner = ToolContext(cwd=str(home), session_id="visible-replay", request_approval=approve)
    results, wire = await _agent_wire(owner, {"op": "preview", **selector}, follow=follow)
    assert len(results) == 2 and len(approvals) == 1
    job_id = await _wait_for_job(results[1])
    target = config / "sessions" / target_session_id("chatgpt", "paper-fold")
    history = Transcript(target).build_llm_history()
    turns = [(message.role, message.text) for message in history if isinstance(message, Message)]
    assert turns == [
        (
            "user",
            f"Line one.\nLine two.\nOPENAI_API_KEY={REDACTION_MARKER}\n\nOrdinary multipart text.",
        ),
        ("assistant", "Plain answer.\nEmoji: 😀; lone: �"),
        ("assistant", "Visible commentary."),
    ]
    receipt = manifest.read_manifest(target)
    assert receipt is not None and receipt["active_leaf_source_id"] == "analysis-leaf"
    assert receipt["active_branch_source_ids"][:4] == [
        "analysis-leaf",
        "ambiguous",
        "commentary",
        "active-answer",
    ]
    # Exercise actual provider serialization of the imported native history,
    # not only the masked report returned by the tool.
    provider_inputs: list[dict[str, Any]] = []
    status_results, status_wire = await _agent_wire(
        owner, {"op": "status", "job_id": job_id}, history=history, provider_inputs=provider_inputs
    )
    assert _details(status_results[0])["result"]["redactions"] == 1
    native = b"".join(path.read_bytes() for path in target.iterdir() if path.is_file())
    wire_text = json.dumps([wire, status_wire, provider_inputs], ensure_ascii=False)
    assert "Visible commentary." in wire_text and "Emoji: 😀; lone: �" in wire_text
    assert REDACTION_MARKER in wire_text
    for marker in (*private_markers, assignment_value[:19], assignment_value[19:]):
        assert marker not in wire_text and marker.encode() not in native
    assert _sha(shard) == before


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
    summary = cards[0][1]
    assert "2 selected: Claude Code, omp" in summary
    assert "include_memory=false" in summary and "include_instructions=false" in summary
    assert "Synthetic" not in summary and "compaction" not in summary
    assert not JOBS.jobs and not list(config.iterdir())

    async def approve_invalid(name: str, summary: str) -> bool:
        # A copied token never reveals the owner's preview on the native card.
        assert "Claude Code" not in summary and "2 selected" not in summary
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
async def test_agent_antigravity_mixed_batch_has_one_approval_and_auditable_outcomes(import_home):
    home, config = import_home
    conversation = "ab13ebf9-0cba-4100-8142-c61503f6c587"
    gemini = home / ".gemini"

    def journal(product, sid):
        path = gemini / product / "brain" / sid / ".system_generated" / "logs" / "transcript.jsonl"
        path.parent.mkdir(parents=True)
        return path

    app = journal("antigravity", conversation)
    shutil.copyfile(FIXTURES / "antigravity" / "antigravity-native.jsonl", app)
    cli = journal("antigravity-cli", conversation)
    cli.write_bytes(app.read_bytes() + b'{"truncated":')
    missing = "ab13ebf9-0cba-4100-8142-c61503f6c588"
    journal("antigravity-ide", missing)
    omp = home / ".omp" / "agent" / "sessions" / "--tmp--" / f"{SESSION_ID}.jsonl"
    shared_source_id = f"app:{conversation}"
    omp.write_bytes(omp.read_bytes().replace(SESSION_ID.encode(), shared_source_id.encode()))
    before = {path: _sha(path) for path in (app, cli, omp)}
    selector = {"sources": ["omp", "antigravity"], "all": True, "include_memory": False}
    cards: list[tuple[str, str]] = []

    async def approve(name: str, summary: str) -> bool:
        cards.append((name, summary))
        assert not JOBS.jobs and not list(config.iterdir())
        return True

    def follow(preview: str) -> dict[str, Any]:
        assert not cards
        assert "antigravity_malformed_json: line 10" in preview
        assert "antigravity_transcript_missing" in preview
        assert "antigravity_media_omitted" in preview
        token = _WIRE_HANDLE.search(preview)
        assert token
        return dict(op="import", confirm=True, preview_token=token[1], **selector)

    owner = ToolContext(cwd=str(home), session_id="antigravity-wire-test", request_approval=approve)
    (preview, started), wire = await _agent_wire(
        owner, {"op": "preview", **selector}, follow=follow
    )
    assert not preview.is_error and not started.is_error, wire
    assert len(cards) == 1 and cards[0][0] == "harness_import"
    assert "4 selected: Antigravity, omp" in cards[0][1]
    job_id = await _wait_for_job(started)
    status = await _agent_call(owner, {"op": "status", "job_id": job_id})
    assert len(cards) == 1
    assert "imported: 2" in status.text and "unavailable: 2" in status.text
    result = _details(status)["result"]
    rows = {(row["source"], row["source_id"]): row for row in result["sessions"]}
    imported = rows[("antigravity", shared_source_id)]
    assert imported["outcome"] == "imported" and imported["tool_calls"] == 3
    assert "image_blob_missing" in imported["warnings"]
    omp_row = rows[("omp", shared_source_id)]
    assert omp_row["outcome"] == "imported"
    assert imported["target_session_id"] != omp_row["target_session_id"]
    assert rows[("antigravity", f"cli:{conversation}")]["outcome"] == "metadata_only"
    assert rows[("antigravity", f"ide:{missing}")]["warnings"] == ["antigravity_transcript_missing"]
    assert str(gemini) not in json.dumps(result) and "file:///" not in status.text

    # Resume the persisted target in the real loop. The stream only renders
    # the provider wire locally; historical tool calls must not execute.
    directory = config / "sessions" / imported["target_session_id"]
    transcript = Transcript(directory)
    history = transcript.build_llm_history()
    assert len(history) == 8
    resumed_requests: list[list[dict[str, Any]]] = []

    async def resume_stream(request: ChatRequest, _signal):
        resumed_requests.append(
            _messages_to_openai_responses(request.messages, request.model, request=request)
        )
        yield StreamEndEvent(stop_reason="stop")

    async for event in AgentLoop().run(
        [Message.user("Continue from the imported sample")],
        LoopContext(messages=history),
        make_config(resume_stream, model=ModelSpec(provider="openai", model_id="gpt-4.1")),
        None,
    ):
        assert not isinstance(event, ToolExecutionEndEvent)
    (resumed_wire,) = resumed_requests
    calls = [item["call_id"] for item in resumed_wire if item.get("type") == "function_call"]
    results = [
        item["call_id"] for item in resumed_wire if item.get("type") == "function_call_output"
    ]
    assert calls == results == ["call_ag_1_0", "call_ag_1_1", "call_ag_6_0"]
    replay = json.dumps(resumed_wire)
    assert "Check the sample drawing." in replay and "Continue from the imported sample" in replay
    assert "Checkpoint recorded." not in replay and "Synthetic ambient metadata" not in replay
    assert {path: _sha(path) for path in before} == before


@pytest.mark.asyncio
async def test_missing_ids_are_reported_and_never_widen_selection(import_home):
    home, config = import_home
    _, omp = _two_sources(home)
    selector = {"session_ids": {"claude": ["sess-claude"], "omp": [SESSION_ID, "old-id"]}}
    approvals: list[str] = []

    async def approve(name: str, _summary: str) -> bool:
        approvals.append(name)
        assert not JOBS.jobs and not (config / "sessions").exists()
        body = omp.read_bytes()
        # A missing requested ID appears INSIDE the approval window, and a
        # different ID replaces the approved omp row at the same path.
        omp.with_name("late.jsonl").write_bytes(body.replace(b"omp-synthetic", b"old-id"))
        omp.write_bytes(body.replace(b"omp-synthetic", b"different-id"))
        assert {
            row.source_id for row in await HarnessImportService(config).list_sessions("omp")
        } == {
            "old-id",
            "different-id",
        }
        return True

    owner = ToolContext(cwd=str(home), session_id="agent-import-test", request_approval=approve)
    (_,), wire = await _agent_wire(owner, {"op": "preview", **selector})
    text = wire["call-1"]
    assert "2 matched session(s)" in text and "Unavailable: 1 (1 missing requested ID" in text
    assert 'Warning session_not_found (omp "old-id")' in text
    handle = _WIRE_HANDLE.search(text)
    assert handle and not approvals
    job_id = await _wait_for_job(
        await _agent_call(
            owner, {"op": "import", **selector, "confirm": True, "preview_token": handle[1]}
        )
    )
    args = {"op": "status", "job_id": job_id, "limit": 1}
    (_,), wire = await _agent_wire(owner, args)
    text = wire["call-1"]
    assert "Approved: 2; imported: 1; resumed: 0; skipped (already imported): 0;" in text
    assert "failed: 0; unavailable: 1 (1 missing, 0 without an importable transcript)" in text
    assert "not processed: 0" in text
    assert 'Warning session_not_found (omp "omp-synthetic")' in text
    assert "old-id" not in text and "different-id" not in text
    assert "1 warning(s), 1 session outcome(s)" in text and "imported: claude" not in text
    _assert_no_paths(text)
    (_,), next_wire = await _agent_wire(owner, _next_args(text))
    destination = target_session_id("claude", "sess-claude")
    assert f'imported: claude "sess-claude" → {destination}' in next_wire["call-1"]
    assert "Next page:" not in next_wire["call-1"] and approvals == ["harness_import"]
    assert [path.name for path in (config / "sessions").iterdir()] == [destination]


@pytest.mark.asyncio
async def test_preview_warning_pages_use_the_same_owned_snapshot(import_home):
    home, config = import_home
    owner = _context()
    args = {
        "op": "preview",
        "session_ids": {SOURCE: [SESSION_ID, "absent-1", "absent-2"]},
        "limit": 1,
    }
    (_,), wire = await _agent_wire(owner, args)
    first = wire["call-1"]
    token = _WIRE_HANDLE.search(first)
    assert token and 'Warning session_not_found (omp "absent-1")' in first
    assert "absent-2" not in first and "showing 1–1 of 3" in first
    assert _next_args(first) == {"op": "preview", "offset": 1, "limit": 1}
    page = {**_next_args(first), "preview_token": token[1]}
    outsider = owner.model_copy(update={"session_id": "different-owner"})
    assert (await _agent_call(outsider, page)).is_error

    omp = next((home / ".omp").rglob("*.jsonl"))
    omp.with_name("absent-2.jsonl").write_bytes(
        omp.read_bytes().replace(b"omp-synthetic", b"absent-2")
    )
    assert {row.source_id for row in await HarnessImportService(config).list_sessions(SOURCE)} == {
        SESSION_ID,
        "absent-2",
    }
    (_,), wire = await _agent_wire(owner, page)
    second = wire["call-1"]
    assert 'Warning session_not_found (omp "absent-2")' in second and "absent-1" not in second
    (_,), wire = await _agent_wire(owner, {**_next_args(second), "preview_token": token[1]})
    assert "preview_counts_estimated" in wire["call-1"] and "Next page:" not in wire["call-1"]
    assert len(_PREVIEWS) == 1 and not JOBS.jobs and not list(config.iterdir())


@pytest.mark.asyncio
async def test_metadata_only_row_is_unavailable_not_imported(import_home, monkeypatch):
    home, config = import_home
    real_listing = OmpAdapter.list_sessions

    def with_metadata(adapter, *, include_subagents=False):
        return [
            *real_listing(adapter, include_subagents=include_subagents),
            SourceSession(
                "omp",
                "metadata-fixture",
                home / "not-a-transcript",
                availability="metadata_only",
                warnings=["body unavailable"],
            ),
        ]

    monkeypatch.setattr(OmpAdapter, "list_sessions", with_metadata)
    scope = {"source": SOURCE, "all": True, "include_memory": False}
    preview = await _call({"op": "preview", **scope})
    assert "2 matched session(s)" in preview.text
    assert "Unavailable: 1 (0 missing requested ID(s), 1 matched without" in preview.text
    assert 'Warning session_warning (omp "metadata-fixture"): body unavailable' in preview.text
    job_id = await _wait_for_job(
        await _call(
            {
                "op": "import",
                **scope,
                "confirm": True,
                "preview_token": _details(preview)["preview_token"],
            }
        )
    )
    (_,), wire = await _agent_wire(_context(), {"op": "status", "job_id": job_id})
    text = wire["call-1"]
    assert "Approved: 2; imported: 1;" in text
    assert "failed: 0; unavailable: 1 (0 missing, 1 without an importable transcript)" in text
    assert "not processed: 0" in text
    assert '- metadata_only: omp "metadata-fixture"' in text
    assert sorted(path.name for path in (config / "sessions").iterdir()) == [
        target_session_id(SOURCE, SESSION_ID)
    ]


@pytest.mark.asyncio
async def test_terminal_status_sanitizes_foreign_warning_text(import_home, monkeypatch):
    _, config = import_home
    credential_shape = "ghp_" + "A" * 36

    def fail_read(_adapter, _session):
        raise OSError(
            f"Body unreadable '/scratch/foreign home/conversation.jsonl' {credential_shape}\n\u202e"
        )

    monkeypatch.setattr(OmpAdapter, "read_session", fail_read)
    scope = {"source": SOURCE, "all": True, "include_memory": False}
    preview = await _call({"op": "preview", **scope})
    job_id = await _wait_for_job(
        await _call(
            {
                "op": "import",
                **scope,
                "confirm": True,
                "preview_token": _details(preview)["preview_token"],
            }
        )
    )
    (result,), wire = await _agent_wire(_context(), {"op": "status", "job_id": job_id})
    text = wire["call-1"]
    assert "Approved: 1; imported: 0; resumed: 0; skipped (already imported): 0;" in text
    assert "failed: 1; unavailable: 0" in text
    assert "1 warning(s), 1 session outcome(s)" in text
    diagnostic = 'Warning import_failed (omp "omp-synthetic"): OSError: Body unreadable <path>'
    assert f"{diagnostic} {REDACTION_MARKER}" in text
    for public in (text, repr(_details(result))):
        assert all(
            marker not in public for marker in ("/scratch/", "foreign home", "ghp_", "\u202e")
        )
    assert 'failed: omp "omp-synthetic" →' not in text
    assert not list((config / "sessions").iterdir())


@pytest.mark.asyncio
async def test_one_approval_imports_only_selected_claude_project_memory(import_home):
    home, config = import_home
    first, _ = _two_sources(home)
    root = first.parents[2]
    other = root / "projects" / "other"
    unselected = root / "projects" / "unselected"
    mock_token = "-".join(("synthetic", "example", "731"))
    private_path = config / "secrets" / "synthetic-private"
    for project in (first.parent, other, unselected):
        (project / "memory").mkdir(parents=True)

    # All the new transcripts claim the same, unselected cwd. Only the
    # canonical parent directory has authority to pick an auto-memory store.
    def add_session(project: Path, sid: str) -> None:
        record = {
            "sessionId": sid,
            "type": "user",
            "uuid": sid,
            "cwd": str(unselected),
            "message": {"role": "user", "content": "Synthetic conversation"},
        }
        (project / f"{sid}.jsonl").write_text(json.dumps(record) + "\n")

    add_session(first.parent, "same-project")
    add_session(other, "other-project")
    add_session(unselected, "not-selected")
    (root / "settings.json").write_text(
        json.dumps({"autoMemoryDirectory": str(unselected / "memory")})
    )
    unselected_note = unselected / "memory" / "notes.md"
    unselected_note.write_text("Unselected fixture uses a nacre key.\n")
    (other / "memory" / "escaped.md").symlink_to(unselected_note)
    (first.parent / "memory" / "notes.md").write_text(
        "Shared fixture uses a spruce latch.\n\n"
        f"DEMO_API_TOKEN={mock_token}\n\n"
        f"Private locator: {private_path}\n"
    )
    (other / "memory" / "MEMORY.md").write_text(
        "- [Unselected address](../../unselected/memory/notes.md)\n"
        "- [Topic details](notes.md) — travel and materials\n"
        "- The fixture's audit uses a papaya stamp.\n"
    )
    (other / "memory" / "notes.md").write_text(
        "---\nname: Other fixture\ntype: user\n---\n"
        "The other fixture uses a zircon hinge.\n\n"
        "```sh\nSYNTHETIC_COMMAND_THAT_MUST_NOT_BE_MEMORY\n```\n"
    )
    before = {
        path: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in root.rglob("*")
        if path.is_file()
    }
    cards: list[str] = []

    async def approve(name: str, summary: str) -> bool:
        assert name == "harness_import" and not JOBS.jobs and not list(config.iterdir())
        cards.append(summary)
        return True

    owner = ToolContext(cwd=str(home), session_id="agent-import-test", request_approval=approve)
    selector = {
        "session_ids": {"claude": ["sess-claude", "same-project", "other-project"]},
        "include_instructions": False,
    }
    preview = await _agent_call(owner, {"op": "preview", **selector})
    assert not preview.is_error and not cards
    assert _details(preview)["total_sessions"] == 3
    assert _details(preview)["total_memory_records"] == 3
    assert _details(preview)["projected_global_tokens"] == 0
    job_id = await _wait_for_job(
        await _agent_call(
            owner,
            {
                "op": "import",
                **selector,
                "confirm": True,
                "preview_token": _details(preview)["preview_token"],
            },
        )
    )
    status = await _agent_call(owner, {"op": "status", "job_id": job_id})
    (card,) = cards
    assert "3 selected: Claude Code" in card and "include_memory=true" in card
    assert len(JOBS.jobs) == 1
    assert "Approved: 3; imported: 3" in status.text
    assert "Untethered memory saved for review" in status.text
    result = _details(status)["result"]
    assert (result["state"], result["memory_imported"], result["memory_skipped"]) == ("done", 2, 1)
    assert {row["source_id"] for row in result["sessions"]} == set(
        selector["session_ids"]["claude"]
    )
    review_path = Path(result["memory_review_paths"]["claude"])
    assert review_path == config / "imports" / "memory-review-claude.jsonl"
    (review,) = [json.loads(line) for line in review_path.read_text().splitlines()]
    assert (
        "spruce latch" in review["body"] and review["reason"] == "work_state_without_target_session"
    )
    assert mock_token not in repr(review) and str(private_path) not in repr(review)
    assert "nacre key" not in repr(review)

    for row in result["sessions"]:
        target = row["target_session_id"]
        bank = MemoryStore(config, MemoryIdentity(session_id=target), config / "sessions" / target)
        hits = bank.search("fixture", scope="session")
        if row["source_id"] == "other-project":
            assert {hit["body"] for hit in hits} == {
                "The other fixture uses a zircon hinge.",
                "The fixture's audit uses a papaya stamp.",
            }
        else:
            assert not hits
        assert not bank.search("fixture", scope="global")
    assert {
        path: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in root.rglob("*")
        if path.is_file()
    } == before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mutation", ["replacement", "duplicate", "same-name", "ambiguous-preview", "shared-claim"]
)
async def test_approved_claude_memory_refuses_only_the_changed_project(import_home, mutation: str):
    home, config = import_home
    projects = home / ".claude" / "projects"
    original = projects / "a-original-project"
    unexpected = projects / "z-unexpected-project"
    stable = projects / "stable-project"
    sid = "selected-fixture"
    stable_id = "stable-fixture"

    def add_project(project: Path, session_id: str, memory: str) -> None:
        target = project / "memory"
        target.mkdir(parents=True)
        (target / "note.md").write_text(memory)
        (project / f"{session_id}.jsonl").write_text(
            json.dumps(
                {
                    "type": "user",
                    "sessionId": session_id,
                    "uuid": session_id,
                    "message": {"role": "user", "content": f"Fixture transcript from {memory}"},
                }
            )
            + "\n"
        )

    add_project(original, sid, "The fixture uses an amber clamp.")
    add_project(stable, stable_id, "The fixture uses a lilac seal.")
    ids = [sid, stable_id]
    if mutation == "shared-claim":
        sibling = "shared-project-fixture"
        original_jsonl = (original / f"{sid}.jsonl").read_text()
        (original / f"{sibling}.jsonl").write_text(original_jsonl.replace(sid, sibling))
        ids.append(sibling)
    if mutation == "ambiguous-preview":
        add_project(unexpected, sid, "The fixture uses a plum panel.")
    cards: list[str] = []

    def source_snapshot() -> dict[Path, tuple[str, int]]:
        return {
            path: (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
            for path in projects.rglob("*")
            if path.is_file()
        }

    after_approval: dict[Path, tuple[str, int]] = {}

    async def approve(name: str, summary: str) -> bool:
        assert name == "harness_import" and not JOBS.jobs and not list(config.iterdir())
        cards.append(summary)
        if mutation in ("replacement", "same-name"):
            original.rename(home / "displaced-synthetic-project")
        if mutation == "shared-claim":
            (original / f"{sid}.jsonl").rename(home / "displaced-synthetic-transcript.jsonl")
        if mutation != "ambiguous-preview":
            target = original if mutation == "same-name" else unexpected
            add_project(target, sid, "The fixture uses a plum panel.")
        after_approval.update(source_snapshot())
        return True

    context = ToolContext(cwd=str(home), session_id="claude-pin-test", request_approval=approve)
    selector = {"session_ids": {"claude": ids}}
    previews, preview_wire = await _agent_wire(context, {"op": "preview", **selector})
    (preview,) = previews
    assert not preview.is_error and not cards
    details = _details(preview)
    ambiguous = mutation in ("ambiguous-preview", "duplicate")
    assert details["total_memory_records"] == (1 if mutation == "ambiguous-preview" else 2)
    if mutation == "ambiguous-preview":
        assert "multiple projects claim this session" in preview_wire["call-1"]
    job_id = await _wait_for_job(
        await _agent_call(
            context,
            {
                "op": "import",
                **selector,
                "confirm": True,
                "preview_token": details["preview_token"],
            },
        )
    )
    statuses, status_wire = await _agent_wire(context, {"op": "status", "job_id": job_id})
    (status,) = statuses
    assert not status.is_error and len(cards) == 1 and len(JOBS.jobs) == 1
    result = _details(status)["result"]
    assert result["state"] == "done" and result["memory_imported"] == 1
    assert not result["memory_review_paths"]
    code = "ambiguous" if ambiguous else "changed"
    assert any(
        warning["session_id"] == sid and warning["code"] == f"claude_project_memory_{code}"
        for warning in result["warnings"]
    )
    assert "Claude project memory omitted" in status_wire["call-1"]
    exposed = repr((details, preview_wire, cards, result, status_wire))
    assert "claude_project_pins" not in exposed
    for project in original, unexpected, stable:
        assert project.name not in exposed
        assert hashlib.sha256(project.name.encode()).hexdigest()[:24] not in exposed
    for row in result["sessions"]:
        target_id = row["target_session_id"]
        if not target_id:
            continue
        bank = MemoryStore(
            config, MemoryIdentity(session_id=target_id), config / "sessions" / target_id
        )
        bodies = {hit["body"] for hit in bank.search("fixture", scope="session")}
        assert bodies == (
            {"The fixture uses a lilac seal."} if row["source_id"] == stable_id else set()
        )
        assert not bank.search("fixture", scope="global")
    assert any(
        row["source_id"] == stable_id and row["target_session_id"] for row in result["sessions"]
    )
    assert source_snapshot() == after_approval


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
        _assert_no_paths(result.text)
    assert "Investigate <path>" in result.text


@pytest.mark.asyncio
@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("quote", ['"', "'"])
async def test_clipped_quoted_paths_never_reveal_their_suffix(import_home, native, quote):
    home, _ = import_home
    path = home / ".omp" / "agent" / "sessions" / "--tmp--" / "omp-synthetic.jsonl"
    heading = (
        f"Trace {quote}/synthetic/Shared Files/Private folder/"
        + "boats " * 20
        + f"drawing.txt{quote}"
    )
    rows = [
        dict(type="session", version=2, id=SESSION_ID),
        dict(
            type="message",
            id="u",
            message=dict(role="user", content="Hello" if native else heading),
        ),
    ]
    if native:
        rows.insert(0, dict(type="title", title=heading))
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    for op in ("sessions", "preview"):
        result = await _call({"op": op, "source": SOURCE})
        assert _details(result)["sessions"][0]["title"] == "Trace <path>"
        for private in ("synthetic/", "Files/", "Private folder", "boats"):
            assert private not in result.text and private not in repr(result.details)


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
