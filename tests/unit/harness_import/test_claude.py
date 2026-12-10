"""Claude adapter: segments, boundaries, branch policy and replay semantics."""

from __future__ import annotations

import json
import os

import pytest

from local_operator.harness.types import CustomMessage, Message
from local_operator.harness_import.service import HarnessImportService
from local_operator.harness_import.sources import claude_project_memory
from local_operator.harness_import.sources.claude import ClaudeAdapter
from local_operator.harness_import.types import ImportRequest
from local_operator.memory import MemoryIdentity, MemoryStore
from local_operator.session.transcript import Transcript

SOURCE = "claude"
SESSION_ID = "sess-claude"


@pytest.mark.asyncio
async def test_claude_two_boundaries_emit_every_segment(claude_store):
    home, config = claude_store
    service = HarnessImportService(config)
    sessions = await service.list_sessions(SOURCE)
    assert [row.source_id for row in sessions] == [SESSION_ID]
    assert sessions[0].compaction_count == 2
    assert sessions[0].title == "Synthetic Claude session"

    result = await service.import_sessions(
        ImportRequest(sources=[SOURCE], session_ids={SOURCE: [SESSION_ID]})
    )
    row = result.sessions[0]
    assert row.outcome == "imported"
    assert row.compactions == 2
    assert row.messages == 8
    assert row.tool_calls == 1
    assert row.tool_results == 1

    target = config / "sessions" / row.target_session_id
    transcript = Transcript(target)
    entries = transcript.entries()
    compactions = [entry for entry in entries if entry.type == "compaction"]
    assert len(compactions) == 2
    assert [entry.payload["summary"] for entry in compactions] == [
        "SUMMARY ONE: synthetic earlier work",
        "SUMMARY TWO: synthetic later work",
    ]
    assert [entry.payload["tokens_before"] for entry in compactions] == [1234, 2345]

    by_id = {entry.id: entry for entry in entries}
    latest_anchor = compactions[-1].payload["first_kept_entry_id"]
    anchor_entry = by_id[latest_anchor]
    assert anchor_entry.type == "message"
    assert anchor_entry.payload["role"] == "user"
    assert anchor_entry.payload["content"][0]["text"] == "third task"

    # Every pre-cut row stays on disk as the archive of what the summary replaced.
    raw = transcript.path.read_text()
    assert "hello world" in raw
    assert "SUMMARY TWO" in raw
    # Inactive branch, sidechain and thinking are never imported.
    assert "subagent-only text" not in raw
    assert "harness bookkeeping" not in raw
    assert "internal reasoning that must not be stored" not in raw

    # Source timestamps survive; no row carries import time.
    user_entry = next(
        entry
        for entry in entries
        if entry.type == "message"
        and str((entry.payload.get("content") or [{}])[0].get("text")) == "hello world"
    )
    assert user_entry.ts == pytest.approx(1767225601.0)

    history = transcript.build_llm_history()
    assert isinstance(history[0], CustomMessage)
    assert history[0].details["summary"] == "SUMMARY TWO: synthetic later work"
    assert [getattr(message, "role", "custom") for message in history] == [
        "custom",
        "user",
        "user",
        "user",
        "assistant",
    ]
    # Preserved user turns are replayed AFTER the summary, in source order,
    # before the kept window — that is what stops a summary from erasing the
    # user's own instructions.
    users = []
    for message in history[1:4]:
        assert isinstance(message, Message)
        users.append(message.text)
    assert users == [
        "hello world",
        "second task",
        "third task",
    ]

    # The latest compaction carries the user-authored turns from BOTH summarized
    # spans, not just the immediately preceding one.
    preserved = compactions[-1].payload["preserved_user_turns"]
    assert [turn["text"] for turn in preserved] == ["hello world", "second task"]
    assert compactions[-1].payload["preserved_turns_cap"] == 150_000

    title = json.loads((target / "title.json").read_text())
    assert title["text"] == "Synthetic Claude session"


@pytest.mark.asyncio
async def test_claude_legacy_summary_is_a_compaction(isolated):
    home, config = isolated
    root = home / ".claude" / "projects" / "encoded"
    root.mkdir(parents=True)
    records = [
        {
            "type": "user",
            "uuid": "u1",
            "parentUuid": None,
            "sessionId": "legacy",
            "timestamp": "2026-01-01T00:00:01Z",
            "message": {"role": "user", "content": "legacy question"},
        },
        {
            "type": "assistant",
            "uuid": "a1",
            "parentUuid": "u1",
            "sessionId": "legacy",
            "timestamp": "2026-01-01T00:00:02Z",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "legacy answer"}],
            },
        },
        {
            "type": "summary",
            "uuid": "legacy-summary",
            "summary": "LEGACY SUMMARY",
            "leafUuid": "a1",
            "sessionId": "legacy",
            "timestamp": "2026-01-01T00:00:03Z",
        },
        {
            "type": "user",
            "uuid": "u2",
            "parentUuid": "la1",
            "sessionId": "legacy",
            "timestamp": "2026-01-01T00:00:04Z",
            "message": {"role": "user", "content": "after legacy summary"},
        },
    ]
    (root / "legacy.jsonl").write_text("\n".join(json.dumps(row) for row in records) + "\n")
    service = HarnessImportService(config)
    sessions = await service.list_sessions(SOURCE)
    assert len(sessions) == 1 and sessions[0].compaction_count == 1
    result = await service.import_sessions(
        ImportRequest(sources=[SOURCE], session_ids={SOURCE: ["legacy"]})
    )
    transcript = Transcript(config / "sessions" / result.sessions[0].target_session_id)
    compaction = next(entry for entry in transcript.entries() if entry.type == "compaction")
    assert compaction.payload["summary"] == "LEGACY SUMMARY"
    # leafUuid names the LAST SUMMARIZED message; the anchor is the first retained
    # one, never the leaf.
    anchor = next(
        entry
        for entry in transcript.entries()
        if entry.id == compaction.payload["first_kept_entry_id"]
    )
    assert anchor.payload["content"][0]["text"] == "after legacy summary"


@pytest.mark.asyncio
async def test_claude_project_auto_memory_lands_in_native_session(claude_store):
    home, config = claude_store
    memory = home / ".claude" / "projects" / "encoded" / "memory"
    memory.mkdir()
    index = memory / "MEMORY.md"
    index.write_text(
        "# Project memory\n"
        "- [Fixture notes](project_notes.md) — This is navigation, not a fact.\n"
        "- The synthetic audit uses a coral stamp.\n"
        "- The synthetic fixture uses a violet checksum.\n"
    )
    topic = memory / "project_notes.md"
    topic.write_text(
        "---\nname: Fixture notes\ndescription: A synthetic test entry\ntype: user\n---\n\n"
        "The synthetic fixture uses a violet checksum.\n\n"
        "The checksum is recorded after fixture generation.\n"
    )
    originals = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in (index, topic)}
    service = HarnessImportService(config)
    request = ImportRequest(sources=[SOURCE], session_ids={SOURCE: [SESSION_ID]})

    preview = await service.preview(request)
    assert preview.total_memory_records == 2
    assert preview.projected_global_tokens == 0
    assert not (config / "sessions").exists()
    result = await service.import_sessions(request)
    assert result.state == "done"
    assert result.memory_imported == 2
    assert not result.memory_review_paths
    target = result.sessions[0].target_session_id
    reopened = MemoryStore(config, MemoryIdentity(session_id=target), config / "sessions" / target)
    hits = reopened.search("synthetic", scope="session")
    assert len(hits) == 2
    assert not reopened.search("synthetic", scope="global")
    bodies = "\n".join(hit["body"] for hit in hits)
    assert "coral stamp" in bodies and "recorded after fixture generation" in bodies
    assert bodies.count("violet checksum") == 1
    assert "navigation" not in bodies and "description:" not in bodies
    assert all(str(home) not in hit["source"]["uri"] for hit in hits)

    again = await service.import_sessions(request)
    assert again.memory_imported == 0 and again.memory_skipped == 2
    assert {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in originals} == originals

    # A later, explicitly selected session of the same project has a separate
    # native bank. An earlier bank's ledger entry must not hide these notes.
    project = memory.parent
    second = project / "other-session.jsonl"
    second.write_bytes(
        (project / f"{SESSION_ID}.jsonl").read_bytes().replace(b"sess-claude", b"other-session")
    )
    other = await service.import_sessions(
        ImportRequest(sources=[SOURCE], session_ids={SOURCE: ["other-session"]})
    )
    assert other.memory_imported == 2 and not other.memory_review_paths
    assert other.sessions[0].target_session_id != target


@pytest.mark.parametrize("component", ["root", "projects", "project", "transcript", "memory"])
def test_claude_project_memory_refuses_replaced_symlink_component(claude_store, component):
    home, _ = claude_store
    root = home / ".claude"
    projects = root / "projects"
    project = projects / "encoded"
    transcript = project / f"{SESSION_ID}.jsonl"
    memory = project / "memory"
    memory.mkdir()
    (memory / "notes.md").write_text("The confined fixture uses a cedar seal.\n")
    adapter = ClaudeAdapter()
    (selected,) = adapter.list_sessions()
    assert adapter.read_memory([selected])

    path = {
        "root": root,
        "projects": projects,
        "project": project,
        "transcript": transcript,
        "memory": memory,
    }[component]
    replacement = path.rename(home / "reallocated")
    path.symlink_to(replacement, target_is_directory=replacement.is_dir())
    assert adapter.read_memory([selected]) == []


@pytest.mark.parametrize(
    ("relative", "filename"),
    [
        ("jobs/fixture/tmp", f"{SESSION_ID}.jsonl"),
        ("projects/encoded/subagents", f"{SESSION_ID}.jsonl"),
        ("projects/bad", "wrong-id.jsonl"),
    ],
)
def test_claude_job_nested_or_misnamed_transcript_is_not_project_authority(
    isolated, relative, filename
):
    home, _ = isolated
    root = home / ".claude"
    project = root / relative
    memory = project / "memory"
    memory.mkdir(parents=True)
    (memory / "notes.md").write_text("This synthetic note must not attach.\n")
    (project / filename).write_text(
        json.dumps({"sessionId": SESSION_ID, "type": "user", "cwd": str(project)}) + "\n"
    )
    adapter = ClaudeAdapter()
    (selected,) = adapter.list_sessions()
    assert selected.source_id == SESSION_ID
    assert adapter.read_memory([selected]) == []


def test_claude_project_memory_checks_embedded_id_after_discovery(claude_store):
    home, _ = claude_store
    project = home / ".claude" / "projects" / "encoded"
    memory = project / "memory"
    memory.mkdir()
    (memory / "notes.md").write_text("This synthetic note must not attach.\n")
    adapter = ClaudeAdapter()
    (selected,) = adapter.list_sessions()
    assert adapter.read_memory([selected])
    selected.path.write_bytes(selected.path.read_bytes().replace(b"sess-claude", b"replacement"))
    assert not adapter.read_memory([selected])


def test_claude_project_memory_refuses_topic_swap_links_and_nonregular_files(
    claude_store, monkeypatch
):
    home, _ = claude_store
    memory = home / ".claude" / "projects" / "encoded" / "memory"
    memory.mkdir()
    outside = home / "outside.md"
    outside.write_text("An outside note must not be read.\n")
    (memory / "MEMORY.md").write_text(
        "- [Ignored absolute pointer](" + str(outside) + ")\n"
        "- The contained fixture uses a balsa seal.\n"
    )
    (memory / "linked.md").symlink_to(outside)
    os.link(outside, memory / "hard.md")
    os.mkfifo(memory / "pipe.md")
    swapped = memory / "swapped.md"
    swapped.write_text("This original entry will be replaced before it can be opened.\n")
    open_file = claude_project_memory._regular_file

    def replace_topic(parent: int, name: str):
        if name == swapped.name:
            swapped.unlink()
            swapped.symlink_to(outside)
        return open_file(parent, name)

    monkeypatch.setattr(claude_project_memory, "_regular_file", replace_topic)
    adapter = ClaudeAdapter()
    notes = adapter.read_memory(adapter.list_sessions())
    assert swapped.is_symlink(), "the replacement must happen after enumeration"
    assert [note.body for note in notes] == ["The contained fixture uses a balsa seal."]
    assert outside.read_text() == "An outside note must not be read.\n"
