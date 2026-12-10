"""Claude adapter: segments, boundaries, branch policy and replay semantics."""

from __future__ import annotations

import json
import os

import pytest

from local_operator.harness.types import CustomMessage, Message
from local_operator.harness_import import store
from local_operator.harness_import.redact import redact_text
from local_operator.harness_import.service import HarnessImportService
from local_operator.harness_import.sources import claude_project_memory
from local_operator.harness_import.sources.claude import ClaudeAdapter
from local_operator.harness_import.types import ImportRequest
from local_operator.memory import (
    ITEM_BYTES,
    SESSION_EXPORT_NAME,
    MemoryIdentity,
    MemoryStore,
    SensitiveValueError,
    guard,
)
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


@pytest.mark.asyncio
async def test_claude_project_memory_preserves_sections_citations_and_long_utf8(claude_store):
    home, config = claude_store
    memory = home / ".claude" / "projects" / "encoded" / "memory"
    memory.mkdir()
    (memory / "MEMORY.md").write_text(
        "# Memory overview\n- [Linked note](sections.md) — navigation only.\n"
        "- The fixture ships on Tuesdays; see [the handbook](https://example.test/handbook).\n"
        "- [The schedule](https://example.test/schedule) records the fixture on Wednesdays.\n"
    )
    (memory / "sections.md").write_text(
        "---\nname: Fixture settings\ntype: project\n---\n# Recording defaults\n"
        "## For sandboxes only\nThe fixture enables browser recording.\n\n"
        "## For CI only\nThe fixture disables browser recording.\n"
    )
    long = (
        "The fixture uses a saxifrage spool. "
        + "Keep each test log grouped by its assigned case. " * 185
        + "Finish the fixture long paragraph with a wisteria latch."
    )
    unicode = "The café fixture uses the mark 皿 🧪. " * 185
    (memory / "long.md").write_text(f"{long}\n\n{unicode}\n", encoding="utf-8")
    private_path = str(config / "secrets" / "synthetic-private-location")
    marker = "SYNTHETIC-PEM-FIXTURE-NOT-A-KEY"
    (memory / "private.md").write_text(
        f"Private locator: {private_path}\n\n"
        f"-----BEGIN PRIVATE KEY-----\n{marker}\n-----END PRIVATE KEY-----\n"
    )
    request = ImportRequest(sources=[SOURCE], session_ids={SOURCE: [SESSION_ID]})
    service = HarnessImportService(config)
    preview = await service.preview(request)
    result = await service.import_sessions(request)
    target = result.sessions[0].target_session_id
    bank = MemoryStore(config, MemoryIdentity(session_id=target), config / "sessions" / target)
    facts = bank.scan("session")
    assert result.state == "done" and not result.memory_review_paths
    assert preview.total_memory_records == result.memory_imported == len(facts)
    bodies = [row["body"] for row in facts]
    joined = "\n".join(bodies)
    assert len(long.encode()) == 9157 and len(unicode.encode()) > 6000
    assert "saxifrage spool" in joined and "wisteria latch" in joined
    assert joined.count("assigned") == joined.count("case.") == 185
    assert joined.count("皿") == joined.count("🧪.") == 185
    assert "Tuesdays; see [the handbook]" in joined and "fixture on Wednesdays" in joined
    assert "navigation only" not in joined and "\ufffd" not in joined
    assert "Recording defaults\nFor sandboxes only\n\nThe fixture enables" in joined
    assert "Recording defaults\nFor CI only\n\nThe fixture disables" in joined
    assert all(not ("For CI only" in body and "For sandboxes only" in body) for body in bodies)
    for warnings in preview.warnings, result.warnings:
        assert any(warning.code == "claude_project_memory_omitted" for warning in warnings)
        assert private_path not in repr(warnings) and marker not in repr(warnings)
    assert private_path not in repr(facts) and marker not in repr(facts)


def _reopen_portable_memory(config, target, tmp_path):
    # Rebuild with only the portable session file, not the original SQLite DB.
    exported = (config / "sessions" / target / SESSION_EXPORT_NAME).read_bytes()
    isolated = tmp_path / "portable"
    session = isolated / "sessions" / target
    session.mkdir(parents=True)
    (session / SESSION_EXPORT_NAME).write_bytes(exported)
    bank = MemoryStore(isolated, MemoryIdentity(session_id=target), session)
    bank.import_session()
    return exported, bank.scan("session")


@pytest.mark.asyncio
async def test_claude_project_memory_refuses_intact_sensitive_passage_before_splitting(
    claude_store, tmp_path
):
    home, config = claude_store
    memory = home / ".claude" / "projects" / "encoded" / "memory"
    memory.mkdir()
    # Public payment test number, split at the exact midpoint of an oversized
    # passage. The importer redactor and either half alone admit it; the real
    # memory guard rejects the intact shape when it is in a storable field.
    left, right = "4111 1111", "1111 1111"
    shape = f"{left} {right}"
    padding = "The synthetic fixture reviews its perimeter. " * 100
    unsafe = f"{padding}{shape} {padding.rstrip()}"
    assert len(unsafe.encode()) > ITEM_BYTES
    assert redact_text(unsafe) == (unsafe, 0)
    with pytest.raises(SensitiveValueError):
        guard(shape, field="body")
    for fragment in (left, right):
        guard(fragment, field="body")
    (memory / "guarded.md").write_text(unsafe)
    safe = "A synthetic control fact survives."
    (memory / "control.md").write_text(safe)

    request = ImportRequest(sources=[SOURCE], session_ids={SOURCE: [SESSION_ID]})
    service = HarnessImportService(config)
    preview = await service.preview(request)
    result = await service.import_sessions(request)
    target = result.sessions[0].target_session_id
    assert result.state == "done" and not result.memory_review_paths
    exported, facts = _reopen_portable_memory(config, target, tmp_path)
    for fragment in (left, right, padding[:44]):
        assert fragment.encode() not in exported
        assert fragment not in repr(facts)
        assert fragment not in repr(preview.to_dict())
        assert fragment not in repr(result.to_dict())
    assert [fact["body"] for fact in facts] == [safe]
    assert preview.total_memory_records == result.memory_imported == 1
    for warnings in preview.warnings, result.warnings:
        assert any(warning.code == "claude_project_memory_omitted" for warning in warnings)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "citation",
    [
        '[the [reference] guide](https://example.test/a(b) "fixture context")',
        "[the fixture reference][schedule notes]",
    ],
)
async def test_claude_project_memory_keeps_quota_boundary_citations_intact(
    claude_store, tmp_path, citation
):
    home, config = claude_store
    memory = home / ".claude" / "projects" / "encoded" / "memory"
    memory.mkdir()
    # Distinct sentences exercise every chunk without triggering normal fact deduplication.
    sections = [
        " ".join(f"Check synthetic fixture {mark} at finding number {n}." for n in range(140))
        for mark in ("east", "west")
    ]
    passage = f"{sections[0]} {citation} {sections[1]}"
    heading = "Within the fixture only\n\n"
    (memory / "qualified.md").write_text(f"# Within the fixture only\n{passage}\n")
    # Even a safe link cannot become a partial fact when it won't fit by itself.
    indivisible = f"[{sections[0]}](https://example.test/synthetic-overquota)"
    (memory / "indivisible.md").write_text(indivisible)

    request = ImportRequest(sources=[SOURCE], session_ids={SOURCE: [SESSION_ID]})
    service = HarnessImportService(config)
    preview = await service.preview(request)
    result = await service.import_sessions(request)
    target = result.sessions[0].target_session_id
    assert result.state == "done" and not result.memory_review_paths
    exported, facts = _reopen_portable_memory(config, target, tmp_path)
    bodies = [fact["body"] for fact in facts]
    assert preview.total_memory_records == result.memory_imported == len(bodies) > 1
    assert all(body.startswith(heading) for body in bodies)
    assert sum(body.count(citation) for body in bodies) == 1
    # Order by source position rather than native bank ID; reassemble every word.
    chunks = [body.removeprefix(heading) for body in bodies]
    assert " ".join(sorted(chunks, key=passage.index)) == passage
    assert b"synthetic-overquota" not in exported
    for warnings in preview.warnings, result.warnings:
        assert any(warning.code == "claude_project_memory_omitted" for warning in warnings)
        assert "synthetic-overquota" not in repr(warnings)


@pytest.mark.asyncio
@pytest.mark.parametrize("provable", [True, False])
async def test_claude_project_proof_uses_transcript_oversized_line_semantics(
    isolated, monkeypatch, provable
):
    home, config = isolated
    project = home / ".claude" / "projects" / "encoded"
    memory = project / "memory"
    memory.mkdir(parents=True)
    (memory / "note.md").write_text("The fixture uses a teal spool.\n")
    cap = 256
    monkeypatch.setattr(store, "MAX_LINE_BYTES", cap)
    row = {
        "sessionId": SESSION_ID,
        "type": "user",
        "uuid": "row",
        "message": {"role": "user", "content": "皿" * 120},
    }
    proved = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
    assert len(proved) < cap < len(proved.encode())
    # The hot suffix looks like a valid row but is still part of the over-limit
    # line. CRLF and potentially multibyte following rows have reader parity.
    prefix = "x" * (cap + 1) + json.dumps({"sessionId": "forged", "type": "user"})
    second = (
        proved
        if provable
        else json.dumps({"sessionId": SESSION_ID, "type": "file-history-snapshot"})
    )
    (project / f"{SESSION_ID}.jsonl").write_bytes(f"{prefix}\r\n{second}".encode())
    request = ImportRequest(sources=[SOURCE], session_ids={SOURCE: [SESSION_ID]})
    service = HarnessImportService(config)
    preview = await service.preview(request)
    result = await service.import_sessions(request)
    assert preview.total_memory_records == result.memory_imported == int(provable)
    assert not result.memory_review_paths
    if provable:
        assert result.messages == 1 and "skipped" in repr(result.sessions[0].warnings)
        target = result.sessions[0].target_session_id
        bank = MemoryStore(config, MemoryIdentity(session_id=target), config / "sessions" / target)
        assert [fact["body"] for fact in bank.scan("session")] == ["The fixture uses a teal spool."]
    else:
        for warnings in preview.warnings, result.warnings:
            assert any(warning.code == "claude_project_memory_unverified" for warning in warnings)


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
