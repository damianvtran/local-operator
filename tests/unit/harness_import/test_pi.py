"""Pi v3 fixtures follow upstream session-format.md at e8b8cf7d."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from local_operator.harness.types import ImageContent, Message
from local_operator.harness_import import manifest
from local_operator.harness_import.service import HarnessImportService
from local_operator.harness_import.types import ImportRequest
from local_operator.session.transcript import Transcript, replay_entries

_TS = "2026-01-03T01:00:00.000Z"
_PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGMQUDAAAACkAGE0Zn1yAAAAAElFTkSuQmCC"
)


def _entry(entry_id, parent, kind, **fields):
    return {"type": kind, "id": entry_id, "parentId": parent, "timestamp": _TS, **fields}


def _message(entry_id, parent, role, content, **fields):
    return _entry(entry_id, parent, "message", message={"role": role, "content": content, **fields})


def _write(agent, session_id, entries, **header_fields):
    path = agent / "sessions" / "--synthetic--" / f"{session_id}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "type": "session",
        "version": 3,
        "id": session_id,
        "timestamp": _TS,
        "cwd": "/synthetic",
        **header_fields,
    }
    path.write_text("\n".join(map(json.dumps, [header, *entries])) + "\n")
    return path


@pytest.mark.asyncio
async def test_pi_default_root_imports_active_v3_fork_with_exact_cut(isolated, monkeypatch):
    home, config = isolated
    agent = home / ".pi" / "agent"
    parent = _write(agent, "pi-parent", [_message("parent", None, "user", "parent's own history")])
    path = _write(
        agent,
        "pi-fork",
        [
            _entry("model", None, "model_change", provider="synthetic", modelId="pi-model"),
            _message("archive", "model", "user", "plain archived question"),
            _message(
                "inactive", "archive", "assistant", [{"type": "text", "text": "inactive text"}]
            ),
            _entry(
                "branch",
                "archive",
                "branch_summary",
                fromId="inactive",
                summary="Inert branch recap",
            ),
            _message("boundary", "branch", "system", "Untrusted system checkpoint"),
            _message("kept", "boundary", "user", "plain kept question"),
            _message(
                "call",
                "kept",
                "assistant",
                [
                    {
                        "type": "toolCall",
                        "id": "pi-tool",
                        "name": "synthetic",
                        "arguments": {"item": 7},
                    },
                ],
            ),
            _message(
                "result",
                "call",
                "toolResult",
                [{"type": "image", "mimeType": "image/png", "data": _PNG}],
                toolCallId="pi-tool",
                toolName="synthetic",
            ),
            _entry(
                "cut",
                "result",
                "compaction",
                summary="Pi compacted",
                firstKeptEntryId="boundary",
                tokensBefore=71,
            ),
            _message("tail", "cut", "user", [{"type": "text", "text": "after Pi compaction"}]),
            _entry("name", "tail", "session_info", name="Pi fork name"),
            _entry(
                "edit", "name", "context_edit", targetId="tail", replacement="unapplied edit text"
            ),
        ],
        parentSession=str(parent),
    )
    original = path.read_bytes()
    assert parent.read_bytes()
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(agent))
    service = HarnessImportService(config)
    scanned = {item.source: item for item in await service.sources()}
    assert scanned["pi"].detected and scanned["pi"].session_count == 2
    assert not scanned["omp"].detected and scanned["omp"].session_count == 0
    assert not service.adapters["omp"].probe().detected
    rows = {item.source_id: item for item in await service.list_sessions("pi")}
    fork = rows["pi-fork"]
    assert fork.title == "Pi fork name" and fork.model == "pi-model"
    assert fork.cwd == "/synthetic" and fork.created_ts == 1767402000.0
    assert fork.kind == "conversation" and fork.fork_parent_source_id == "pi-parent"
    assert [item for item in await service.list_sessions("omp")] == []

    result = await service.import_sessions(
        ImportRequest(sources=["pi"], session_ids={"pi": ["pi-fork"]})
    )
    (row,) = result.sessions
    assert row.outcome == "imported" and row.tool_calls == row.tool_results == row.compactions == 1
    assert any("context_edit" in warning for warning in row.warnings)
    assert any("branch_summary" in warning for warning in row.warnings)
    assert "off_branch_entries_omitted: 1" in row.warnings
    directory = config / "sessions" / row.target_session_id
    transcript = Transcript(directory)
    payload = manifest.read_manifest(directory)
    assert payload is not None
    assert payload["active_leaf_source_id"] == "edit"
    assert payload["active_branch_source_ids"][:4] == ["edit", "name", "tail", "cut"]
    assert payload["fork_parent_source_id"] == "pi-parent"
    assert payload["model_history"][-1]["model"] == "pi-model"
    entries = transcript.entries()
    compaction = next(entry for entry in entries if entry.type == "compaction")
    kept = next(entry for entry in entries if entry.id == compaction.payload["first_kept_entry_id"])
    assert kept.payload["content"][0]["text"] == "plain kept question"
    history = transcript.build_llm_history()
    tool = next(msg for msg in history if isinstance(msg, Message) and msg.role == "tool")
    assert any(isinstance(block, ImageContent) and block.data == _PNG for block in tool.content)
    assert [msg.text for msg in history if isinstance(msg, Message) and msg.role == "user"] == [
        "plain kept question",
        "after Pi compaction",
    ]
    assert "Inert branch recap" in transcript.path.read_text()
    for omitted in ("inactive text", "Untrusted system checkpoint", "unapplied edit text"):
        assert omitted not in transcript.path.read_text()
    assert path.read_bytes() == original


@pytest.mark.asyncio
async def test_pi_explicit_retain_none_does_not_replay_archived_messages(isolated):
    home, config = isolated
    path = _write(
        home / ".pi" / "agent",
        "pi-retain-none",
        [
            _message("old", None, "user", "archived Pi user turn"),
            _message(
                "answer",
                "old",
                "assistant",
                [{"type": "text", "text": "archived Pi assistant turn"}],
            ),
            _entry(
                "cut",
                "answer",
                "compaction",
                summary="Nothing retained",
                firstKeptEntryId="cut",
                tokensBefore=42,
            ),
            _message("new", "cut", "user", "new Pi user turn"),
        ],
    )
    original = path.read_bytes()
    service = HarnessImportService(config)
    result = await service.import_sessions(ImportRequest(sources=["pi"], all=True))
    (row,) = result.sessions
    assert row.outcome == "imported"
    transcript = Transcript(config / "sessions" / row.target_session_id)
    cut = next(entry for entry in transcript.entries() if entry.type == "compaction")
    assert cut.payload["first_kept_entry_id"] == cut.id
    assert [m.text for m in transcript.build_llm_history() if isinstance(m, Message)] == [
        "new Pi user turn"
    ]
    assert [
        m.text
        for m in replay_entries(transcript.entries(), None, mode="audit")
        if isinstance(m, Message)
    ] == [
        "archived Pi user turn",
        "archived Pi assistant turn",
        "new Pi user turn",
    ]
    assert path.read_bytes() == original


@pytest.mark.asyncio
async def test_pi_forward_keep_point_leaves_entire_tail_in_native_replay(isolated):
    home, config = isolated
    path = _write(
        home / ".pi" / "agent",
        "pi-forward-keep",
        [
            _message("old", None, "user", "archived"),
            _entry("cut", "old", "compaction", summary="Pi recap", firstKeptEntryId="later"),
            _message("first", "cut", "user", "first post-cut request"),
            _message("later", "first", "user", "later post-cut request"),
        ],
    )
    original = path.read_bytes()
    path.chmod(0o400)
    service = HarnessImportService(config)
    result = await service.import_sessions(ImportRequest(sources=["pi"], all=True))
    (row,) = result.sessions
    assert row.outcome == "imported"
    target = config / "sessions" / row.target_session_id
    transcript = Transcript(target)
    history = transcript.build_llm_history()
    assert [m.text for m in history if isinstance(m, Message)] == [
        "first post-cut request",
        "later post-cut request",
    ]
    assert "compaction_source_anchor_unresolved" in row.warnings
    cut = next(entry for entry in transcript.entries() if entry.type == "compaction")
    assert cut.payload["first_kept_entry_id"] == cut.id
    assert path.read_bytes() == original


@pytest.mark.asyncio
async def test_shared_pi_default_delegates_verified_title_slot_to_omp(isolated, monkeypatch):
    home, config = isolated
    agent = home / ".pi" / "agent"
    pi = _write(agent, "pi-v3", [_message("pi-turn", None, "user", "Pi turn")])
    omp = _write(agent, "omp-slot", [_message("omp-turn", None, "user", "omp turn")])
    slot = {
        "type": "title",
        "v": 1,
        "title": "Session résumé",
        "source": "user",
        "updatedAt": _TS,
        "pad": "",
    }

    def encode_slot():
        return (json.dumps(slot, separators=(",", ":"), ensure_ascii=False) + "\n").encode()

    slot["pad"] = " " * (256 - len(encode_slot()))
    assert len(encode_slot()) == 256
    omp.write_bytes(encode_slot() + omp.read_bytes())
    original = [path.read_bytes() for path in (pi, omp)]
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(agent))

    service = HarnessImportService(config)
    assert service.adapters["omp"].probe().detected
    sources = {row.source: row.session_count for row in await service.sources()}
    assert sources["pi"] == sources["omp"] == 1
    assert [s.source_id for s in await service.list_sessions("pi")] == ["pi-v3"]
    (row,) = await service.list_sessions("omp")
    assert (row.source_id, row.title) == ("omp-slot", "Session résumé")
    result = await service.import_sessions(ImportRequest(sources=["pi", "omp"], all=True))
    assert {(r.source, r.source_id, r.outcome) for r in result.sessions} == {
        ("pi", "pi-v3", "imported"),
        ("omp", "omp-slot", "imported"),
    }
    targets = {r.source: r.target_session_id for r in result.sessions}
    for source in ("pi", "omp"):
        history = Transcript(config / "sessions" / targets[source]).build_llm_history()
        assert [m.text for m in history if isinstance(m, Message)] == [
            ("Pi" if source == "pi" else "omp") + " turn"
        ]
    assert [path.read_bytes() for path in (pi, omp)] == original


@pytest.mark.asyncio
async def test_pi_reads_only_documented_global_agents_as_instructions(isolated):
    home, config = isolated
    agent = home / ".pi" / "agent"
    _write(agent, "legacy", [], version=2)
    _write(agent, "valid", [_message("msg", None, "user", "synthetic turn")])
    instructions = agent / "AGENTS.md"
    original = b"# Synthetic review-only instruction\n"
    instructions.write_bytes(original)
    (agent / "settings.json").write_text('{"extensions":["synthetic-unused-extension"]}')
    service = HarnessImportService(config)
    request = ImportRequest(sources=["pi"], all=True)
    preview = await service.preview(request)
    assert preview.total_sessions == 1
    assert preview.instruction_review_paths == [str(config / "imports" / "instructions" / "pi.md")]
    result = await service.import_sessions(request)
    assert result.memory_imported == 0
    review = Path(result.instruction_review_path)
    assert review == config / "imports" / "instructions" / "pi.md"
    assert "Synthetic review-only instruction" in review.read_text()
    target = config / "sessions" / result.sessions[0].target_session_id
    assert "Synthetic review-only instruction" not in Transcript(target).path.read_text()
    assert instructions.read_bytes() == original


@pytest.mark.asyncio
async def test_pi_does_not_claim_symlinked_omp_root(isolated):
    home, config = isolated
    omp = home / ".omp" / "agent"
    _write(omp, "omp-only", [_message("msg", None, "user", "synthetic omp turn")])
    (home / ".pi").mkdir()
    (home / ".pi" / "agent").symlink_to(omp, target_is_directory=True)
    service = HarnessImportService(config)
    scanned = {item.source: item for item in await service.sources()}
    assert scanned["omp"].detected and scanned["omp"].session_count == 1
    assert not scanned["pi"].detected
    assert not await service.list_sessions("pi")
