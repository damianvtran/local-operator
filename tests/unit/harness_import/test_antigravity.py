"""Antigravity native step shape, derived from amxv/agentscript 58dbb7a's public fixture."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from local_operator.harness.types import Message
from local_operator.harness_import import manifest, store
from local_operator.harness_import.service import (
    HarnessImportService,
    target_session_id,
)
from local_operator.harness_import.types import IMAGE_BLOB_MISSING, ImportRequest
from local_operator.session.transcript import Transcript

FIXTURE = Path(__file__).parent / "fixtures" / "antigravity" / "antigravity-native.jsonl"
CONVERSATION = "ab13ebf9-0cba-4100-8142-c61503f6c587"


def _journal(home, conversation=CONVERSATION, product="antigravity", *, data=None):
    path = (
        home
        / ".gemini"
        / product
        / "brain"
        / conversation
        / ".system_generated"
        / "logs"
        / "transcript.jsonl"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    if data is not None:
        path.write_bytes(data)
    return path


def _row(index, role, text="", **fields):
    kind, source = {
        "user": ("USER_INPUT", "USER_EXPLICIT"),
        "assistant": ("PLANNER_RESPONSE", "MODEL"),
        "tool": ("GENERIC", "MODEL"),
    }[role]
    return json.dumps(dict(step_index=index, type=kind, source=source, content=text, **fields))


@pytest.mark.asyncio
async def test_native_journal_import_replays_verified_history_without_checkpoint(isolated):
    home, config = isolated
    data = FIXTURE.read_bytes()
    path = _journal(home, data=data)
    before = path.stat().st_mtime_ns
    service = HarnessImportService(config)
    request = ImportRequest(sources=["antigravity"], all=True)
    preview = await service.preview(request)
    (listed,) = preview.sessions
    assert listed["source_id"] == f"app:{CONVERSATION}"
    assert listed["title"] == "Check the sample drawing."
    assert listed["created_ts"] == 1767225600 and listed["updated_ts"] == 1767232800
    assert "antigravity_media_omitted" in listed["warnings"][0]
    assert preview.total_messages == 8 and preview.total_compactions == 0
    assert preview.total_memory_records == 0 and not list(config.iterdir())

    result = await service.import_sessions(request)
    (outcome,) = result.sessions
    assert outcome.outcome == "imported" and outcome.messages == 8
    assert outcome.tool_calls == outcome.tool_results == 3
    assert outcome.compactions == 0 and IMAGE_BLOB_MISSING in outcome.warnings
    directory = config / "sessions" / outcome.target_session_id
    transcript = Transcript(directory)
    entries = transcript.entries()
    history = transcript.build_llm_history()
    assert all(isinstance(msg, Message) for msg in history)
    user, assistant, first, second, next_user, next_assistant, empty, last = history
    assert [msg.role for msg in history] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert user.text == "Check the sample drawing." and len(user.content) == 1
    assert assistant.text == "Opening the notes."
    assert next_user.text == "Update the example." and last.text == "The sample is ready."
    assert [first.tool_call_id, second.tool_call_id] == [call.id for call in assistant.tool_calls]
    assert [first.tool_name, second.tool_name] == ["read_file", "run_command"]
    assert first.is_error and second.is_error and not empty.is_error
    assert first.text == "Notes Not Found" and second.text.endswith("printed nothing.")
    assert empty.tool_call_id == next_assistant.tool_calls[0].id and empty.text == ""
    assert not any(entry.type == "compaction" for entry in entries)
    checkpoint = transcript.latest_custom_entry("import_source_provenance")
    assert checkpoint is not None and checkpoint.ts == 1767229200
    flags = checkpoint.payload["details"]
    assert flags["entry_type"] == "CHECKPOINT" and flags["status"] == "DONE"
    assert "Checkpoint recorded." in flags["text"]
    assert entries[0].ts == 1767225600 and entries[1].ts == 1767225660
    assert entries[-1].ts == 1767232800
    raw = transcript.path.read_bytes()
    for omitted in (b"synthetic-checkpoint-secret", b"file:///", b"ambient metadata"):
        assert omitted not in raw
    payload = manifest.read_manifest(directory)
    assert payload is not None and payload["compaction_anchors"] == {}
    assert IMAGE_BLOB_MISSING in payload["warnings"]

    (again,) = (await service.import_sessions(request)).sessions
    assert again.outcome == "skipped_already_imported"
    assert outcome.target_session_id == again.target_session_id
    assert IMAGE_BLOB_MISSING in again.warnings and transcript.path.read_bytes() == raw
    assert path.read_bytes() == data and path.stat().st_mtime_ns == before
    assert list(path.parent.iterdir()) == [path]  # no sidecars, config reads, or files written


@pytest.mark.asyncio
async def test_bad_dialects_and_missing_journals_do_not_hide_siblings(isolated):
    home, config = isolated
    _journal(home, data=FIXTURE.read_bytes())
    _journal(home, product="antigravity-cli", data=b'{"event":"step_update"}\n')
    _journal(home, product="antigravity-ide", data=FIXTURE.read_bytes() + b'{"step_index":')
    missing = "12345678-0000-0000-0000-000000000001"
    duplicate = "12345678-0000-0000-0000-000000000002"
    _journal(home, missing)
    _journal(home, duplicate, data=(_row(0, "user", "text") + "\n").encode() * 2)
    service = HarnessImportService(config)
    request = ImportRequest(sources=["antigravity"], all=True)
    preview = {row["source_id"]: row for row in (await service.preview(request)).sessions}
    errors = {
        f"cli:{CONVERSATION}": "antigravity_unsupported_record: line 1",
        f"ide:{CONVERSATION}": "antigravity_malformed_json: line 10",
        f"app:{missing}": "antigravity_transcript_missing",
        f"app:{duplicate}": "antigravity_duplicate_step_index: line 2",
    }
    assert set(preview) == {f"app:{CONVERSATION}", *errors}
    assert {sid: preview[sid]["warnings"][0] for sid in errors} == errors
    result = await service.import_sessions(request)
    assert result.state == "done"
    outcomes = {row.source_id: row for row in result.sessions}
    for sid, warning in errors.items():
        assert outcomes[sid].outcome == "metadata_only" and not outcomes[sid].target_session_id
        assert outcomes[sid].warnings == [warning]
    good = outcomes[f"app:{CONVERSATION}"]
    assert good.outcome == "imported"
    assert [p.name for p in (config / "sessions").iterdir()] == [good.target_session_id]


@pytest.mark.asyncio
async def test_journal_reuses_shared_line_and_file_bounds(isolated, monkeypatch):
    home, config = isolated
    title = (_row(0, "user", "Keep this sibling") + "\n").encode()
    oversized_line = (_row(1, "assistant", "x" * 256) + "\n").encode()
    _journal(home, data=title)
    _journal(home, product="antigravity-cli", data=title + oversized_line)
    _journal(home, product="antigravity-ide", data=title + b"\n" * 1024)
    monkeypatch.setattr(store, "MAX_LINE_BYTES", 128)
    monkeypatch.setattr(store, "MAX_SOURCE_BYTES", 1024)
    service = HarnessImportService(config)
    result = await service.import_sessions(ImportRequest(sources=["antigravity"], all=True))
    rows = {row.source_id.partition(":")[0]: row for row in result.sessions}
    assert rows["app"].outcome == "imported"
    assert rows["cli"].outcome == rows["ide"].outcome == "metadata_only"
    assert rows["cli"].warnings == ["antigravity_transcript_exceeds_import_cap: line 2"]
    assert rows["ide"].warnings == ["antigravity_transcript_exceeds_import_cap"]


@pytest.mark.asyncio
async def test_unvalidated_media_only_does_not_create_an_empty_target(isolated):
    home, config = isolated
    existing = home / "unvalidated.png"
    existing.write_bytes(b"not an image")
    media = [{"mime_type": "image/png", "uri": existing.as_uri(), "data": "bm90IGFuIGltYWdl"}]
    row = _row(0, "user", "<USER_REQUEST></USER_REQUEST>", media=media)
    _journal(home, data=(row + "\n").encode())
    service = HarnessImportService(config)
    request = ImportRequest(sources=["antigravity"], all=True)
    (preview,) = (await service.preview(request)).sessions
    assert preview["availability"] == "metadata_only" and preview["message_count"] == 0
    assert "antigravity_media_omitted" in preview["warnings"][0]
    (result,) = (await service.import_sessions(request)).sessions
    assert result.outcome == "metadata_only" and not result.target_session_id
    assert "antigravity_no_importable_events" in result.warnings
    assert not (config / "sessions").exists() and existing.read_bytes() == b"not an image"


@pytest.mark.asyncio
async def test_discovery_only_accepts_real_files_at_the_documented_depth(isolated, monkeypatch):
    home, config = isolated
    fixture = FIXTURE.read_bytes()
    trusted = _journal(home, data=fixture)
    cli = _journal(home, product="antigravity-cli", data=fixture)
    wrong = _journal(home, "not-a-conversation-uuid", data=fixture)
    # The documented App and CLI can share a UUID without sharing a target.
    assert cli != trusted
    ignored = _journal(home, "12345678-0000-0000-0000-000000000001")
    ignored.symlink_to(trusted)
    linked_dir = home / ".gemini/antigravity/brain/12345678-0000-0000-0000-000000000002"
    linked_dir.symlink_to(trusted.parents[2], target_is_directory=True)
    product_link = home / ".gemini/antigravity-ide"
    product_link.symlink_to(home / ".gemini/antigravity", target_is_directory=True)
    linked_logs = linked_dir.with_name("12345678-0000-0000-0000-000000000003")
    (linked_logs / ".system_generated").mkdir(parents=True)
    (linked_logs / ".system_generated/logs").symlink_to(trusted.parent, target_is_directory=True)
    fifo = _journal(home, "12345678-0000-0000-0000-000000000004")
    os.mkfifo(fifo)
    # Those sibling names and an override path are never discovery surfaces.
    (trusted.parent / "transcript_full.jsonl").write_bytes(fixture)
    (trusted.parent / "settings.json").write_text("not a transcript")
    alternate = home / "override"
    _journal(alternate, "12345678-0000-0000-0000-000000000005", data=fixture)
    monkeypatch.setenv("ANTIGRAVITY_HOME", str(alternate))
    assert wrong.exists()

    service = HarnessImportService(config)
    rows = await service.list_sessions("antigravity", include_subagents=True)
    assert [row.source_id for row in rows] == [f"app:{CONVERSATION}", f"cli:{CONVERSATION}"]
    result = await service.import_sessions(ImportRequest(sources=["antigravity"], all=True))
    assert {row.outcome for row in result.sessions} == {"imported"}
    assert {row.target_session_id for row in result.sessions} == {
        target_session_id("antigravity", f"{variant}:{CONVERSATION}") for variant in ("app", "cli")
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("after_fingerprint", [False, True])
async def test_fingerprint_and_resume_probe_refuse_a_late_symlink(
    isolated, monkeypatch, after_fingerprint
):
    home, config = isolated
    data = FIXTURE.read_bytes()
    path = _journal(home, data=data)
    service = HarnessImportService(config)
    request = ImportRequest(sources=["antigravity"], all=True)
    (before,) = (await service.import_sessions(request)).sessions
    assert before.outcome == "imported"
    transcript = Transcript(config / "sessions" / before.target_session_id)
    original_target = transcript.path.read_bytes()
    grown = data + (_row(9, "user", "Appended prompt") + "\n").encode()
    path.write_bytes(grown)
    outside = home / "outside.jsonl"
    outside.write_bytes(grown)
    adapter = service.adapters["antigravity"]

    def swap():
        path.unlink()
        path.symlink_to(outside)

    if after_fingerprint:
        fingerprint = service._source_fingerprint

        def swap_after_fingerprint(adapter, session):
            value = fingerprint(adapter, session)
            swap()
            return value

        monkeypatch.setattr(service, "_source_fingerprint", swap_after_fingerprint)
    else:
        discover = adapter.list_sessions

        def swap_after_discovery(**kwargs):
            rows = discover(**kwargs)
            swap()
            return rows

        monkeypatch.setattr(adapter, "list_sessions", swap_after_discovery)

    # For either service probe, an unconfined fallback is itself a test failure.
    def unsafe_probe(*args):
        pytest.fail("Antigravity journal read bypassed the confined descriptor")

    monkeypatch.setattr(store, "fingerprint", unsafe_probe)
    monkeypatch.setattr(store, "sha256_prefix", unsafe_probe)
    result = await service.import_sessions(request)
    (failed,) = result.sessions
    assert failed.outcome == "failed" and result.warnings[0].code == "import_failed"
    assert transcript.path.read_bytes() == original_target and outside.read_bytes() == grown


@pytest.mark.asyncio
async def test_unpaired_tools_are_inert_and_later_results_trigger_a_safe_copy(isolated):
    home, config = isolated
    rows = [
        _row(0, "user", "First question"),
        _row(1, "assistant", "Checking", tool_calls=[{"name": "read_file", "args": {}}]),
        _row(3, "assistant", "Still here"),
        _row(4, "tool", "Unrelated result", status="DONE"),
    ]
    path = _journal(home, data=("\n".join(rows) + "\n").encode())
    service = HarnessImportService(config)
    request = ImportRequest(sources=["antigravity"], all=True)
    (first,) = (await service.import_sessions(request)).sessions
    assert first.outcome == "imported" and first.tool_calls == first.tool_results == 0
    assert set(first.warnings) == {
        "antigravity_unpaired_tool_calls",
        "antigravity_unpaired_tool_result",
    }
    transcript = Transcript(config / "sessions" / first.target_session_id)
    assert [msg.text for msg in transcript.build_llm_history()] == [
        "First question",
        "Checking",
        "Still here",
    ]
    assert "Unrelated result" in transcript.path.read_text()
    before = transcript.path.read_bytes()
    with path.open("a") as handle:
        handle.write(_row(2, "tool", "Read complete", status="DONE") + "\n")
    (second,) = (await service.import_sessions(request)).sessions
    assert second.outcome == "imported" and second.tool_calls == second.tool_results == 1
    assert second.target_session_id != first.target_session_id
    assert transcript.path.read_bytes() == before
    with path.open("a") as handle:
        handle.write(_row(5, "user", "Follow up") + "\n")
    (third,) = (await service.import_sessions(request)).sessions
    assert third.outcome == "resumed" and third.target_session_id == second.target_session_id
    resumed = Transcript(config / "sessions" / second.target_session_id)
    assert [msg.text for msg in resumed.build_llm_history()] == [
        "First question",
        "Checking",
        "Read complete",
        "Still here",
        "Follow up",
    ]
