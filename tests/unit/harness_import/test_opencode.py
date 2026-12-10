"""Synthetic transfer shaped by OpenCode's pinned CLI specimen and v2 schema.

anomalyco/opencode@1f4d07a: packages/cli/test/import-export.test.ts and
packages/schema/src/{session-transfer,session-message,prompt,tool}.ts.
"""

from __future__ import annotations

import json
import os
import shutil
from collections import OrderedDict
from pathlib import Path

import pytest

from local_operator.harness.types import (
    CustomMessage,
    ImageContent,
    Message,
    ToolContext,
)
from local_operator.harness_import import manifest, store
from local_operator.harness_import.jobs import ImportJobRegistry
from local_operator.harness_import.service import (
    HarnessImportService,
    target_session_id,
)
from local_operator.harness_import.sources.opencode import OpenCodeAdapter
from local_operator.harness_import.types import ImportRequest
from local_operator.session.transcript import Transcript
from local_operator.tools import harness_import_tool
from tests.unit.tools.test_harness_import_tool import _agent_call, _details

_FIXTURES = Path(__file__).parent / "fixtures"
_EXPORT = _FIXTURES / "opencode" / "v2-session.json"
_SID = "ses_export_test"


@pytest.fixture
def staged(isolated):
    _, config = isolated
    inbox = config / "imports" / "inbox" / "opencode"
    inbox.mkdir(parents=True)
    path = inbox / "export.json"
    shutil.copyfile(_EXPORT, path)
    return config, path


def _read(path):
    return json.loads(path.read_bytes())


def _stage(path, document):
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _request(*ids, children=False):
    return ImportRequest(
        sources=["opencode"],
        session_ids={"opencode": list(ids)},
        include_subagents=children,
        include_memory=False,
    )


@pytest.mark.asyncio
async def test_reopen_compaction_media_tools_and_identity(staged):
    config, source_path = staged
    original = source_path.read_bytes()
    png = _read(source_path)["messages"][5]["files"][0]["data"]
    service = HarnessImportService(config)
    (listed,) = await service.list_sessions("opencode")
    assert (listed.source_id, listed.fork_parent_source_id) == (_SID, "ses_original")
    assert (listed.created_ts, listed.updated_ts) == (1.0, 11.0)
    assert listed.title == "Exported synthetic session"
    assert listed.model == "fixture/text-model#small"
    assert listed.compaction_count == 1

    request = _request(_SID)
    result = await service.import_sessions(request)
    (row,) = result.sessions
    assert row.outcome == "imported", row.warnings
    assert (row.tool_calls, row.tool_results, row.compactions) == (2, 2, 1)
    assert {
        "opencode_compaction_has_no_portable_boundary",
        "opencode_external_attachment_not_restored",
        "opencode_attachment_mime_not_restored",
        "opencode_message_type_not_restored",
    } <= set(row.warnings)
    assert row.target_session_id == target_session_id("opencode", _SID)
    directory = config / "sessions" / row.target_session_id
    transcript = Transcript(directory)
    entries = transcript.entries()
    (compaction,) = (entry for entry in entries if entry.type == "compaction")
    assert compaction.ts == 4
    assert compaction.payload["first_kept_entry_id"] == compaction.id
    assert "preserved_user_turns" not in compaction.payload
    saved = compaction.payload["preserve_data"]["source_snapshot"]
    assert saved["summary"] == "A shorthand recap of the older work."
    assert saved["recent"] == "The last source exchange, already flattened."
    assert saved["request_usage"] == {
        "input": 12,
        "output": 3,
        "reasoning": 0,
        "cache_read": 1,
        "cache_write": 0,
    }
    assert saved["source_context_limits_available"] is False
    checkpoint, *active = transcript.build_llm_history()
    assert isinstance(checkpoint, CustomMessage)
    assert saved["summary"] in checkpoint.details["summary"]
    assert saved["recent"] in checkpoint.details["summary"]
    assert all(isinstance(item, Message) for item in active)
    assert [msg.role for msg in active] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "user",
    ]
    assert [msg.text for msg in active] == [
        "Describe the backed image.",
        "I'll report the historical fixture result.",
        "Lookup result",
        "",
        "Lookup failed in source",
        "Continue here",
    ]
    a, b = active[1].tool_calls[0], active[3].tool_calls[0]
    assert a.id != b.id and [a.id, b.id] == [active[2].tool_call_id, active[4].tool_call_id]
    assert a.name == b.name == "fixture_lookup"
    assert a.arguments == {"index": 5} and b.arguments == {"index": 6}
    assert not active[2].is_error and active[4].is_error
    assert all(
        [block.data for block in active[i].content if isinstance(block, ImageContent)] == [png]
        for i in (0, 2)
    )
    assert [entry.ts for entry in entries if entry.id in {msg.id for msg in active}] == [
        7,
        8,
        8.3,
        9,
        9.5,
        10,
    ]
    raw = transcript.path.read_bytes()
    assert b"Archive this question" in raw
    for omitted in (
        b"Historical instruction",
        b"fictional-provider-token",
        b"nonportable-model-state",
        b"omitted response body",
        b"never-fetch",
        b"never-read",
    ):
        assert omitted not in raw
    session_info = next(
        entry.payload["details"]
        for entry in entries
        if entry.payload.get("custom_type") == "import_source_provenance"
        and entry.payload["details"]["record"] == "session_info"
    )
    assert session_info["fork_boundary"] == {"type": "through", "message_id": "msg_source_fork"}
    assert session_info["agent"] == "build"
    info = manifest.read_manifest(directory)
    assert info is not None and info["fork_parent_source_id"] == "ses_original"
    assert info["active_leaf_source_id"] == "msg_followup"
    assert info["model_history"][-1]["model"] == "fixture/text-model#small"

    again = await HarnessImportService(config).import_sessions(request)
    assert [(item.outcome, item.target_session_id) for item in again.sessions] == [
        ("skipped_already_imported", row.target_session_id)
    ]
    assert transcript.path.read_bytes() == raw and source_path.read_bytes() == original


@pytest.mark.asyncio
async def test_new_export_of_same_id_is_a_copy_not_an_append(staged):
    config, path = staged
    request = _request(_SID)
    first = (await HarnessImportService(config).import_sessions(request)).sessions[0]
    old = Transcript(config / "sessions" / first.target_session_id)
    raw = old.path.read_bytes()
    path.write_bytes(path.read_bytes().replace(b"Continue here", b"Continue in the newer export"))
    current_source = path.read_bytes()
    second = (await HarnessImportService(config).import_sessions(request)).sessions[0]
    assert second.outcome == "imported" and second.target_session_id != first.target_session_id
    directory = config / "sessions" / second.target_session_id
    payload = manifest.read_manifest(directory)
    assert (
        payload is not None and payload["predecessor_target_session_id"] == first.target_session_id
    )
    history = Transcript(directory).build_llm_history()
    assert history[-1].text == "Continue in the newer export"
    again = (await HarnessImportService(config).import_sessions(request)).sessions[0]
    assert again.outcome == "skipped_already_imported"
    assert again.target_session_id == second.target_session_id
    assert old.path.read_bytes() == raw and path.read_bytes() == current_source


@pytest.mark.asyncio
async def test_discovery_keeps_forks_and_gates_children_on_parent(staged):
    config, path = staged
    child = _read(path)
    child["info"].update(id="ses_child", parentID=_SID)
    child["info"].pop("fork")
    child["messages"] = [dict(id="msg_child", type="user", time={"created": 3000}, text="child")]
    _stage(path.with_name("child.json"), child)
    orphan = _read(path)
    orphan["info"].update(id="ses_orphan", parentID="ses_missing")
    _stage(path.with_name("orphan.json"), orphan)
    cycle = _read(path)
    cycle["info"].update(id="ses_cycle", parentID="ses_cycle_peer")
    _stage(path.with_name("cycle.json"), cycle)
    cycle["info"].update(id="ses_cycle_peer", parentID="ses_cycle")
    _stage(path.with_name("cycle-peer.json"), cycle)
    service = HarnessImportService(config)
    assert [row.source_id for row in await service.list_sessions("opencode")] == [_SID]
    found = await service.list_sessions("opencode", include_subagents=True)
    all_rows = {row.source_id: row for row in found}
    assert all_rows["ses_child"].parent_source_id == _SID
    assert all_rows["ses_child"].kind == "subagent"
    assert {row.source_id for row in found if row.availability == "full"} == {_SID, "ses_child"}
    assert all_rows["ses_orphan"].warnings == ["opencode_parent_export_unavailable"]
    refused = await service.import_sessions(_request("ses_child"))
    assert not refused.sessions and refused.warnings[0].code == "session_not_found"
    allowed = await service.import_sessions(_request("ses_child", children=True))
    (row,) = allowed.sessions
    assert row.outcome == "imported"
    directory = config / "sessions" / row.target_session_id
    assert manifest.read_manifest(directory)["parent_source_session_id"] == _SID
    assert not (config / "sessions" / target_session_id("opencode", _SID)).exists()


@pytest.mark.asyncio
async def test_dedup_and_recognized_unsupported_exports(staged):
    config, path = staged
    original = path.read_bytes()
    path.with_name("same.json").write_bytes(original)
    prior = _read(path)
    prior["info"].update(id="ses_legacy", directory="/synthetic-project")
    del prior["info"]["location"]
    prior["messages"] = [{"info": {"id": "msg_legacy", "role": "user"}, "parts": []}]
    _stage(path.with_name("legacy.json"), prior)
    service = HarnessImportService(config)
    rows = {row.source_id: row for row in await service.list_sessions("opencode")}
    assert rows[_SID].availability == "full"
    assert "opencode_duplicate_export_skipped" in rows[_SID].warnings
    assert rows["ses_legacy"].availability == "unsupported"
    assert "opencode_export_schema_unsupported" in rows["ses_legacy"].warnings
    changed = _read(path)
    changed["messages"][0]["text"] = "Conflicting same-ID snapshot"
    _stage(path.with_name("changed.json"), changed)
    result = await service.import_sessions(_request(_SID, "ses_legacy", "ses_missing"))
    assert {row.source_id: row.outcome for row in result.sessions} == {
        _SID: "metadata_only",
        "ses_legacy": "metadata_only",
    }
    assert "opencode_conflicting_exports_for_id" in next(
        row.warnings for row in result.sessions if row.source_id == _SID
    )
    assert any(warning.code == "session_not_found" for warning in result.warnings)
    assert not (config / "sessions").exists() and path.read_bytes() == original


@pytest.mark.asyncio
async def test_revert_boundary_is_inclusive_and_dangling_is_unsupported(staged):
    config, path = staged
    document = _read(path)
    document["info"]["revert"] = {
        "messageID": "msg_recap",
        "files": [{"file": "../../../sentinel", "patch": "not applied"}],
    }
    _stage(path, document)
    service = HarnessImportService(config)
    changed = await service.import_sessions(_request(_SID))
    (row,) = changed.sessions
    assert row.outcome == "imported" and row.compactions == 0
    history = Transcript(config / "sessions" / row.target_session_id).build_llm_history()
    assert [msg.text for msg in history] == ["Archive this question"]
    assert "opencode_staged_revert_applied_without_file_changes" in row.warnings
    document["info"]["revert"]["messageID"] = "msg_absent"
    _stage(path, document)
    denied = await service.import_sessions(_request(_SID))
    assert denied.sessions[0].outcome == "metadata_only"
    assert "opencode_revert_boundary_unsupported" in denied.sessions[0].warnings


@pytest.mark.asyncio
async def test_source_rejects_links_bad_ids_and_oversized_or_malformed_json(staged):
    config, path = staged
    inbox = path.parent
    outside = config / "outside.json"
    outside.write_bytes(path.read_bytes().replace(_SID.encode(), b"ses_outside"))
    inbox.joinpath("linked.json").symlink_to(outside)
    os.link(outside, inbox / "hardlinked.json")
    os.mkfifo(inbox / "fifo.json")
    with inbox.joinpath("huge.json").open("wb") as handle:
        handle.truncate(store.MAX_LINE_BYTES + 1)
    inbox.joinpath("malformed.json").write_bytes(b"{")
    invalid = _read(path)
    invalid["info"]["id"] = "ses_../not-valid"
    _stage(inbox / "unsafe-id.json", invalid)
    inbox.joinpath("invalid name.json").write_bytes(outside.read_bytes())
    (inbox / "subdir").mkdir()
    shutil.copyfile(outside, inbox / "subdir" / "nested.json")
    service = HarnessImportService(config)
    preview = await service.preview(ImportRequest(sources=["opencode"], all=True))
    assert [row["source_id"] for row in preview.sessions] == [_SID]
    assert {
        "opencode_export_unreadable",
        "opencode_unsafe_export_file",
        "opencode_unsafe_filename",
        "opencode_export_over_import_cap",
        "opencode_invalid_json",
        "opencode_invalid_session_id",
    } <= {warning.code for warning in preview.warnings}
    assert not (config / "sessions").exists()


@pytest.mark.parametrize("tamper", ["replace", "link", "delete", "redirect_inbox"])
@pytest.mark.asyncio
async def test_product_reread_refuses_after_selection(staged, tamper):
    config, path = staged
    service = HarnessImportService(config)
    original = path.read_bytes()
    outside = config / "foreign"
    outside.mkdir()
    (outside / path.name).write_bytes(original)

    def change(progress):
        if progress.phase != "session":
            return
        if tamper == "replace":
            path.write_bytes(original.replace(b"Continue here", b"TAMPERED same ID"))
        elif tamper == "link":
            path.unlink()
            path.symlink_to(outside / path.name)
        elif tamper == "delete":
            path.unlink()
        elif tamper == "redirect_inbox":
            path.parent.rename(path.parent.with_name("original-open-code"))
            path.parent.symlink_to(outside, target_is_directory=True)

    result = await service.import_sessions(_request(_SID), progress=change)
    (row,) = result.sessions
    expected = (
        "opencode_selected_export_changed"
        if tamper == "replace"
        else ("opencode_selected_export_unreadable")
    )
    assert row.outcome == "failed" and any(expected in warning for warning in row.warnings)
    assert not (config / "sessions").exists() and (outside / path.name).read_bytes() == original


@pytest.mark.asyncio
async def test_mapping_reread_pins_same_bytes_as_fingerprint(staged, monkeypatch):
    config, path = staged
    get_fingerprint = OpenCodeAdapter.snapshot_fingerprint

    def swap_after_fingerprint(adapter, session):
        finger = get_fingerprint(adapter, session)
        path.write_bytes(path.read_bytes().replace(b"Continue here", b"Swapped"))
        return finger

    monkeypatch.setattr(OpenCodeAdapter, "snapshot_fingerprint", swap_after_fingerprint)
    result = await HarnessImportService(config).import_sessions(_request(_SID))
    assert result.sessions[0].outcome == "failed"
    assert "opencode_selected_export_changed" in result.sessions[0].warnings[0]
    assert not (config / "sessions" / target_session_id("opencode", _SID)).exists()


@pytest.mark.asyncio
async def test_invalid_embedded_images_leave_text_and_warn(staged):
    config, path = staged
    document = _read(path)
    attachment = document["messages"][5]["files"][0]
    attachment["mime"] = "image/jpeg"  # PNG under a false label.
    invalid = dict(attachment, mime="image/png", data="%%invalid%%")
    truncated = dict(attachment, mime="image/png", data=attachment["data"][:-4])
    document["messages"][5]["files"] = [attachment, invalid, truncated]
    _stage(path, document)
    result = await HarnessImportService(config).import_sessions(_request(_SID))
    (row,) = result.sessions
    assert row.outcome == "imported"
    assert {
        "opencode_image_payload_invalid",
        "opencode_attachment_bytes_invalid",
    } <= set(row.warnings)
    _, user, *_ = Transcript(config / "sessions" / row.target_session_id).build_llm_history()
    assert user.text == "Describe the backed image."
    assert not any(isinstance(block, ImageContent) for block in user.content)


@pytest.mark.asyncio
async def test_one_real_tool_approval_includes_opencode_and_omp(staged, isolated, monkeypatch):
    config, path = staged
    home, _ = isolated
    omp = home / ".omp" / "agent" / "sessions"
    shutil.copytree(_FIXTURES / "omp" / "sessions", omp)
    original = path.read_bytes()
    jobs = ImportJobRegistry()
    monkeypatch.setattr(harness_import_tool, "JOBS", jobs)
    monkeypatch.setattr(harness_import_tool, "_PREVIEWS", OrderedDict())
    approvals = []

    async def approve(name, description):
        approvals.append((name, description))
        assert not (config / "sessions").exists()
        # `all` approves the discovered IDs, not new files that arrive later.
        path.with_name("late.json").write_bytes(original.replace(_SID.encode(), b"ses_late"))
        return True

    context = ToolContext(cwd=str(home), session_id="synthetic-opencode", request_approval=approve)
    args = {"sources": ["opencode", "omp"], "all": True, "include_memory": False}
    preview = await _agent_call(context, {"op": "preview", **args})
    assert not preview.is_error and _details(preview)["total_sessions"] == 2
    assert not approvals and not jobs.jobs
    token = _details(preview)["preview_token"]
    started = await _agent_call(
        context, {"op": "import", "confirm": True, "preview_token": token, **args}
    )
    assert not started.is_error and len(approvals) == 1 and len(jobs.jobs) == 1
    assert approvals[0][0] == "harness_import" and "OpenCode" in approvals[0][1]
    job_id = _details(started)["job_id"]
    job = jobs.get(job_id)
    assert job is not None and job.task is not None
    await job.task
    status = await _agent_call(context, {"op": "status", "job_id": job_id})
    result = _details(status)["result"]
    assert result["state"] == "done"
    assert {(row["source"], row["source_id"], row["outcome"]) for row in result["sessions"]} == {
        ("omp", "omp-synthetic", "imported"),
        ("opencode", _SID, "imported"),
    }
    assert len(approvals) == 1 and path.read_bytes() == original
    assert not (config / "sessions" / target_session_id("opencode", "ses_late")).exists()
