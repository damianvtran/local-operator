"""Synthetic transfer shaped by OpenCode's pinned CLI specimen and v2 schema.

anomalyco/opencode@1f4d07a: packages/cli/test/import-export.test.ts and
packages/schema/src/{session-transfer,session-message,prompt,tool}.ts.
"""

from __future__ import annotations

import base64
import hashlib
import importlib
import json
import os
import shutil
import socket
from collections import OrderedDict
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from local_operator.analytics import recorder as analytics
from local_operator.compaction import tokens
from local_operator.harness.types import (
    AgentMessage,
    CustomMessage,
    ImageContent,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    TextContent,
    ToolContext,
)
from local_operator.harness_import import manifest, store
from local_operator.harness_import.jobs import ImportJobRegistry
from local_operator.harness_import.service import (
    HarnessImportService,
    target_session_id,
)
from local_operator.harness_import.sources import opencode
from local_operator.harness_import.sources.opencode import OpenCodeAdapter
from local_operator.harness_import.types import ImportRequest
from local_operator.providers.clients import _messages_to_openai_responses
from local_operator.session.session import Session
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


def _messages(history: list[AgentMessage]) -> list[Message]:
    messages: list[Message] = []
    for row in history:
        assert isinstance(row, Message), row
        messages.append(row)
    return messages


def _event(suffix: str, kind: str, created: int, **fields: Any) -> dict[str, Any]:
    return {"id": f"msg_{suffix}", "type": kind, "time": {"created": created}, **fields}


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
    checkpoint, *history = transcript.build_llm_history()
    assert isinstance(checkpoint, CustomMessage)
    assert saved["summary"] in checkpoint.details["summary"]
    assert saved["recent"] in checkpoint.details["summary"]
    active = _messages(history)
    assert [msg.role for msg in active] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "user",
    ]
    assert [msg.text for msg in active] == [
        "Describe the backed image.\n\n[opencode_attachment:text/plain]\ntext",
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
async def test_cold_portable_compaction_import_does_not_load_tokenizer(staged, monkeypatch):
    config, source = staged
    cache = config / "empty-tokenizer-cache"
    cache.mkdir()
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(cache))
    # A Python process may also have cached tiktoken's encoding object during
    # an unrelated test. Clear both in-memory layers, not just the disk cache.
    try:
        registry = importlib.import_module("tiktoken.registry")
    except ImportError:
        pass  # The optional tokenizer extra is not needed to run the importer.
    else:
        monkeypatch.setattr(registry, "ENCODINGS", {})
    tokens.reset_tokenizer_state()
    loader = Mock(wraps=tokens._load_encoding)
    monkeypatch.setattr(tokens, "_load_encoding", loader)
    outbound: list[tuple[Any, ...]] = []

    def block_outbound(*args, **kwargs):
        outbound.append(args)
        raise OSError("synthetic offline import")

    monkeypatch.setattr(socket, "getaddrinfo", block_outbound)
    monkeypatch.setattr(socket, "create_connection", block_outbound)
    monkeypatch.setattr(socket.socket, "connect", block_outbound)
    monkeypatch.setattr(socket.socket, "connect_ex", block_outbound)
    try:
        before = source.read_bytes()
        result = await HarnessImportService(config).import_sessions(_request(_SID))
        assert not outbound, "import attempted outbound socket I/O"
        loader.assert_not_called()
        (row,) = result.sessions
        assert (row.outcome, row.compactions) == ("imported", 1)
        transcript = Transcript(config / "sessions" / row.target_session_id)
        (cut,) = (entry for entry in transcript.entries() if entry.type == "compaction")
        assert (
            cut.payload["tokens_before"] == tokens.approx_text_tokens("Archive this question") > 0
        )
        assert not list(cache.iterdir()) and source.read_bytes() == before
    finally:
        tokens.reset_tokenizer_state()


@pytest.mark.asyncio
async def test_native_resume_keeps_hosted_pair_and_historical_text_in_order(staged, monkeypatch):
    config, path = staged
    document = _read(path)
    png = document["messages"][5]["files"][0]["data"]
    external = config / "never-read.txt"
    external.write_text("MUST-NOT-READ-ATTACHMENT", encoding="utf-8")
    shell_target = config / "never-run"
    text_data = base64.b64encode(
        "Backed café fixture\nAPI_TOKEN=synthetic_redaction_value".encode()
    ).decode()
    tool_text = base64.b64encode(b"Backed result attachment").decode()
    tool = document["messages"][6]["content"][1]
    tool.update(executed=True, providerResultState={"response": "PRIVATE-TOOL-STATE"})
    tool["state"]["content"][2:] = [
        {"type": "text", "text": "After image"},
        {"type": "file", "mime": "text/plain", "uri": f"data:text/plain;base64,{tool_text}"},
    ]
    local_tool = document["messages"][7]["content"][0]
    local_tool.update(id="local-call", time={"created": 8050, "completed": 8100})
    document["messages"][6]["content"] = [
        local_tool,
        {
            "type": "text",
            "text": "Before hosted pair",
            "state": {"signature": "PRIVATE-TEXT-STATE"},
        },
        tool,
        {"type": "text", "text": "After hosted pair"},
    ]
    del document["messages"][7]
    fixture_history = [
        _event(
            "shell",
            "shell",
            6100,
            shellID="sh_fixture",
            status="exited",
            exit=0,
            command=f"touch '{shell_target}'",
            output={"output": "Saved shell output", "cursor": 18, "size": 18, "truncated": False},
        ),
        _event(
            "background",
            "shell",
            6200,
            shellID="sh_background",
            status="exited",
            command="SKIP-BACKGROUND-DUPLICATE",
            metadata={"background": True},
        ),
        _event(
            "running",
            "shell",
            6300,
            shellID="sh_running",
            status="running",
            command="SKIP-UNSETTLED-COMMAND",
        ),
        _event("synthetic", "synthetic", 6400, text="Saved synthetic completion"),
        _event(
            "skill", "skill", 6500, skill="skl_fixture", name="test", text="Saved skill context"
        ),
    ]
    prompt = document["messages"][5]
    prompt["files"] = [
        prompt["files"][0],
        {
            "mime": "text/plain",
            "data": text_data,
            "source": {"type": "uri", "uri": external.as_uri()},
        },
        {"mime": "text/plain", "data": "", "source": {"type": "uri", "uri": external.as_uri()}},
        {"mime": "text/plain", "data": "/w==", "source": {"type": "inline"}},
        {"mime": "text/plain", "data": "AAE=", "source": {"type": "inline"}},
        {"mime": "application/pdf", "data": "AAE=", "source": {"type": "inline"}},
    ]
    document["messages"][5:5] = fixture_history
    original = _stage(path, document).read_bytes()
    result = await HarnessImportService(config).import_sessions(
        ImportRequest(
            session_ids={"opencode": [_SID]}, include_memory=True, include_instructions=True
        )
    )
    (row,) = result.sessions
    assert row.outcome == "imported" and row.tool_calls == row.tool_results == 2
    assert result.memory_imported == 0 and not result.memory_review_paths
    assert not result.instruction_review_paths and not shell_target.exists()
    assert {
        "opencode_unsettled_message_skipped",
        "opencode_provider_state_not_restored",
        "opencode_external_attachment_not_restored",
        "opencode_attachment_bytes_invalid",
        "opencode_attachment_mime_not_restored",
    } <= set(row.warnings)
    assert row.redactions >= 1

    transcript = Transcript(config / "sessions" / row.target_session_id)
    checkpoint, *tail = transcript.build_llm_history()
    assert isinstance(checkpoint, CustomMessage)
    shell, synthetic, skill, user, local, failed, before, output, after, followup = _messages(tail)
    assert [shell.role, synthetic.role, skill.role] == ["user", "user", "user"]
    assert not any(item.tool_calls for item in (shell, synthetic, skill))
    assert shell.text.startswith("[opencode_history:shell]") and "Saved shell output" in shell.text
    assert synthetic.text == "[opencode_history:synthetic]\nSaved synthetic completion"
    assert skill.text == "[opencode_history:skill]\nSaved skill context"
    assert [type(block) for block in user.content] == [TextContent, ImageContent, TextContent]
    assert "[opencode_attachment:text/plain]\nBacked café fixture" in user.text
    assert (before.text, after.text, followup.text) == (
        "Before hosted pair",
        "After hosted pair",
        "Continue here",
    )
    assert [type(block) for block in output.content] == [
        TextContent,
        ImageContent,
        TextContent,
        TextContent,
    ]
    assert before.tool_calls[0].id == output.tool_call_id
    assert local.tool_calls[0].id == failed.tool_call_id and failed.is_error

    wire: list[dict[str, Any]] = []

    async def stream(request, _signal):
        wire.extend(_messages_to_openai_responses(request.messages, request.model, request=request))
        yield StreamTextDelta(delta="Persisted fixture reply")
        yield StreamEndEvent(stop_reason="stop")

    with monkeypatch.context() as native:
        # Analytics is not part of replay. A test-local sink keeps its
        # process-wide SQLite writer out of this native continuation check.
        native.setattr(analytics, "_recorder", Mock(spec=analytics.AnalyticsRecorder))
        session = Session(
            model=ModelSpec(provider="openai", model_id="gpt-4.1"),
            stream_fn=stream,
            tools=[],
            transcript=transcript,
            cwd=str(config),
            session_id=row.target_session_id,
            system_blocks_provider=lambda: [],
        )
        try:
            await session.prompt("Native fixture continuation")
        finally:
            await session.dispose()
    pair_index = next(
        i for i, item in enumerate(wire) if item.get("call_id") == output.tool_call_id
    )
    local_call, local_answer, prior, call, answer, following = wire[pair_index - 3 : pair_index + 3]
    assert local_call["type"] == "function_call" and local_answer["type"] == "function_call_output"
    assert local_call["call_id"] == local_answer["call_id"] == failed.tool_call_id
    assert prior == {"role": "assistant", "content": "Before hosted pair"}
    assert call["type"] == "function_call" and answer["type"] == "function_call_output"
    assert call["call_id"] == answer["call_id"] == output.tool_call_id
    assert answer["output"] == [
        {"type": "input_text", "text": "Lookup result"},
        {"type": "input_image", "image_url": f"data:image/png;base64,{png}"},
        {"type": "input_text", "text": "After image"},
        {
            "type": "input_text",
            "text": "\n\n[opencode_attachment:text/plain]\nBacked result attachment",
        },
    ]
    assert following == {
        "role": "assistant",
        "content": [{"type": "output_text", "text": "After hosted pair"}],
    }
    saved = transcript.path.read_bytes()
    resumed = json.dumps(wire, ensure_ascii=False)
    assert all(
        marker in resumed
        for marker in (
            "A shorthand recap",
            "The last source exchange",
            "Saved shell output",
            "Saved skill context",
            "Saved synthetic completion",
            "Backed café fixture",
            "Native fixture continuation",
        )
    )
    assert "Archive this question" not in resumed and b"Archive this question" in saved
    for omitted in (
        "PRIVATE-",
        "SKIP-",
        "fictional-provider-token",
        "MUST-NOT-READ-ATTACHMENT",
        external.as_uri(),
        "synthetic_redaction_value",
    ):
        assert omitted not in resumed and omitted.encode() not in saved
    assert b"Persisted fixture reply" in saved and not shell_target.exists()
    assert path.read_bytes() == original and external.read_text() == "MUST-NOT-READ-ATTACHMENT"


@pytest.mark.asyncio
async def test_unusable_siblings_are_unsupported_and_unchanged_retry_is_safe(staged):
    config, good = staged
    original = good.read_bytes()
    invalid = {
        "unknown": (_event("unknown", "foreign-shape", 1000), "opencode_message_type_not_restored"),
        "unsettled": (
            _event("running", "assistant", 1000, content=[]),
            "opencode_unsettled_message_skipped",
        ),
        "reasoning_only": (
            _event("reasoning", "assistant", 1000, content=[{"type": "reasoning"}])
            | {"time": {"created": 1000, "completed": 1100}},
            "opencode_reasoning_not_restored",
        ),
        "missing_file": (
            _event(
                "file",
                "user",
                1000,
                text=" ",
                files=[
                    {
                        "mime": "text/plain",
                        "data": "",
                        "source": {"type": "uri", "uri": "file:///unbacked"},
                    }
                ],
            ),
            "opencode_external_attachment_not_restored",
        ),
    }
    pinned = {good: original}
    for name, (entry, _) in invalid.items():
        broken = _read(good)
        broken["info"]["id"] = f"ses_{name}"
        broken["messages"] = [entry]
        fixture = _stage(good.with_name(f"{name}.json"), broken)
        pinned[fixture] = fixture.read_bytes()
    corrupt = good.with_name("corrupt.json")
    corrupt.write_bytes(b"{")
    pinned[corrupt] = corrupt.read_bytes()

    request = ImportRequest(sources=["opencode"], all=True, include_memory=False)
    service = HarnessImportService(config)
    preview = await service.preview(request)
    rows = {item["source_id"]: item for item in preview.sessions}
    assert rows[_SID]["availability"] == "full"
    assert "opencode_invalid_json" in {warning.code for warning in preview.warnings}
    for name, (_, reason) in invalid.items():
        assert rows[f"ses_{name}"]["availability"] == "unsupported"
        assert {"opencode_export_schema_unsupported", reason} <= set(
            rows[f"ses_{name}"]["warnings"]
        )
    for expected in ("imported", "skipped_already_imported"):
        result = await service.import_sessions(request)
        assert result.state == "done"
        assert {row.source_id: row.outcome for row in result.sessions} == {
            _SID: expected,
            **dict.fromkeys((f"ses_{name}" for name in invalid), "metadata_only"),
        }
        assert {item.name for item in (config / "sessions").iterdir()} == {
            target_session_id("opencode", _SID)
        }
        assert all(path.read_bytes() == raw for path, raw in pinned.items())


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
    last = Transcript(directory).build_llm_history()[-1]
    assert isinstance(last, Message) and last.text == "Continue in the newer export"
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
    # A parent expands only along a complete, unambiguous staged chain.
    grandchild = _read(path.with_name("child.json"))
    grandchild["info"].update(id="ses_grandchild", parentID="ses_child")
    _stage(path.with_name("grandchild.json"), grandchild)
    preview = await service.preview(_request(_SID, children=True))
    assert {r["source_id"] for r in preview.sessions} == {_SID, "ses_child", "ses_grandchild"}
    assert (await service.preview(_request(_SID))).total_sessions == 1
    refused = await service.import_sessions(_request("ses_child"))
    assert not refused.sessions and refused.warnings[0].code == "session_not_found"
    allowed = await service.import_sessions(_request("ses_child", children=True))
    assert {s.source_id for s in allowed.sessions} == {"ses_child", "ses_grandchild"}
    row = next(s for s in allowed.sessions if s.source_id == "ses_child")
    assert row.outcome == "imported"
    directory = config / "sessions" / row.target_session_id
    imported = manifest.read_manifest(directory)
    assert imported is not None and imported["parent_source_session_id"] == _SID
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
    assert [msg.text for msg in _messages(history)] == ["Archive this question"]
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
    assert isinstance(user, Message) and user.text == "Describe the backed image."
    assert not any(isinstance(block, ImageContent) for block in user.content)


@pytest.mark.asyncio
async def test_real_approval_pins_staged_opencode_version_and_availability(staged, monkeypatch):
    config, source = staged
    original = source.read_bytes()
    stable = original.replace(_SID.encode(), b"ses_approved_sibling")
    sibling = source.with_name("sibling.json")
    sibling.write_bytes(stable)
    promoted = original.replace(_SID.encode(), b"ses_promoted")
    unavailable = _read(source)
    unavailable["info"]["id"] = "ses_promoted"
    unavailable["messages"] = [{"info": {"id": "msg_v1"}, "parts": []}]
    legacy = _stage(source.with_name("legacy.json"), unavailable)
    legacy_before = legacy.read_bytes()
    marker = "Same ID, unapproved body"
    swapped = original.replace(b"Continue here", marker.encode())
    jobs = ImportJobRegistry()
    monkeypatch.setattr(harness_import_tool, "JOBS", jobs)
    monkeypatch.setattr(harness_import_tool, "_PREVIEWS", OrderedDict())
    approvals: list[str] = []

    async def approve(_tool: str, summary: str) -> bool:
        approvals.append(summary)
        if len(approvals) == 1:
            assert not jobs.jobs and not (config / "sessions").exists()
            source.write_bytes(swapped)
            legacy.write_bytes(promoted)
        return True

    context = ToolContext(
        cwd=str(config), session_id="synthetic-opencode-staged", request_approval=approve
    )
    args = {"source": "opencode", "all": True, "include_memory": False}
    preview = await _agent_call(context, {"op": "preview", **args})
    assert not preview.is_error and not approvals
    assert {row["source_id"]: row["availability"] for row in _details(preview)["sessions"]} == {
        _SID: "full",
        "ses_approved_sibling": "full",
        "ses_promoted": "unsupported",
    }

    async def import_status(scope: dict[str, Any], token: str) -> dict[str, Any]:
        started = await _agent_call(
            context, {"op": "import", "confirm": True, "preview_token": token, **scope}
        )
        assert not started.is_error, started.text
        job_id = _details(started)["job_id"]
        job = jobs.get(job_id)
        assert job is not None and job.task is not None
        await job.task
        status = await _agent_call(context, {"op": "status", "job_id": job_id})
        result = _details(status)["result"]
        assert result["state"] == "done", status.text
        return result

    result = await import_status(args, _details(preview)["preview_token"])
    assert len(approvals) == 1 and "3 selected: OpenCode" in approvals[0]
    assert {row["source_id"]: row["outcome"] for row in result["sessions"]} == {
        _SID: "failed",
        "ses_approved_sibling": "imported",
        "ses_promoted": "failed",
    }
    assert {
        row["session_id"]
        for row in result["warnings"]
        if row["code"] == "snapshot_changed_since_preview"
    } == {_SID, "ses_promoted"}
    assert {target.name for target in (config / "sessions").iterdir()} == {
        target_session_id("opencode", "ses_approved_sibling")
    }
    public = json.dumps([_details(preview), result, approvals])
    assert all(item not in public for item in ("snapshot_digest", "snapshot_identities", marker))
    assert all(
        hashlib.sha256(raw).hexdigest() not in public
        for raw in (original, stable, legacy_before, swapped, promoted)
    )

    # A fresh preview/approval can intentionally select the now-current bytes.
    selected = {"session_ids": {"opencode": [_SID, "ses_promoted"]}, "include_memory": False}
    new_preview = await _agent_call(context, {"op": "preview", **selected})
    assert not new_preview.is_error
    current = await import_status(selected, _details(new_preview)["preview_token"])
    assert len(approvals) == 2 and {
        row["source_id"]: row["outcome"] for row in current["sessions"]
    } == {
        _SID: "imported",
        "ses_promoted": "imported",
    }
    target = Transcript(config / "sessions" / target_session_id("opencode", _SID))
    last = target.build_llm_history()[-1]
    assert isinstance(last, Message) and last.text == marker
    assert (source.read_bytes(), legacy.read_bytes(), sibling.read_bytes()) == (
        swapped,
        promoted,
        stable,
    )


@pytest.mark.asyncio
async def test_real_approval_isolates_deep_opencode_tool_input(staged, monkeypatch):
    config, sibling = staged
    sibling_bytes = sibling.read_bytes()
    args = {"source": "opencode", "all": True, "include_memory": False}
    selected_id, late_id = "ses_deep_selected", "ses_deep_unapproved"
    marker = "synthetic-deep-tool-leaf"

    def deep_export(sid: str, *, with_prompt: bool) -> bytes:
        document = _read(sibling)
        document["info"]["id"] = sid
        document["messages"] = [
            *([_event("prompt", "user", 1, text="A valid first message")] if with_prompt else []),
            {
                **_event("deep", "assistant", 2),
                "time": {"created": 2, "completed": 3},
                "content": [
                    {
                        "type": "tool",
                        "name": "read",
                        "id": "deep",
                        "state": {"status": "completed", "input": {"nested": marker}},
                    }
                ],
            },
        ]
        # Encode directly: the source parser accepts this shape at the depth
        # exercised in review, even when recursive consumers cannot replay it.
        nested = "[" * 995 + json.dumps(marker) + "]" * 995
        return json.dumps(document).replace(json.dumps(marker), nested).encode()

    selected = sibling.with_name("deep.json")
    late = sibling.with_name("00-late.json")
    selected_bytes = deep_export(selected_id, with_prompt=True)
    late_bytes = deep_export(late_id, with_prompt=False)
    selected.write_bytes(selected_bytes)
    jobs = ImportJobRegistry()
    monkeypatch.setattr(harness_import_tool, "JOBS", jobs)
    monkeypatch.setattr(harness_import_tool, "_PREVIEWS", OrderedDict())
    approvals: list[str] = []
    outbound: list[object] = []

    def deny_connect(_sock: socket.socket, address: object) -> None:
        outbound.append(address)
        raise AssertionError("OpenCode import must not connect")

    monkeypatch.setattr(socket.socket, "connect", deny_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", deny_connect)

    async def approve(_tool: str, summary: str) -> bool:
        approvals.append(summary)
        assert not jobs.jobs and not (config / "sessions").exists()
        late.write_bytes(late_bytes)
        return True

    context = ToolContext(
        cwd=str(config), session_id="synthetic-opencode-deep", request_approval=approve
    )
    preview = await _agent_call(context, {"op": "preview", **args})
    assert not preview.is_error and not approvals
    started = await _agent_call(
        context,
        {
            "op": "import",
            "confirm": True,
            "preview_token": _details(preview)["preview_token"],
            **args,
        },
    )
    assert not started.is_error, started.text
    job_id = _details(started)["job_id"]
    job = jobs.get(job_id)
    assert job is not None and job.task is not None
    await job.task
    status = await _agent_call(context, {"op": "status", "job_id": job_id})
    result = _details(status)["result"]
    assert result["state"] == "done", status.text
    assert len(approvals) == 1 and "2 selected: OpenCode" in approvals[0]
    assert {row["source_id"]: row["availability"] for row in _details(preview)["sessions"]} == {
        selected_id: "unsupported",
        _SID: "full",
    }
    assert {row["source_id"]: row["outcome"] for row in result["sessions"]} == {
        selected_id: "metadata_only",
        _SID: "imported",
    }
    assert {target.name for target in (config / "sessions").iterdir()} == {
        target_session_id("opencode", _SID)
    }
    assert not outbound
    rows = {row.source_id: row for row in OpenCodeAdapter(config).list_sessions()}
    public = json.dumps(
        [
            _details(preview),
            _details(started),
            result,
            approvals,
            preview.text,
            started.text,
            status.text,
        ]
    )
    assert all(
        field not in public
        for field in ("snapshot_digest", "snapshot_identities", marker, late_id, str(config))
    )
    for sid, path, raw in (
        (_SID, sibling, sibling_bytes),
        (selected_id, selected, selected_bytes),
        (late_id, late, late_bytes),
    ):
        digest = hashlib.sha256(raw).hexdigest()
        assert rows[sid].snapshot_digest == digest and digest not in public
        assert path.read_bytes() == raw
    for sid in (selected_id, late_id):
        assert rows[sid].availability == "unsupported"
        assert "opencode_tool_input_nesting_unsupported" in rows[sid].warnings


@pytest.mark.asyncio
async def test_tool_only_depth_boundary_and_worker_recheck(staged, monkeypatch):
    config, sibling = staged
    new_paths: dict[str, Path] = {}
    for sid, depth in (("ses_at_depth", 192), ("ses_over_depth", 193)):
        leaf: object = "terminal leaf"
        for level in range(1, depth):
            leaf = [leaf] if level % 2 else {"nested": leaf}
        document = _read(sibling)
        document["info"]["id"] = sid
        document["messages"] = [
            {
                "id": "msg_tool_only",
                "type": "assistant",
                "time": {"created": 2, "completed": 3},
                "content": [
                    {
                        "type": "tool",
                        "name": "read",
                        "id": "boundary",
                        "state": {"status": "completed", "input": {"nested": leaf}},
                    }
                ],
            }
        ]
        new_paths[sid] = _stage(sibling.with_name(f"{sid}.json"), document)
    empty = _read(sibling)
    empty["info"]["id"] = "ses_genuinely_empty"
    empty["messages"] = []
    empty_path = _stage(sibling.with_name("empty.json"), empty)
    before = {path: path.read_bytes() for path in (sibling, empty_path, *new_paths.values())}
    adapter = OpenCodeAdapter(config)
    with monkeypatch.context() as discovery:
        redact = Mock(side_effect=AssertionError("discovery must not redact tool arguments"))
        discovery.setattr(opencode, "redact_value", redact)
        rows = {row.source_id: row for row in adapter.list_sessions()}
        redact.assert_not_called()
    assert rows["ses_at_depth"].availability == "full"
    assert rows["ses_over_depth"].availability == "unsupported"
    assert rows["ses_genuinely_empty"].availability == "full"
    assert rows["ses_genuinely_empty"].message_count == 0

    scan = OpenCodeAdapter.scan

    def misclassified(adapter, *, snapshot_ids):
        result = scan(adapter, snapshot_ids=snapshot_ids)
        # Simulate a classification bug without changing the digest or on-disk
        # export. The worker must independently refuse before materialisation.
        for row in result.sessions:
            if row.source_id == "ses_over_depth":
                row.availability = "full"
        return result

    monkeypatch.setattr(OpenCodeAdapter, "scan", misclassified)
    result = await HarnessImportService(config).import_sessions(
        _request("ses_at_depth", "ses_over_depth")
    )
    assert result.state == "done"
    assert {row.source_id: row.outcome for row in result.sessions} == {
        "ses_at_depth": "imported",
        "ses_over_depth": "failed",
    }
    assert any(
        warning.session_id == "ses_over_depth"
        and "opencode_tool_input_nesting_unsupported" in warning.message
        for warning in result.warnings
    )
    target = target_session_id("opencode", "ses_at_depth")
    assert {p.name for p in (config / "sessions").iterdir()} == {target}
    call, reply = _messages(Transcript(config / "sessions" / target).build_llm_history())
    original = _read(new_paths["ses_at_depth"])["messages"][0]["content"][0]["state"]["input"]
    assert call.tool_calls[0].arguments == original
    assert reply.tool_call_id == call.tool_calls[0].id
    assert all(path.read_bytes() == raw for path, raw in before.items())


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
