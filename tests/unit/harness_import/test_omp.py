"""omp adapter: active branch, compaction anchor, custom messages, injection."""

from __future__ import annotations

import base64
import hashlib
import json

import pytest

from local_operator.harness.types import CustomMessage, ImageContent, Message
from local_operator.harness_import.mapping import MAX_IMAGE_BYTES
from local_operator.harness_import.service import HarnessImportService
from local_operator.harness_import.types import ImportRequest
from local_operator.session.transcript import Transcript

SOURCE = "omp"
SESSION_ID = "omp-synthetic"


@pytest.mark.asyncio
async def test_omp_active_branch_and_compaction(omp_store):
    home, config = omp_store
    service = HarnessImportService(config)
    sessions = await service.list_sessions(SOURCE)
    assert [row.source_id for row in sessions] == [SESSION_ID]
    assert sessions[0].title == "Synthetic omp session"

    result = await service.import_sessions(
        ImportRequest(sources=[SOURCE], session_ids={SOURCE: [SESSION_ID]})
    )
    row = result.sessions[0]
    assert row.outcome == "imported"
    assert row.compactions == 1
    assert row.tool_calls == 1
    assert row.tool_results == 1

    transcript = Transcript(config / "sessions" / row.target_session_id)
    entries = transcript.entries()
    raw = transcript.path.read_text()
    assert "inactive branch text" not in raw
    assert "private omp reasoning" not in raw
    assert "injected omp note" in raw
    assert "[imported from omp]" in raw

    compaction = next(entry for entry in entries if entry.type == "compaction")
    assert compaction.payload["summary"] == "OMP SUMMARY"
    assert compaction.payload["tokens_before"] == 4321
    anchor = next(
        entry for entry in entries if entry.id == compaction.payload["first_kept_entry_id"]
    )
    assert anchor.payload["content"][0]["text"] == "kept omp question"

    history = transcript.build_llm_history()
    assert isinstance(history[0], CustomMessage)
    assert history[0].details["summary"] == "OMP SUMMARY"
    texts = []
    for message in history[1:]:
        if isinstance(message, Message) and message.role == "user":
            texts.append(message.text)
    assert texts == [
        "first omp question",
        "kept omp question",
        "[imported from omp] injected omp note",
    ]

    # Tool call and result stay adjacent in source order and keep their ids.
    roles = [entry.payload.get("role") for entry in entries if entry.type == "message"]
    assert roles[:4] == ["user", "assistant", "tool", "assistant"]
    tool_entry = next(entry for entry in entries if entry.payload.get("role") == "tool")
    assert tool_entry.payload["tool_call_id"] == "call-omp-1"

    title = json.loads((config / "sessions" / row.target_session_id / "title.json").read_text())
    assert title["text"] == "Synthetic omp session"


@pytest.mark.asyncio
async def test_omp_branch_leaf_is_metadata_row(omp_store):
    """A trailing metadata custom row is the newest leaf; the walk must not stop."""
    home, config = omp_store
    path = home / ".omp" / "agent" / "sessions" / "--tmp--" / "omp-synthetic.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert records[-1]["type"] == "custom"
    service = HarnessImportService(config)
    result = await service.import_sessions(
        ImportRequest(sources=[SOURCE], session_ids={SOURCE: [SESSION_ID]})
    )
    transcript = Transcript(config / "sessions" / result.sessions[0].target_session_id)
    assert any(
        entry.type == "message"
        and entry.payload.get("content", [{}])[0].get("text") == "kept omp answer"
        for entry in transcript.entries()
    )


_PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X7ZkAAAAASUVORK5CYII="
)


@pytest.mark.asyncio
async def test_omp_recovers_tool_images_and_redacted_compaction_from_physical_leaf(omp_store):
    home, config = omp_store
    agent = home / ".omp" / "agent"
    path = agent / "sessions" / "--tmp--" / "omp-synthetic.jsonl"
    records = [json.loads(line) for line in path.read_bytes().splitlines()]
    by_id = {record.get("id"): record for record in records}
    blobs = agent / "blobs"
    blobs.mkdir()
    png_bytes = base64.b64decode(_PNG)
    valid = hashlib.sha256(png_bytes).hexdigest()
    (blobs / valid).write_bytes(png_bytes)
    (blobs / ("a" * 64)).write_bytes(png_bytes)  # mismatched SHA-256
    with (blobs / ("d" * 64)).open("wb") as oversized:
        oversized.truncate(MAX_IMAGE_BYTES + 1)
    outside = home / "outside.blob"
    outside.write_bytes(png_bytes + b"outside")
    linked = hashlib.sha256(outside.read_bytes()).hexdigest()
    (blobs / linked).symlink_to(outside)
    refs = [
        _PNG,
        f"blob:sha256:{valid}",
        f"blob:sha256:{linked}",
        str(outside),
        "https://example.invalid/image",
        f"blob:sha256:{'a' * 64}",
        f"blob:sha256:{'b' * 64}",
        f"blob:sha256:{'C' * 64}",
        f"blob:sha256:{'d' * 64}",
    ]
    by_id["r1"]["message"]["content"].extend(
        {"type": "image", "mimeType": "image/png", "data": ref} for ref in refs
    )
    by_id["u1"]["message"]["content"].append(
        {"type": "image", "mimeType": "image/png", "data": f"blob:sha256:{valid}"}
    )
    by_id["a1"]["message"]["content"].append(
        {"type": "image", "mimeType": "image/png", "data": _PNG}
    )
    by_id["branch-1"]["timestamp"] = by_id["meta1"]["timestamp"]
    compaction = by_id["c1"]
    compaction["details"]["nested"] = [{"note": "Bearer synthetic-nested-token-000123", "keep": 7}]
    compaction["preserveData"] = {
        "hookState": {"kept": True, "apiKey": "synthetic-plain-api-key-000123"},
        "snapcompact": {"frames": [{"data": f"blob:sha256:{valid}", "byteSize": len(png_bytes)}]},
        "openaiRemoteCompaction": {"compactionItem": {"encrypted_content": "opaque-sample-bytes"}},
    }
    compaction["shortSummary"] = "Short recap"
    compaction["method"] = "snapcompact"
    path.write_text("\n".join(map(json.dumps, records)) + "\n")
    original = path.read_bytes()

    service = HarnessImportService(config)
    result = await service.import_sessions(ImportRequest(sources=[SOURCE], all=True))
    row = result.sessions[0]
    assert row.outcome == "imported"
    directory = config / "sessions" / row.target_session_id
    transcript = Transcript(directory)
    entries = transcript.entries()
    tool = next(entry for entry in entries if entry.payload.get("role") == "tool")
    history = transcript.build_llm_history(through_id=tool.id)
    tool_message = next(
        message for message in history if isinstance(message, Message) and message.role == "tool"
    )
    assert [
        base64.b64decode(image.data)
        for image in tool_message.content
        if isinstance(image, ImageContent)
    ] == [png_bytes, png_bytes]
    assert [
        message.role
        for message in history
        if isinstance(message, Message)
        and any(isinstance(block, ImageContent) for block in message.content)
    ] == ["user", "assistant", "tool"]
    assert {
        "image_blob_sha256_mismatch",
        "image_blob_missing",
        "image_blob_unreadable",
        "image_blob_over_import_cap",
        "unsupported_image_reference",
    } <= set(row.warnings)

    raw = transcript.path.read_text()
    assert "inactive branch text" not in raw
    assert "synthetic-nested-token-000123" not in raw
    assert "synthetic-plain-api-key-000123" not in raw
    assert "opaque-sample-bytes" not in raw
    assert row.redactions >= 3
    stored = next(entry for entry in entries if entry.type == "compaction")
    assert set(stored.payload["preserve_data"]) == {"source_snapshot"}
    snapshot = stored.payload["preserve_data"]["source_snapshot"]
    assert snapshot["nested"][0]["keep"] == 7
    assert snapshot["preserve_data"]["hookState"]["kept"] is True
    assert snapshot["preserve_data"]["snapcompact"]["frames"][0]["data"] == f"blob:sha256:{valid}"
    assert snapshot["short_summary"] == "Short recap"
    assert snapshot["artifact_metadata"]["method"] == "snapcompact"
    assert (
        next(
            entry for entry in entries if entry.id == stored.payload["first_kept_entry_id"]
        ).payload["content"][0]["text"]
        == "kept omp question"
    )
    assert path.read_bytes() == original
    assert (blobs / valid).read_bytes() == png_bytes
    assert outside.read_bytes() == png_bytes + b"outside"
