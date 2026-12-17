"""omp adapter: active branch, compaction anchor, custom messages, injection."""

from __future__ import annotations

import base64
import hashlib
import json
import struct
import zlib
from io import BytesIO

import pytest
from PIL import Image

from local_operator.harness.types import CustomMessage, ImageContent, Message, ModelSpec
from local_operator.harness_import.manifest import read_manifest
from local_operator.harness_import.mapping import MAX_IMAGE_BYTES
from local_operator.harness_import.service import HarnessImportService
from local_operator.harness_import.types import IMAGE_BLOB_MISSING, ImportRequest
from local_operator.media import png_structure_fault
from local_operator.providers.clients import _messages_to_openai_responses
from local_operator.resume import recent_sessions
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
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGMQUDAAAACkAGE0Zn1yAAAAAElFTkSuQmCC"
)


@pytest.mark.asyncio
async def test_omp_recovers_tool_images_and_redacted_compaction_from_physical_leaf(
    omp_store,
):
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
    locator = "https://example.invalid/image?marker=foreign-locator"
    inline = "data:image/png;base64,synthetic-inline-test-bytes"
    compaction["details"]["nested"].extend([{"preview": inline}, {"image_url": locator}])
    compaction["preserveData"] = {
        "hookState": {"kept": True, "apiKey": "synthetic-plain-api-key-000123"},
        "snapcompact": {"frames": [{"data": f"blob:sha256:{valid}", "byteSize": len(png_bytes)}]},
        "openaiRemoteCompaction": {
            "compactionItem": {"encrypted_content": "opaque-sample-bytes"},
            "replacementHistory": [{"content": [{"image_url": locator}, {"data": inline}]}],
        },
        "anthropicCompaction": {"nested": [{"signature": "synthetic-signature-state"}]},
    }
    compaction.update(
        shortSummary=inline,
        method="snapcompact",
        tokensAfter=321,
        fromExtension=False,
        fromHook={"nested": [{"image_url": locator}]},
        providerReplayThroughEntryId=locator,
        warning={"data": inline},
    )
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
    for omitted in (
        locator,
        inline,
        f"blob:sha256:{valid}",
        "synthetic-signature-state",
    ):
        assert omitted not in raw
    assert "source_compaction_archive_provenance_only" in row.warnings
    stored = next(entry for entry in entries if entry.type == "compaction")
    assert stored.payload["summary"] == "OMP SUMMARY"
    assert stored.payload["preserve_data"] == {
        "source_snapshot": {
            "artifact_metadata": {
                "method": "snapcompact",
                "tokensAfter": 321,
                "fromExtension": False,
            },
            "omitted_archives": [
                "openaiRemoteCompaction",
                "anthropicCompaction",
                "snapcompact",
            ],
        }
    }
    assert (
        next(
            entry for entry in entries if entry.id == stored.payload["first_kept_entry_id"]
        ).payload["content"][0]["text"]
        == "kept omp question"
    )
    assert path.read_bytes() == original
    assert (blobs / valid).read_bytes() == png_bytes
    assert outside.read_bytes() == png_bytes + b"outside"


_TS = "2026-10-12T09:00:00.000Z"


def _entry(rid, parent, kind, **fields):
    return dict(type=kind, id=rid, parentId=parent, timestamp=_TS, **fields)


def _user(rid, parent, text, *images):
    return _entry(
        rid,
        parent,
        "message",
        message={"role": "user", "content": [{"type": "text", "text": text}, *images]},
    )


def _journal(agent, entries):
    path = agent / "sessions" / "--synthetic--" / f"{SESSION_ID}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    header = dict(type="session", version=3, id=SESSION_ID, timestamp=_TS, cwd="/synthetic")
    path.write_text("".join(json.dumps(record) + "\n" for record in [header, *entries]))
    return path


def _blob_ref(raw):
    return "blob:sha256:" + hashlib.sha256(raw).hexdigest()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("layout", "fault"),
    [
        pytest.param(("data",), None, id="original"),
        pytest.param(("empty", "data", "empty"), None, id="mixed"),
        pytest.param((), "no IDAT chunk before IEND", id="absent"),
        pytest.param(("empty",), "no nonempty IDAT chunk before IEND", id="empty"),
        pytest.param(("empty", "empty"), "no nonempty IDAT chunk before IEND", id="all-empty"),
    ],
)
async def test_omp_png_blob_requires_idat_payload(isolated, layout, fault):
    home, config = isolated
    agent = home / ".omp" / "agent"
    png = base64.b64decode(_PNG)
    # This fixture is IHDR, one IDAT, then IEND. Keep the positive controls'
    # pixel data identical while removing or inserting correctly framed IDATs.
    start, end = png.index(b"IDAT") - 4, png.index(b"IEND") - 4
    chunks = {
        "data": png[start:end],
        "empty": struct.pack(">I4sI", 0, b"IDAT", zlib.crc32(b"IDAT")),
    }
    raw = png[:start] + b"".join(chunks[kind] for kind in layout) + png[end:]
    digest = hashlib.sha256(raw).hexdigest()
    blobs = agent / "blobs"
    blobs.mkdir(parents=True)
    (blobs / digest).write_bytes(raw)
    image = {"type": "image", "mimeType": "image/png", "data": f"blob:sha256:{digest}"}
    _journal(agent, [_user("u1", None, "synthetic PNG", image)])

    result = await HarnessImportService(config).import_sessions(
        ImportRequest(sources=[SOURCE], all=True, include_memory=False)
    )
    (row,) = result.sessions
    assert row.outcome == "imported"
    history = Transcript(config / "sessions" / row.target_session_id).build_llm_history()
    messages = [message for message in history if isinstance(message, Message)]
    expected = [base64.b64encode(raw).decode("ascii")] if fault is None else []
    assert [b.data for m in messages for b in m.content if isinstance(b, ImageContent)] == expected
    wire = _messages_to_openai_responses(
        messages, ModelSpec(provider="openai", model_id="gpt-4.1", supports_images=True)
    )
    assert [
        part["image_url"]
        for item in wire
        for part in item["content"]
        if part["type"] == "input_image"
    ] == [f"data:image/png;base64,{data}" for data in expected]
    assert ("image_payload_structure_invalid" in row.warnings) == (fault is not None)
    for verify_crc in (True, False):
        assert png_structure_fault(raw, verify_crc=verify_crc) == fault


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("capture", "leaf", "texts", "branch"),
    [
        ("live", "live", ["after clear"], ["live", "clear"]),
        ("removed-leaf", "live", ["after clear"], ["live", "clear"]),
        ("clear", "clear", [], ["clear"]),
        (None, None, [], []),
    ],
)
async def test_omp_replays_captured_leaf_before_cutting_reset(
    isolated, capture, leaf, texts, branch
):
    home, config = isolated
    dormant = _user("dormant", "old", "late off-branch message")
    dormant["activeLeafId"] = "live"
    path = _journal(
        home / ".omp" / "agent",
        [
            _user("old", None, "before clear"),
            _entry("clear", "old", "reset_boundary"),
            _user("live", "clear", "after clear"),
            dormant,
            _entry("usage", "dormant", "model_usage", activeLeafId=capture),
            # Physical/global metadata and id-less records cannot change the cursor.
            _entry("not-a-leaf", "old", "title", title=""),
            {"type": "custom", "activeLeafId": "old"},
        ],
    )
    original = path.read_bytes()
    path.chmod(0o400)
    service = HarnessImportService(config)
    (listed,) = (await service.browse_page(SOURCE)).sessions
    if texts:
        assert listed.display_title == texts[0]
    else:
        assert listed.display_title.startswith("omp (oh-my-pi) · ")
    result = await service.import_sessions(ImportRequest(sources=[SOURCE], all=True))
    (row,) = result.sessions
    assert row.outcome == "imported"
    directory = config / "sessions" / row.target_session_id
    transcript = Transcript(directory)
    assert [m.text for m in transcript.build_llm_history() if isinstance(m, Message)] == texts
    manifest = read_manifest(directory)
    assert manifest is not None
    assert manifest["active_leaf_source_id"] == leaf
    assert manifest["active_branch_source_ids"] == branch
    assert row.target_session_id in dict(recent_sessions(config, revalidate=True))
    assert "before clear" not in transcript.path.read_text()
    assert "late off-branch message" not in transcript.path.read_text()
    assert path.read_bytes() == original


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fmt", "mime"),
    [
        ("PNG", "image/png"),
        ("JPEG", "image/jpeg"),
        ("GIF", "image/gif"),
        ("WEBP", "image/webp"),
    ],
)
async def test_omp_drops_broken_containers_but_keeps_exact_verified_bytes(isolated, fmt, mime):
    home, config = isolated
    agent = home / ".omp" / "agent"
    blobs = agent / "blobs"
    blobs.mkdir(parents=True)
    buffer = BytesIO()
    Image.new("RGB", (7, 3), "red").save(buffer, fmt)
    valid = buffer.getvalue()
    # Keep enough for sniff_image to identify all formats (and recompute the
    # blob digest): a truncated body can still be named by a matching hash.
    bad = valid[:24] if fmt == "PNG" else valid[:-1]
    refs = []
    for raw in (valid, bad):
        ref = _blob_ref(raw)
        (blobs / ref.rsplit(":", 1)[1]).write_bytes(raw)
        refs.extend([ref, base64.b64encode(raw).decode()])
    path = _journal(
        agent,
        [
            _user(
                "attachment",
                None,
                "attachment test",
                *({"type": "image", "mimeType": mime, "data": ref} for ref in refs),
            )
        ],
    )
    original = path.read_bytes()

    result = await HarnessImportService(config).import_sessions(
        ImportRequest(sources=[SOURCE], all=True)
    )
    (row,) = result.sessions
    assert row.outcome == "imported"
    assert row.warnings.count("image_payload_structure_invalid") == 2
    transcript = Transcript(config / "sessions" / row.target_session_id)
    (message,) = transcript.build_llm_history()
    assert isinstance(message, Message)
    assert [
        (b.mime_type, base64.b64decode(b.data))
        for b in message.content
        if isinstance(b, ImageContent)
    ] == [
        (mime, valid),
        (mime, valid),
    ]
    assert path.read_bytes() == original


@pytest.mark.asyncio
async def test_omp_blob_restore_does_not_change_committed_native_row_or_clear_warning(
    isolated,
):
    home, config = isolated
    agent = home / ".omp" / "agent"
    raw = base64.b64decode(_PNG)
    ref = _blob_ref(raw)
    image = {"type": "image", "mimeType": "image/png", "data": ref}
    path = _journal(agent, [_user("original", None, "original request", image)])
    original = path.read_bytes()
    service = HarnessImportService(config)
    request = ImportRequest(sources=[SOURCE], all=True)
    (initial,) = (await service.import_sessions(request)).sessions
    assert initial.outcome == "imported" and IMAGE_BLOB_MISSING in initial.warnings
    target = config / "sessions" / initial.target_session_id
    transcript = Transcript(target)
    prefix = transcript.path.read_bytes()

    blob = agent / "blobs" / ref.rsplit(":", 1)[1]
    blob.parent.mkdir()
    blob.write_bytes(raw)
    (unchanged,) = (await service.import_sessions(request)).sessions
    assert unchanged.outcome == "skipped_already_imported"
    assert unchanged.target_session_id == initial.target_session_id
    assert IMAGE_BLOB_MISSING in unchanged.warnings
    assert transcript.path.read_bytes() == prefix
    assert path.read_bytes() == original

    # A later message can use the restored blob. The committed first message
    # and its diagnostic must survive the append without being rewritten.
    with path.open("a") as handle:
        handle.write(json.dumps(_user("later", "original", "later request", image)) + "\n")
    appended = path.read_bytes()
    path.chmod(0o400)
    (resumed,) = (await service.import_sessions(request)).sessions
    assert resumed.outcome == "resumed"
    assert resumed.target_session_id == initial.target_session_id
    assert resumed.warnings.count(IMAGE_BLOB_MISSING) == 1
    saved = read_manifest(target)
    assert saved is not None and saved["warnings"].count(IMAGE_BLOB_MISSING) == 1
    assert transcript.path.read_bytes().startswith(prefix)
    messages = [m for m in Transcript(target).build_llm_history() if isinstance(m, Message)]
    assert [m.text for m in messages] == ["original request", "later request"]
    assert [
        [base64.b64decode(b.data) for b in m.content if isinstance(b, ImageContent)]
        for m in messages
    ] == [
        [],
        [raw],
    ]
    assert path.read_bytes() == appended and blob.read_bytes() == raw
