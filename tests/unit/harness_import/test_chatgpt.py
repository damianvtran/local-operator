"""Import the PII-free graph fixture; never touch a real ChatGPT export."""

from __future__ import annotations

import copy
import io
import json
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.types import Message
from local_operator.harness_import import manifest
from local_operator.harness_import import service as service_module
from local_operator.harness_import import store
from local_operator.harness_import.service import (
    HarnessImportService,
    target_session_id,
)
from local_operator.harness_import.sources import chatgpt
from local_operator.harness_import.sources.base import UnsupportedBody
from local_operator.harness_import.types import ImportRequest
from local_operator.resume import stored_session_title
from local_operator.session.creation import session_created_at
from local_operator.session.transcript import Transcript

_FIXTURE = Path(__file__).parent / "fixtures" / "chatgpt" / "conversations-000.json"
_REQUEST = ImportRequest(sources=["chatgpt"], all=True, include_memory=False)


def _write(path: Path, rows: list[Any]) -> None:
    path.write_text(json.dumps(rows), encoding="utf-8")


def _answer(row: dict[str, Any]) -> dict[str, Any]:
    return row["mapping"]["active-answer"]["message"]["metadata"]["model_dil_v2"]


def _history(path: Path) -> list[tuple[str, str]]:
    messages = Transcript(path).build_llm_history()  # same loader as native resume
    assert all(isinstance(message, Message) for message in messages)
    return [(message.role, message.text) for message in messages if isinstance(message, Message)]


@pytest.fixture
def staged(isolated: tuple[Path, Path]) -> tuple[Path, Path, list[dict[str, Any]]]:
    _, config = isolated
    root = config / "imports" / "inbox" / "chatgpt"
    root.mkdir(parents=True)
    archive = root / _FIXTURE.name
    archive.write_bytes(_FIXTURE.read_bytes())
    return config, archive, json.loads(archive.read_bytes())


@pytest.mark.asyncio
async def test_bulk_snapshot_import_and_native_reopen(staged, monkeypatch):
    config, archive, records = staged
    older = copy.deepcopy(records[0])
    older["update_time"] -= 1
    _answer(older)["fallbackMarkdown"] = "STALE DUPLICATE"
    second_shard = archive.with_name("conversations-001.json")
    _write(second_shard, [older, {"id": "not-a-conversation", "title": "ACCOUNT MARKER"}])
    archive.with_name("user.json").write_text('{"test": "must not read"}')
    archive.with_name("conversations-backup.json").write_bytes(archive.read_bytes())
    original = {p: p.read_bytes() for p in archive.parent.iterdir()}
    parsed: Counter[str] = Counter()
    read_archive = chatgpt._read_archive

    def count_read(dir_fd: int, name: str):
        parsed[name] += 1
        return read_archive(dir_fd, name)

    monkeypatch.setattr(chatgpt, "_read_archive", count_read)
    importer = HarnessImportService(config)
    discovery = {source.source: source for source in await importer.sources()}
    assert discovery["chatgpt"].label == "ChatGPT" and discovery["chatgpt"].session_count == 2
    parsed.clear()
    # An unrelated source preview must not open the staged ChatGPT export.
    await importer.preview(ImportRequest(sources=["omp"], all=True, include_memory=False))
    assert not parsed
    preview = await importer.preview(_REQUEST)
    assert preview.total_sessions == 2 and preview.total_messages == 4
    assert [info["source"] for info in preview.sources] == ["chatgpt"]
    assert [row["title"] for row in preview.sessions] == ["Paper shapes", "Paper shapes"]
    assert not (config / "sessions").exists()
    expected_parses = {archive.name: 1, second_shard.name: 1}
    assert parsed == expected_parses
    parsed.clear()

    result = await importer.import_sessions(_REQUEST)
    assert result.state == "done" and result.messages == 4
    assert parsed == expected_parses
    assert any(row.code == "invalid_conversation" for row in result.warnings)
    rows = {row.source_id: row for row in result.sessions}
    assert set(rows) == {"paper-fold", "paper-cut"}
    fold, cut = (
        config / "sessions" / rows[sid].target_session_id for sid in ("paper-fold", "paper-cut")
    )
    assert fold != cut
    assert _history(fold) == [
        ("user", "How do I fold this?"),
        ("assistant", "Fold **once** (`a < b`)."),
    ]
    assert _history(cut) == [("user", "How do I cut this?"), ("assistant", "Cut **two** circles.")]
    assert stored_session_title(fold) == stored_session_title(cut) == "Paper shapes"
    assert session_created_at(fold) == records[0]["create_time"]
    entries = Transcript(fold).entries()
    assert [entry.ts for entry in entries] == [1700000003, 1700000004.25]
    assert [entry.id for entry in entries] == [
        store.stable_entry_id("chatgpt", "paper-fold", "prompt", 0),
        store.stable_entry_id("chatgpt", "paper-fold", "active-answer", 1),
    ]
    receipt = manifest.read_manifest(fold)
    assert receipt is not None and receipt["active_leaf_source_id"] == "hidden-leaf"
    assert receipt["active_branch_source_ids"] == ["hidden-leaf", "active-answer", "prompt", "root"]
    assert receipt["source_path"] == str(archive)
    warnings = "\n".join(rows["paper-fold"].warnings)
    for omitted in (
        "Alternate branches",
        "Unsupported message",
        "Attachments",
        "Interactive",
        "Duplicate",
    ):
        assert omitted in warnings
    assert {p: p.read_bytes() for p in archive.parent.iterdir()} == original


@pytest.mark.asyncio
async def test_scans_bounded_chunks_and_seeks_only_one_record_per_mapped_row(staged, monkeypatch):
    config, archive, records = staged
    # Force every lexer state across chunks, including a multibyte character,
    # escaped quote/backslash, nested arrays, and harmless non-object records.
    records[0]["title"] = 'Astral 😀 "quote" and \\ [braces]'
    records[0]["extra"] = {"nested": [1, [False, {"end": "]} ]"}]]}
    payloads = [
        json.dumps(record, ensure_ascii=False).encode() for record in (True, *records, [1, "["], 3)
    ]
    payload = b"\xef\xbb\xbf \r\n [ \n " + b", \r\n ".join(payloads) + b"\n ] \r\n"
    archive.write_bytes(payload)
    monkeypatch.setattr(chatgpt, "_SCAN_CHUNK_BYTES", 1)
    real_open = chatgpt._open_archive
    scans: list[list[tuple[int, int]]] = []
    seeks: list[list[tuple[int, int]]] = []

    @contextmanager
    def observe(inbox, name, expected=None):
        with real_open(inbox, name, expected) as (handle, stamp):
            reads: list[tuple[int, int]] = []
            (seeks if expected is not None else scans).append(reads)

            class ObservedFile:
                def read(self, count):
                    reads.append((handle.tell(), count))
                    return handle.read(count)

                def seek(self, offset):
                    return handle.seek(offset)

            yield ObservedFile(), stamp

    monkeypatch.setattr(chatgpt, "_open_archive", observe)
    importer = HarnessImportService(config)
    listed = await importer.list_sessions("chatgpt")
    assert [row.source_id for row in listed] == ["paper-cut", "paper-fold"]
    assert listed[1].title == records[0]["title"] and not seeks and len(scans) == 1
    for record, row in zip(reversed(payloads[1:3]), listed, strict=True):
        assert isinstance(row, chatgpt._ChatGPTSession)
        assert not getattr(row, "events", None) and not row.snapshot_sha256
        assert (row.record_offset, row.record_length) == (payload.index(record), len(record))

    preview = await importer.preview(_REQUEST)
    assert not seeks and len(scans) == 2 and preview.total_messages == 4
    assert len(preview.snapshot_identities) == 2 and "snapshot_identities" not in preview.to_dict()
    result = await importer.import_sessions(_REQUEST)
    assert result.messages == 4 and len(scans) == 3
    expected_seeks = [[(payload.index(record), len(record))] for record in payloads[1:3]]
    assert sorted(seeks) == sorted(expected_seeks)
    for reads in scans:
        assert reads[0] == (0, 3)  # optional UTF-8 BOM
        assert reads[1:] == [(offset, 1) for offset in range(3, len(payload))]
    assert archive.read_bytes() == payload


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_tail", [b",]", b"] trailing", b', {"broken":[1}}]', b", NaN]", None])
async def test_bad_stream_never_shadows_healthy_duplicate(staged, monkeypatch, bad_tail):
    config, archive, records = staged
    _write(archive, records)
    bad = copy.deepcopy(records[0])
    bad["update_time"] += 1
    _answer(bad)["fallbackMarkdown"] = "UNVALIDATED_NEWER_BODY"
    sibling = archive.with_name("conversations-001.json")
    if bad_tail is None:
        limit = max(len(json.dumps(record).encode()) for record in records)
        monkeypatch.setattr(store, "MAX_LINE_BYTES", limit)
        malformed = b'{"padding":"' + b"x" * limit + b'","mismatched":[1}}'
        sibling.write_bytes(b"[" + json.dumps(bad).encode() + b", " + malformed + b"]")
    else:
        sibling.write_bytes(b"[" + json.dumps(bad).encode() + bad_tail)

    result = await HarnessImportService(config).import_sessions(_REQUEST)
    assert result.messages == 4
    (warning,) = [warning for warning in result.warnings if warning.code == "archive_unreadable"]
    assert "UNVALIDATED_NEWER_BODY" not in warning.message
    assert "Unreadable conversation JSON" in warning.message
    fold = next(row for row in result.sessions if row.source_id == "paper-fold")
    assert not any("Duplicate" in warning for warning in fold.warnings)
    target = config / "sessions" / fold.target_session_id
    assert _history(target)[-1] == ("assistant", "Fold **once** (`a < b`).")


@pytest.mark.asyncio
async def test_framed_oversized_record_only_skips_itself(staged, monkeypatch):
    config, archive, records = staged
    limit = max(len(json.dumps(record).encode()) for record in records)
    monkeypatch.setattr(store, "MAX_LINE_BYTES", limit)
    monkeypatch.setattr(chatgpt, "_SCAN_CHUNK_BYTES", 113)
    too_large = {
        **records[0],
        "id": "oversized",
        "padding": {"quoted delimiters": '\\"]}' * limit, "nested": [True, {}]},
    }
    _write(archive, [records[0], too_large, records[1]])
    before = archive.read_bytes()
    importer = HarnessImportService(config)
    preview = await importer.preview(_REQUEST)
    assert preview.total_sessions == 2 and preview.total_messages == 4
    result = await importer.import_sessions(_REQUEST)
    assert result.messages == 4 and {row.source_id for row in result.sessions} == {
        "paper-fold",
        "paper-cut",
    }
    (warning,) = result.warnings
    assert warning.code == "archive_record_oversized" and f"{limit} byte" in warning.message
    assert archive.read_bytes() == before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("between_key_and_value", "tail", "valid"),
    [
        (b" ", b'"}', False),  # balanced but missing a colon, even before the cap
        (b":", b'\xff"}', False),  # a byte past the cap is still part of the shard
        (b":", b'\xf0\x9f\x98\x80","nested":[null,{},-0.25e+12]}', True),
    ],
    ids=["missing-colon", "invalid-utf8", "valid-over-cap"],
)
async def test_oversized_record_cannot_make_a_malformed_shard_authoritative(
    staged, monkeypatch, between_key_and_value, tail, valid
):
    config, archive, records = staged
    newer = copy.deepcopy(records[0])
    newer["update_time"] += 1
    _answer(newer)["fallbackMarkdown"] = "NEWER SYNTHETIC BODY"
    _write(archive, [records[0]])
    sibling = archive.with_name("conversations-001.json")
    with sibling.open("wb") as out:
        out.write(b"[" + json.dumps(newer).encode() + b',{"padding"' + between_key_and_value + b'"')
        padding = b"x" * chatgpt._SCAN_CHUNK_BYTES
        for _ in range(store.MAX_LINE_BYTES // len(padding) + 1):
            out.write(padding)
        out.write(tail + b"," + json.dumps(records[1]).encode() + b"]")
    assert sibling.stat().st_size > 16 * 1024 * 1024

    decode = chatgpt._decode_record

    def decode_bounded(body):
        assert len(body) <= store.MAX_LINE_BYTES
        return decode(body)

    monkeypatch.setattr(chatgpt, "_decode_record", decode_bounded)
    result = await HarnessImportService(config).import_sessions(_REQUEST)
    assert result.state == "done"
    (warning,) = result.warnings
    fold = next(row for row in result.sessions if row.source_id == "paper-fold")
    target = config / "sessions" / fold.target_session_id
    if valid:
        assert {row.source_id for row in result.sessions} == {"paper-fold", "paper-cut"}
        assert warning.code == "archive_record_oversized"
        assert _history(target)[-1] == ("assistant", "NEWER SYNTHETIC BODY")
    else:
        assert [row.source_id for row in result.sessions] == ["paper-fold"]
        assert warning.code == "archive_unreadable"
        assert "NEWER SYNTHETIC BODY" not in warning.message
        assert not any("Duplicate" in warning for warning in fold.warnings)
        assert _history(target)[-1] == ("assistant", "Fold **once** (`a < b`).")


@pytest.mark.parametrize(
    ("body", "valid"),
    [
        (b'{"\xf0\x9f\x98\x80":[true,false,null,0,-1.2E-3,[],{},"\\uD800\\/\\t"]}', True),
        (b'"quoted\\" backslash\\\\ escaped-control\\n"', True),
        (b'["\xf0\x9f\x98\xff"]', False),
        (b'["\xed\xa0\x80"]', False),  # raw UTF-8 surrogate, unlike a JSON escape
        (b'["\x01"]', False),
        (b'["\\q"]', False),
        (b'["\\u12z4"]', False),
        (b"[1e+]", False),
        (b"[1.]", False),
        (b"[01]", False),
        (b"[NaN]", False),
        (b"[nullfalse]", False),
        (b"[1,]", False),
        (b'{"x":[],}', False),
        (b'{"x":{} "y":true}', False),
    ],
)
def test_skipped_record_grammar_across_byte_boundaries(monkeypatch, body, valid):
    monkeypatch.setattr(chatgpt, "_SCAN_CHUNK_BYTES", 1)
    if valid:
        chatgpt._validate_skipped_record(io.BytesIO(body), 0, len(body))
    else:
        with pytest.raises(UnsupportedBody, match="Unreadable conversation JSON"):
            chatgpt._validate_skipped_record(io.BytesIO(body), 0, len(body))


@pytest.mark.asyncio
async def test_unreadable_and_oversized_shards_do_not_hide_other_chats(staged, monkeypatch):
    config, archive, _ = staged
    unreadable = archive.with_name("conversations-001.json")
    unreadable.write_text('[{"id": "PRIVATE ERROR PREFIX"')
    oversized = archive.with_name("conversations-002.json")
    size = archive.stat().st_size
    oversized.write_bytes(b" " * (size + 1))
    monkeypatch.setattr(store, "MAX_SOURCE_BYTES", size)
    result = await HarnessImportService(config).import_sessions(_REQUEST)
    assert result.state == "done" and result.messages == 4
    warnings = {row.message for row in result.warnings if row.code == "archive_unreadable"}
    assert warnings == {
        f"{unreadable.name}: Unreadable conversation JSON.",
        f"{oversized.name}: JSON file exceeds the {size} byte import cap.",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("malformation", ["cycle", "dangling-parent", "no-current", "no-parent"])
async def test_broken_active_path_cannot_fall_back_to_another_branch(staged, malformation):
    config, archive, records = staged
    broken = records[0]
    node = broken["mapping"]["active-answer"]
    if malformation == "cycle":
        node["parent"] = "hidden-leaf"
    elif malformation == "dangling-parent":
        node["parent"] = "missing"
    elif malformation == "no-parent":
        del node["parent"]
    else:
        del broken["current_node"]
    _write(archive, records)
    result = await HarnessImportService(config).import_sessions(_REQUEST)
    rows = {row.source_id: row for row in result.sessions}
    assert result.state == "done" and rows["paper-cut"].outcome == "imported"
    assert not rows["paper-fold"].target_session_id
    reason = "\n".join(rows["paper-fold"].warnings)
    assert "Malformed active path" in reason
    assert {path.name for path in (config / "sessions").iterdir()} == {
        rows["paper-cut"].target_session_id
    }


@pytest.mark.asyncio
async def test_changed_chat_gets_new_target_but_sibling_stays_noop(staged):
    config, archive, records = staged
    importer = HarnessImportService(config)
    original = await importer.import_sessions(_REQUEST)
    old_targets = {row.source_id: row.target_session_id for row in original.sessions}
    old_fold = config / "sessions" / old_targets["paper-fold"]
    old_cut = config / "sessions" / old_targets["paper-cut"]
    old_native = {old_fold: _history(old_fold), old_cut: _history(old_cut)}
    old_cut_receipt = manifest.read_manifest(old_cut)
    # Same node IDs, changed text, plus a shard rename and reordered records.
    _answer(records[0])["fallbackMarkdown"] = "Fold **twice**."
    unnumbered = archive.with_name("conversations.json")
    archive.rename(unnumbered)
    _write(unnumbered, list(reversed(records)))
    changed = await importer.import_sessions(_REQUEST)
    rows = {row.source_id: row for row in changed.sessions}
    assert rows["paper-cut"].outcome == "skipped_already_imported"
    assert rows["paper-cut"].target_session_id == old_targets["paper-cut"]
    assert manifest.read_manifest(old_cut) == old_cut_receipt
    assert rows["paper-fold"].outcome == "imported"
    new_fold = config / "sessions" / rows["paper-fold"].target_session_id
    assert new_fold != old_fold
    receipt = manifest.read_manifest(new_fold)
    assert receipt is not None and receipt["predecessor_target_session_id"] == old_fold.name
    assert _history(new_fold)[-1] == ("assistant", "Fold **twice**.")
    assert {path: _history(path) for path in old_native} == old_native
    assert {path.name for path in (config / "sessions").iterdir()} == {
        old_fold.name,
        old_cut.name,
        new_fold.name,
    }
    rerun = await importer.import_sessions(_REQUEST)
    assert all(row.outcome == "skipped_already_imported" for row in rerun.sessions)


@pytest.mark.asyncio
async def test_changed_snapshot_cannot_resume_a_partial_target(staged, monkeypatch):
    config, archive, records = staged
    importer = HarnessImportService(config)
    request = ImportRequest(session_ids={"chatgpt": ["paper-fold"]}, include_memory=False)
    original_append = Transcript.append_imported

    async def append_and_cancel(self, *args, **kwargs):
        await original_append(self, *args, **kwargs)
        importer.cancel()

    with monkeypatch.context() as patch:
        patch.setattr(service_module, "BATCH_ROWS", 1)
        patch.setattr(Transcript, "append_imported", append_and_cancel)
        partial = await importer.import_sessions(request)
    old_fold = config / "sessions" / target_session_id("chatgpt", "paper-fold")
    receipt = manifest.read_manifest(old_fold)
    assert partial.state == "cancelled" and receipt is not None and receipt["status"] == "partial"
    assert _history(old_fold) == [("user", "How do I fold this?")]
    _answer(records[0])["fallbackMarkdown"] = "Revised after cancellation."
    _write(archive, records)
    importer.clear_cancel()
    changed = await importer.import_sessions(request)
    (row,) = changed.sessions
    assert row.outcome == "imported" and row.target_session_id != old_fold.name
    assert _history(old_fold) == [("user", "How do I fold this?")]
    assert _history(config / "sessions" / row.target_session_id)[-1] == (
        "assistant",
        "Revised after cancellation.",
    )


@pytest.mark.asyncio
async def test_replaced_archive_after_fingerprint_cannot_replay_new_bytes(staged, monkeypatch):
    config, archive, records = staged
    _write(archive, records[:1])
    _write(archive.with_name("conversations-001.json"), records[1:])
    original_fingerprint = chatgpt.ChatGPTAdapter.snapshot_fingerprint

    def replace_after_fingerprint(adapter, session):
        fingerprint = original_fingerprint(adapter, session)
        if session.source_id == "paper-fold":
            _answer(records[0])["fallbackMarkdown"] = "SYNTHETIC_BYTES_NOT_IN_SELECTED_RANGE"
            restaged = archive.with_suffix(".restaged")
            _write(restaged, records[:1])
            restaged.replace(archive)
        return fingerprint

    monkeypatch.setattr(chatgpt.ChatGPTAdapter, "snapshot_fingerprint", replace_after_fingerprint)
    result = await HarnessImportService(config).import_sessions(_REQUEST)
    assert {row.source_id: row.outcome for row in result.sessions} == {
        "paper-fold": "failed",
        "paper-cut": "imported",
    }
    (warning,) = result.warnings
    assert warning.code == "import_failed" and "changed" in warning.message
    assert {p.name for p in (config / "sessions").iterdir()} == {
        target_session_id("chatgpt", "paper-cut")
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "swap", ["staged-file-symlink", "inbox-symlink", "at-open", "after-selection"]
)
async def test_links_cannot_redirect_archive_reads(staged, swap, monkeypatch):
    config, archive, _ = staged
    elsewhere = config.parent / "outside-inbox"
    elsewhere.mkdir()
    outside_archive = elsewhere / archive.name
    outside_archive.write_bytes(archive.read_bytes())

    def replace_archive():
        archive.unlink()
        archive.symlink_to(outside_archive)

    if swap == "staged-file-symlink":
        replace_archive()
    elif swap == "inbox-symlink":
        archive.parent.rename(archive.parent.with_name("old-chatgpt"))
        archive.parent.symlink_to(elsewhere, target_is_directory=True)
    elif swap == "at-open":
        original_open = chatgpt.os.open

        def swap_before_open(path, flags, *args, **kwargs):
            # Replace the file after the initial lstat but before its actual open.
            if path == archive.name and kwargs.get("dir_fd") is not None:
                replace_archive()
            return original_open(path, flags, *args, **kwargs)

        monkeypatch.setattr(chatgpt.os, "open", swap_before_open)

    def progress(state):
        if swap == "after-selection" and state.phase == "importing":
            replace_archive()

    result = await HarnessImportService(config).import_sessions(_REQUEST, progress=progress)
    assert result.messages == 0 and not (config / "sessions").exists()
    if swap == "after-selection":
        assert len(result.sessions) == 2 and all(row.outcome == "failed" for row in result.sessions)
        assert {warning.code for warning in result.warnings} == {"import_failed"}
    else:
        assert not result.sessions
        assert {warning.code for warning in result.warnings} == {"archive_unreadable"}
    assert outside_archive.read_bytes() == _FIXTURE.read_bytes()
