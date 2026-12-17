"""Synthetic desktop v1 windows only; no live stores, clients or external fixtures.

Entry families follow jmagly/aiwg@ee8d0fb (blobs 8d83f94 and 4a4661d),
no-seq and bot handoffs follow getagentseal/codeburn@27ae7ca. Sentinels test
actual field projection, not just generic credential-pattern masking.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from local_operator.harness.types import Message, ToolContext
from local_operator.harness_import import manifest, store
from local_operator.harness_import.jobs import ImportJobRegistry
from local_operator.harness_import.service import (
    HarnessImportService,
    target_session_id,
)
from local_operator.harness_import.sources import grokbot
from local_operator.harness_import.sources.base import UnsupportedBody
from local_operator.harness_import.sources.grokbot import GrokBotAdapter
from local_operator.harness_import.types import ImportRequest
from local_operator.i18n import resolve
from local_operator.i18n.keys import wire_harness_import_detail as details
from local_operator.i18n.messages import render
from local_operator.redaction_shapes import REDACTION_MARKER
from local_operator.server.routes import desktop_imports
from local_operator.session.transcript import Transcript
from local_operator.tools import harness_import_tool
from tests.unit.tools.test_harness_import_tool import _agent_call, _details

_SLOT = "grok%7Cuser_synthetic01"
_OTHER = "google-oauth2%7Cuser_TEST"
_BOT = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeee1"
_KEY = f"sand.client.slice.account.{_SLOT}.transcript.replicas.{_BOT}"
_ID = hashlib.sha256(_KEY.encode()).hexdigest()
_ALL = ImportRequest(sources=["grokbot"], all=True)
_HIDDEN = "omitted-payload-opaque"


def _name(key=_KEY):
    return base64.b32encode(key.encode()).decode().lower().rstrip("=") + ".blob"


def _stage(root, rows, *, key=_KEY, **hints):
    root.mkdir(parents=True, exist_ok=True)
    path = root / _name(key)
    doc = {"schemaVersion": 1, "value": {"entries": rows, **hints}}
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _chat(content="Plan a release", **fields):
    return {
        "id": "u",
        "kind": "message",
        "role": "user",
        "timestampMs": 2000,
        "requestId": "r1",
        "content": content,
        **fields,
    }


def _send(subtype, **fields):
    return {"kind": "send-message", "message": {"type": subtype, **fields}}


def _captured():
    rows: list[dict[str, Any]] = [
        _chat(),
        _send("text", content="  Which date?\n"),
        _chat("Friday 🗓️"),
        _chat("Checklist ready.", role="assistant", fromAgent={"id": "bot2", "name": "Reviewer"}),
        {
            "kind": "user-attachment",
            "file_name": "map.png",
            "file_path": f"/{_HIDDEN}",
            "width": 1200,
            "height": 800,
            "byteSize": 245,
        },
        {**_send("widget", widget={"prompt": "Which channel?"}), "respondedValue": _HIDDEN},
        _send("email-draft", draft={"subject": "Draft", "body": "Hello team"}),
        _send("slack-draft", draft={"target": "#releases", "body": "Next Friday"}),
        _send("attachment", file_name="list.pdf", url=f"https://example.invalid/{_HIDDEN}"),
        _send("user-form", formRequest={"title": "Owner", "answers": [_HIDDEN]}),
        {
            **_send(
                "secret-request",
                secretRequest={"label": _HIDDEN, "value": _HIDDEN},
                content=_HIDDEN,
            ),
            "secretProvided": True,
            "secretValue": _HIDDEN,
        },
        {
            "kind": "event",
            "event": {
                "kind": "tool-run",
                "tool": "checklist",
                "status": "ok",
                "command": _HIDDEN,
                "args": [_HIDDEN],
            },
        },
        {"kind": "notice", "text": "Archived"},
        {"kind": "future-unreleased-kind", "somePayload": {"content": _HIDDEN}},
    ]
    for i, row in enumerate(rows, 1):
        row.update(id=f"e{i}", seq=i, timestampMs=1700000000000 + i, requestId=f"r{i // 3}")
    return rows


@pytest.fixture
def inbox(isolated):
    return isolated[1] / "imports" / "inbox" / "grokbot"


def _reopen(directory):
    transcript = Transcript(directory)
    messages = transcript.build_llm_history()
    chat = []
    for msg in messages:
        assert isinstance(msg, Message) and not msg.tool_calls
        chat.append((msg.role, msg.text))
    rows = transcript.entries()
    details = [
        row.payload["details"]
        for row in rows
        if row.payload.get("custom_type") == "import_source_provenance"
    ]
    assert len(rows) == len(messages) + len(details)
    assert [row["ordinal"] for row in details] == list(range(len(details)))
    assert all(row["record"] == "grokbot_entry" for row in details)
    return chat, details


@pytest.mark.asyncio
async def test_captured_entries_reopen_once_with_distinct_native_replay(isolated, inbox):
    _, config = isolated
    captured = _captured()
    hints: dict[str, Any] = dict(
        precedingTimestampMs=0,
        acceptedSequenceHint=14,
        persistedAt=1700000020000,
        epochHint="epoch-synthetic",
        isGroup=False,
    )
    path = _stage(inbox, captured, **hints)
    original = path.read_bytes()
    service = HarnessImportService(config)
    (listed,) = await service.list_sessions("grokbot")
    assert listed.source_id == _ID and listed.title == "Plan a release"
    assert listed.message_count == 3
    preview = await service.preview(_ALL)
    assert preview.total_messages == 3 and not (config / "sessions").exists()
    result = await service.import_sessions(_ALL)
    (row,) = result.sessions
    assert row.outcome == "imported" and row.target_session_id == target_session_id("grokbot", _ID)
    assert (row.messages, row.tool_calls, row.tool_results, result.memory_imported) == (3, 0, 0, 0)
    directory = config / "sessions" / row.target_session_id
    messages, provenance = _reopen(directory)
    assert messages == [
        ("user", "Plan a release"),
        ("assistant", "  Which date?\n"),
        ("user", "Friday 🗓️"),
    ]
    assert [entry["replay_role"] for entry in provenance] == ["user", "assistant", "user"] + [
        None
    ] * 11
    assert len({entry["source_event_id"] for entry in provenance}) == len(captured)
    assert provenance[0]["snapshot"] == {"schemaVersion": 1, **hints}
    assert all("snapshot" not in record for record in provenance[1:])
    for saved, source in zip(provenance, captured, strict=True):
        for name in ("kind", "id", "seq", "timestampMs", "requestId"):
            assert saved["entry"][name] == source[name]
    assert [e.ts for e in Transcript(directory).entries() if e.type == "message"] == [
        c["timestampMs"] / 1000 for c in captured[:3]
    ]
    fields = [item["entry"] for item in provenance]
    assert all("content" not in str(item) for item in fields[:3])
    assert fields[3] == captured[3]
    assert fields[4]["file_name"] == "map.png" and fields[4]["width"] == 1200
    assert fields[5]["message"]["widget"] == {"prompt": "Which channel?"}
    assert fields[6:8] == captured[6:8]
    assert fields[8]["message"] == {"type": "attachment", "file_name": "list.pdf"}
    assert fields[9]["message"]["formRequest"] == {"title": "Owner"}
    assert fields[10]["secretProvided"] is True and fields[10]["message"] == {
        "type": "secret-request"
    }
    assert fields[11]["event"] == {"kind": "tool-run", "tool": "checklist", "status": "ok"}
    assert fields[12] == captured[12] and "somePayload" not in fields[13]
    assert sum(p["omitted"] for p in provenance) == 7
    for report in (preview, result):
        warnings = {w.code: w.message for w in report.warnings}
        assert "grokbot_snapshot" in warnings and "grokbot_incomplete" not in warnings
        expected = details.grokbot_counts(replay=3, history=11, omitted=7)
        assert warnings["grokbot_counts"] == render(expected.code, expected.params, locale="en")
    info = manifest.read_manifest(directory)
    assert info and not info["active_branch_source_ids"] and info["active_leaf_source_id"] is None
    assert info["imported_entries"] == 17
    public = repr(listed) + json.dumps([preview.to_dict(), result.to_dict(), info])
    saved_bytes = Transcript(directory).path.read_bytes()
    for marker in (_SLOT, _BOT, path.name, str(inbox), _HIDDEN, "example.invalid"):
        assert marker not in public and marker.encode() not in saved_bytes
    assert path.read_bytes() == original
    (again,) = (await HarnessImportService(config).import_sessions(_ALL)).sessions
    assert (again.outcome, again.target_session_id) == (
        "skipped_already_imported",
        row.target_session_id,
    )
    hints["persistedAt"] = 2  # Even a different byte length doesn't create another target.
    _stage(inbox, captured, **hints)
    (flushed,) = (await service.import_sessions(_ALL)).sessions
    assert (flushed.outcome, flushed.target_session_id) == (
        "skipped_already_imported",
        row.target_session_id,
    )
    _stage(inbox, [_chat("New window", seq=41)], precedingTimestampMs=1000)
    (changed,) = (await service.import_sessions(_ALL)).sessions
    assert changed.outcome == "imported" and changed.target_session_id != row.target_session_id
    copy = config / "sessions" / changed.target_session_id
    copied = manifest.read_manifest(copy)
    assert copied and copied["predecessor_target_session_id"] == row.target_session_id
    assert _reopen(copy)[0] == [("user", "New window")]
    assert Transcript(directory).path.read_bytes() == saved_bytes


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "question,answer",
    [
        ("Should I create imports/inbox/grokbot/ first?", "Yes."),
        (
            "Is sand-client-persistence/ a directory?",
            "Yes. Copy only transcripts from sand-client-persistence/.",
        ),
    ],
)
async def test_public_directory_names_are_not_gaps(isolated, inbox, question, answer):
    _, config = isolated
    rows = [
        _chat(question, seq=1),
        dict(_send("text", content=answer), id="v", seq=2, timestampMs=3000),
    ]
    _stage(inbox, rows, acceptedSequenceHint=2, precedingTimestampMs=0)
    service = HarnessImportService(config)
    preview = await service.preview(_ALL)
    assert preview.total_messages == 2 and preview.sessions[0]["title"] == question
    result = await service.import_sessions(_ALL)
    for report in (preview, result):
        assert [w.code for w in report.warnings if w.source] == [
            "grokbot_snapshot",
            "grokbot_counts",
        ]
    chat, history = _reopen(config / "sessions" / result.sessions[0].target_session_id)
    assert chat == [("user", question), ("assistant", answer)]
    assert not any(entry["omitted"] for entry in history)


@pytest.mark.asyncio
async def test_sanitization_counts_entries_not_gaps_and_keeps_handoffs_inert(isolated, inbox):
    _, config = isolated
    native = (
        f"/Users/synthetic/Library/Application Support/Grok Bot/sand-client-persistence/{_name()}"
    )
    rows = [
        _chat(f"Try `{native}` and {inbox / _name()}. Or (file://{native})!", seq=1),
        dict(
            _send("text", content=f"\x1b[31mError\x1b[0m: {_SLOT} or {_KEY}\n"),
            id="v",
            seq=2,
            timestampMs=3000,
        ),
        _chat(f"\x1b]0;{_HIDDEN}\x07  trailing text\t", id="w", seq=3),
        _chat(_OTHER, id="x", seq=4),
        _chat("\x1b[31m\x1b[0m", id="y", seq=5),
        _chat("See sand-client-persistence/", id="z", seq=6, fromAgent={"id": "bot2"}),
    ]
    _stage(inbox, rows, acceptedSequenceHint=len(rows))
    service = HarnessImportService(config)
    preview = await service.preview(_ALL)
    assert preview.total_messages == 3
    result = await service.import_sessions(_ALL)
    directory = config / "sessions" / result.sessions[0].target_session_id
    chat, history = _reopen(directory)
    assert chat == [
        ("user", f"Try `{REDACTION_MARKER}` and {REDACTION_MARKER}. Or ({REDACTION_MARKER})!"),
        ("assistant", f"Error: {REDACTION_MARKER} or {REDACTION_MARKER}\n"),
        ("user", "  trailing text\t"),
    ]
    assert [row["replay_role"] for row in history] == [
        "user",
        "assistant",
        "user",
        None,
        None,
        None,
    ]
    assert [row["omitted"] for row in history] == [True] * 5 + [False]
    expected = details.grokbot_counts(replay=3, history=3, omitted=5)
    for report in (preview, result):
        warnings = {w.code: w.message for w in report.warnings}
        assert "grokbot_incomplete" not in warnings
        assert warnings["grokbot_counts"] == render(expected.code, expected.params, locale="en")
    public = json.dumps([preview.to_dict(), result.to_dict()]).encode()
    saved = b"".join(path.read_bytes() for path in directory.rglob("*") if path.is_file())
    for marker in (str(inbox), "/Users/synthetic", _name(), _SLOT, _BOT, _OTHER, _HIDDEN):
        assert marker.encode() not in public + saved


@pytest.mark.asyncio
async def test_no_seq_repeated_request_no_inference_or_silent_replay(isolated, inbox):
    _, config = isolated
    # Native order, including two equal turns with different IDs, wins over
    # timestamps. Neither reply references nor shared requests imply a parent.
    secret = "fictional-bearer-0123456789012345"
    rows: list[dict[str, Any]] = [
        _chat(f"Bearer {secret}", isStreaming=False, richText=_HIDDEN),
        _chat("answer", role="assistant", replyToId="u", timestampMs=1000),
        _chat("answer", role="assistant"),
        {
            **_send("text", content="automatic"),
            "wake": "background-revival",
            "replyTo": {"messageId": "foreign", "unknown": _HIDDEN},
        },
        _chat("from bot", fromAgent={"id": "other", "name": "Other", "extra": _HIDDEN}),
        _chat("to bot", role="assistant", toAgent={"id": "other", "kind": "agent"}),
        _chat("group", groupId="team"),
        _chat("pending", isStreaming=True),
        _send("text", content="partial", isStreaming=True),
        _send("text", content="handoff", fromAgent={"id": "another"}),
        _send("auto-review-approval", content=_HIDDEN),
        _send("cursor-agent", content=_HIDDEN),
        _send("text", content=_HIDDEN, respondedValue=_HIDDEN),
        _chat(_HIDDEN, type="secret-request"),
        {"kind": "notice", "text": f"Bearer {secret}"},
        {"kind": "notice", "text": f"https://example.invalid/{_HIDDEN}"},
        _chat("bad\ud800"),
        _chat("unsent", isDraft=True),
        _chat("not delivered", isPending=True),
        _chat(_HIDDEN, message={"type": "secret-request"}),
        _chat(_OTHER),
    ]
    for i, item in enumerate(rows):
        item.update(id="u" if not i else f"item-{i}", requestId="r1")
        item.setdefault("timestampMs", 2000)
    _stage(inbox, rows, key=_KEY.replace(_SLOT, _OTHER), epochHint=None, acceptedSequenceHint=None)
    result = await HarnessImportService(config).import_sessions(_ALL)
    (row,) = result.sessions
    assert row.outcome == "imported" and row.redactions >= 2
    assert "grokbot_incomplete" in {w.code for w in result.warnings}
    directory = config / "sessions" / row.target_session_id
    messages, provenance = _reopen(directory)
    assert len(provenance) == len(rows) and len(messages) == 4
    assert messages[0][0] == "user" and secret not in messages[0][1]
    assert messages[1:] == [("assistant", "answer")] * 2 + [("assistant", "automatic")]
    assert [e.ts for e in Transcript(directory).entries() if e.type == "message"] == [2, 1, 2, 2]
    fields = [item["entry"] for item in provenance]
    assert fields[1]["replyToId"] == "u" and "replyToId" not in fields[2]
    assert fields[3]["wake"] == "background-revival" and fields[3]["replyTo"] == {
        "messageId": "foreign"
    }
    assert fields[4]["fromAgent"] == {"id": "other", "name": "Other"}
    assert fields[5]["toAgent"] == {"id": "other", "kind": "agent"}
    assert fields[6]["groupId"] == "team" and fields[7]["isStreaming"] is True
    assert fields[8]["message"]["content"] == "partial"
    on_disk = b"".join(path.read_bytes() for path in directory.rglob("*") if path.is_file())
    for marker in (secret, _HIDDEN, _OTHER):
        assert marker.encode() not in on_disk and marker not in json.dumps(result.to_dict())


@pytest.mark.asyncio
async def test_group_window_and_gap_hints_remain_history_only(isolated, inbox):
    _, config = isolated
    _stage(
        inbox, [_chat(seq=1), _chat("Later", id="v", seq=3)], isGroup=True, acceptedSequenceHint=4
    )
    service = HarnessImportService(config)
    assert (await service.preview(_ALL)).sources[0]["availability"] == "metadata_only"
    result = await service.import_sessions(_ALL)
    assert "grokbot_incomplete" in {w.code for w in result.warnings}
    (row,) = result.sessions
    assert row.outcome == "metadata_only" and not row.messages and not row.target_session_id
    assert not list((config / "sessions").glob("*"))
    expected = details.grokbot_counts(replay=0, history=2, omitted=0)
    assert render(expected.code, expected.params, locale="en") in row.warnings


@pytest.mark.parametrize(
    "platform,parts", [("darwin", ("Library", "Application Support")), ("linux", (".config",))]
)
def test_probe_and_discovery_confine_exact_keys(isolated, inbox, monkeypatch, platform, parts):
    home, config = isolated
    monkeypatch.setattr(grokbot.sys, "platform", platform)
    native = home.joinpath(*parts, "Grok Bot", "sand-client-persistence")
    good = _stage(native, [_chat()])
    _stage(home / ".grokbot", [_chat(_HIDDEN)])
    prefix = _KEY.split(".transcript")[0]
    stem = good.stem
    # Only unused bits differ: a permissive b32decode returns the same key.
    alphabet = "abcdefghijklmnopqrstuvwxyz234567"
    alias = stem[:-1] + alphabet[alphabet.index(stem[-1]) ^ 1]
    assert base64.b32decode(alias.upper() + "=" * (-len(alias) % 8)) == _KEY.encode()
    assert grokbot._identity(stem.upper() + ".blob") is None  # Case-insensitive disks alias names.
    for name in (
        "sand-secrets.json",
        "box-secrets-main.blob",
        "a.blob",
        alias + ".blob",
        stem + "=.blob",
        _name(prefix + ".roster.last-roster"),
        _name(prefix + ".composer-drafts"),
        _name(_KEY + ".extra"),
        _name(_KEY.replace(_BOT, "bot")),
        _name(_KEY.replace(_SLOT, "")),
        _name(_KEY.replace(_SLOT, "invalid.slot")),
    ):
        (native / name).write_text(_HIDDEN)
    opened = []
    original = grokbot._read

    def watch(fd, name, sid):
        opened.append(name)
        return original(fd, name, sid)

    monkeypatch.setattr(grokbot, "_read", watch)
    adapter = GrokBotAdapter(config)
    probe = adapter.probe()
    assert probe.session_count == 1 and probe.label == "Grok Bot" and not opened
    assert probe.detail == str(Path("~", *parts, "Grok Bot", "sand-client-persistence"))
    assert adapter.detect().label == "Grok Bot" and opened == [good.name]
    opened.clear()
    (row,) = adapter.list_sessions()
    assert row.source_id == _ID and row.availability == "full" and opened == [good.name]
    inbox.mkdir(parents=True)
    assert adapter.list_sessions() == []  # Even an empty override hides native snapshots.
    staged = _stage(inbox, [_chat("Different")])
    (override,) = adapter.list_sessions()
    assert override.source_id == row.source_id and override.title == "Different"
    staged.unlink()
    inbox.rmdir()
    with pytest.raises(UnsupportedBody):
        adapter.snapshot_fingerprint(override)
    assert len(opened) == 2  # No fallback read of the native file after selection.


def test_probe_failure_is_not_absence_and_scan_failure_is_archive_wide(
    isolated, inbox, monkeypatch
):
    adapter = GrokBotAdapter(isolated[1])
    assert not adapter.probe().detected
    _stage(inbox, [_chat()])

    def denied(*args, **kwargs):
        raise PermissionError(_HIDDEN)

    with monkeypatch.context() as patch:
        patch.setattr(adapter, "_directory", denied)
        with pytest.raises(PermissionError):
            adapter.probe()
        scan = adapter.scan(snapshot_ids=set())
    assert not scan.sessions and scan.info.detected and scan.info.availability == "unsupported"
    assert [(w.session_id, w.code) for w in scan.warnings] == [("", "grokbot_unreadable")]
    assert _HIDDEN not in str(scan.warnings)


@pytest.mark.parametrize(
    "version,role,availability,code",
    [
        (2, "user", "unsupported", "grokbot_version"),
        (1, "bad", "unsupported", "grokbot_invalid"),
        (1, None, "metadata_only", "grokbot_no_chat"),
    ],
)
def test_counted_discovery_and_non_importable_reasons(
    isolated, inbox, version, role, availability, code
):
    adapter = GrokBotAdapter(isolated[1])
    row = _chat(role=role) if role else {"id": "n", "kind": "notice", "timestampMs": 2000}
    path = _stage(inbox, [row])
    path.write_text(path.read_text().replace('"schemaVersion": 1', f'"schemaVersion": {version}'))
    info = adapter.detect()
    assert info.detected and info.session_count == 1 and info.availability == availability
    assert info.detail == "imports/inbox/grokbot"
    scan = adapter.scan(snapshot_ids=set())
    (session,) = scan.sessions
    assert session.updated_ts == 2
    assert session.display_title == f"Grok Bot · {_ID[:8]} · 1970-01-01 00:00 UTC"
    assert _ID not in session.display_title
    assert session.availability == availability and scan.warnings[0].code == code
    assert all(w.session_id == _ID and _ID not in w.message for w in scan.warnings)


@pytest.mark.asyncio
async def test_account_and_bot_scope_diagnostics_only_for_selected(isolated, inbox):
    _, config = isolated
    for key in (_KEY, _KEY.replace(_SLOT, _OTHER), _KEY[:-1] + "2"):
        _stage(inbox, [_chat()], key=key)
    service = HarnessImportService(config)
    sessions = await service.list_sessions("grokbot")
    assert len({s.source_id for s in sessions}) == 3
    selected = ImportRequest(session_ids={"grokbot": [_ID]})
    for report in (await service.preview(selected), await service.import_sessions(selected)):
        assert [(w.session_id, w.code) for w in report.warnings if w.source] == [
            ("", "grokbot_snapshot"),
            (_ID, "grokbot_counts"),
        ]
    limited = await service.preview(ImportRequest(sources=["grokbot"], all=True, max_sessions=0))
    assert not limited.sessions and not limited.warnings
    result = await service.import_sessions(_ALL)
    assert len({r.target_session_id for r in result.sessions}) == 3
    assert sum(r.outcome == "skipped_already_imported" for r in result.sessions) == 1


@pytest.mark.asyncio
async def test_unreadable_and_ambiguous_windows_do_not_hide_siblings(isolated, inbox):
    home, config = isolated
    good = _stage(inbox, [_chat()])
    malformed = [
        b"{",
        b"{}",
        b"\xff",
        b'{"schemaVersion":1,"schemaVersion":1}',
        good.read_bytes().replace(b'"schemaVersion": 1', b'"schemaVersion": true'),
        good.read_bytes().replace(b'"schemaVersion": 1', b'"schemaVersion": 2'),
        good.read_bytes().replace(b'"role": "user"', b'"role":"assistant", "role":"user"'),
        good.read_bytes().replace(b"2000", b"NaN"),
    ]
    for i, body in enumerate(malformed):
        (inbox / _name(_KEY[:-2] + f"{i+10:02x}")).write_bytes(body)
    for i, rows in enumerate(
        (
            [],
            [None],
            [_chat(role="other")],
            [_chat(id="")],
            [_chat(timestampMs=False)],
            [_chat(), _chat()],
            [_chat(seq=1), _chat(seq=1, id="y")],
            [_chat(seq=-1)],
        )
    ):
        _stage(inbox, rows, key=_KEY[:-2] + f"{i+30:02x}")
    outside = home / "outside"
    outside.write_bytes(good.read_bytes())
    (inbox / _name(_KEY[:-1] + "2")).symlink_to(outside)
    (inbox / _name(_KEY[:-1] + "3")).hardlink_to(outside)
    os.mkfifo(inbox / _name(_KEY[:-1] + "4"))
    with (inbox / _name(_KEY[:-1] + "5")).open("wb") as handle:
        handle.truncate(store.MAX_LINE_BYTES + 1)
    result = await HarnessImportService(config).import_sessions(_ALL)
    assert [r.source_id for r in result.sessions if r.outcome == "imported"] == [_ID]
    assert sum(r.outcome == "metadata_only" for r in result.sessions) == 20
    codes = [w.code for w in result.warnings]
    assert codes.count("grokbot_invalid") == 15 and codes.count("grokbot_version") == 1
    assert codes.count("grokbot_unreadable") == 3
    assert codes.count("grokbot_oversized") == 1
    assert _SLOT not in json.dumps(result.to_dict()) and str(inbox) not in json.dumps(
        result.to_dict()
    )


def test_mid_read_rename_never_certifies_a_stale_inode(isolated, inbox, monkeypatch):
    home, config = isolated
    old = _stage(inbox, [_chat()])
    new = _stage(home, [_chat("Replaced")])
    original = grokbot.os.fdopen

    def replace(fd, *args, **kwargs):
        new.replace(old)
        return original(fd, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(grokbot.os, "fdopen", replace)
        scan = GrokBotAdapter(config).scan(snapshot_ids=None)
    assert not new.exists() and scan.sessions[0].availability == "unsupported"
    assert [warning.code for warning in scan.warnings] == ["grokbot_unreadable"]
    assert GrokBotAdapter(config).list_sessions()[0].title == "Replaced"


@pytest.mark.parametrize("component", ["imports", "inbox", "grokbot"])
def test_directory_links_refused_at_every_step(isolated, inbox, component):
    home, config = isolated
    source = config / "imports" / "inbox" / "grokbot"
    part = next(p for p in (source, *source.parents) if p.name == component)
    part.parent.mkdir(parents=True, exist_ok=True)
    outside = home / "foreign"
    _stage(outside / inbox.relative_to(part), [_chat()])
    part.symlink_to(outside, target_is_directory=True)
    scan = GrokBotAdapter(config).scan(snapshot_ids=None)
    assert not scan.sessions and [w.code for w in scan.warnings] == ["grokbot_unreadable"]


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["rewrite", "link", "directory"])
async def test_mapping_reread_after_fingerprint_is_pinned(isolated, inbox, monkeypatch, change):
    home, config = isolated
    path = _stage(inbox, [_chat()])
    service = HarnessImportService(config)
    adapter = service.adapters["grokbot"]
    assert isinstance(adapter, GrokBotAdapter)
    original = adapter.snapshot_fingerprint

    def changed(session):
        value = original(session)
        if change == "rewrite":
            _stage(inbox, [_chat("Changed")])
        elif change == "link":
            path.rename(home / "elsewhere")
            path.symlink_to(home / "elsewhere")
        else:
            inbox.rename(home / "elsewhere")
            inbox.symlink_to(home / "elsewhere", target_is_directory=True)
        return value

    monkeypatch.setattr(adapter, "snapshot_fingerprint", changed)
    result = await service.import_sessions(_ALL)
    assert result.sessions[0].outcome == "failed"
    assert f"Grok Bot · {_ID[:8]} changed" in result.sessions[0].warnings[-1]
    assert not (config / "sessions" / target_session_id("grokbot", _ID)).exists()
    assert path.name not in json.dumps(result.to_dict())


@pytest.mark.asyncio
async def test_agent_approval_pins_bytes_and_prevents_promotion(isolated, inbox, monkeypatch):
    _, config = isolated
    _stage(inbox, [_chat()])
    _stage(inbox, [], key=_KEY[:-1] + "2")
    jobs = ImportJobRegistry()
    monkeypatch.setattr(harness_import_tool, "JOBS", jobs)
    monkeypatch.setattr(harness_import_tool, "_PREVIEWS", OrderedDict())
    approvals = []

    async def approve(_tool, summary):
        approvals.append(summary)
        for suffix in ("1", "2", "3"):
            _stage(inbox, [_chat("Changed")], key=_KEY[:-1] + suffix)
        return True

    ctx = ToolContext(cwd=str(config), session_id="synthetic-replica", request_approval=approve)
    scope = {"source": "grokbot", "all": True, "include_memory": False}
    preview = await _agent_call(ctx, {"op": "preview", **scope})
    assert not preview.is_error and not approvals
    started = await _agent_call(
        ctx,
        {
            "op": "import",
            "confirm": True,
            "preview_token": _details(preview)["preview_token"],
            **scope,
        },
    )
    assert not started.is_error and len(approvals) == 1
    job_id = _details(started)["job_id"]
    job = jobs.get(job_id)
    assert job and job.task
    await job.task
    status = await _agent_call(ctx, {"op": "status", "job_id": job_id})
    result = _details(status)["result"]
    assert [r["outcome"] for r in result["sessions"]] == ["failed", "failed"]
    assert sum(w["code"] == "snapshot_changed_since_preview" for w in result["warnings"]) == 2
    assert not list((config / "sessions").glob("*"))
    assert _name() not in json.dumps([_details(preview), result, approvals])


def test_desktop_v1_route_localizes_evicted_window_and_reopens(isolated, inbox, monkeypatch):
    _, config = isolated
    monkeypatch.setattr(resolve, "shipped_locales", lambda: ("en", "es"))
    monkeypatch.setenv("LOP_LANG", "es")
    _stage(
        inbox,
        [
            _chat(seq=41),
            {**_send("text", content="Still here"), "id": "v", "seq": 42, "timestampMs": 3000},
        ],
        precedingTimestampMs=1000,
        acceptedSequenceHint=42,
    )
    base = "/v1/desktop/imports"
    headers = {"Authorization": "Bearer token"}
    body = {"sources": ["grokbot"], "all": True, "include_memory": False}
    expected = {
        render(msg.code, msg.params, locale="es")
        for msg in (
            details.grokbot_snapshot(),
            details.grokbot_incomplete(),
            details.grokbot_counts(replay=2, history=0, omitted=0),
        )
    }
    # Mount the shipping router, authentication and jobs without starting
    # unrelated daemon services or warming indexes during this test.
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=config)
    app.include_router(desktop_imports.router)
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "token")
    monkeypatch.setattr(desktop_imports, "JOBS", ImportJobRegistry())
    with TestClient(app) as client:
        assert client.get(f"{base}/sessions?source=grokbot").status_code == 401
        sources = client.get(f"{base}/sources", headers=headers).json()["result"]["sources"]
        source = next(s for s in sources if s["source"] == "grokbot")
        assert source["detected"] and source["label"] == "Grok Bot" and not source["root"]
        rows = client.get(f"{base}/sessions?source=grokbot", headers=headers).json()["result"][
            "sessions"
        ]
        assert rows[0]["source_id"] == _ID and set(rows[0]["warnings"]) == expected
        preview = client.post(f"{base}/preview", headers=headers, json=body).json()["result"]
        assert preview["total_messages"] == 2
        assert not (config / "sessions" / target_session_id("grokbot", _ID)).exists()
        job = client.post(f"{base}/jobs", headers=headers, json=body).json()["result"]["job_id"]
        deadline = time.monotonic() + 10
        while True:
            payload = client.get(f"{base}/jobs/{job}", headers=headers).json()["result"]
            if payload["state"] in ("done", "failed", "cancelled"):
                break
            assert time.monotonic() < deadline
            time.sleep(0.02)
        assert payload["state"] == "done"
        result = payload["result"]
        for report in (preview, result):
            assert expected <= {warning["message"] for warning in report["warnings"]}
        public = json.dumps([source, rows, preview, payload])
        assert not any(s in public for s in (str(inbox), _SLOT, _name(), "snapshot_digest"))
        messages, history = _reopen(
            config / "sessions" / result["sessions"][0]["target_session_id"]
        )
        assert messages == [("user", "Plan a release"), ("assistant", "Still here")]
        assert [record["entry"]["seq"] for record in history] == [41, 42]
