"""Sidebar labels must survive selection and first import, without becoming identity."""

from __future__ import annotations

import json

import pytest

from local_operator.harness_import import service as import_service
from local_operator.harness_import import store
from local_operator.harness_import.service import HarnessImportService
from local_operator.harness_import.types import ImportRequest
from local_operator.resume import stored_session_title, write_session_title
from local_operator.session.transcript import Transcript

from .test_pagination import (
    _write_chatgpt_inbox,
    _write_codex_db,
    _write_omp_session,
    _write_opencode_inbox,
    _write_pi_session,
)


async def _round_trip(service, config, source, sid, title):
    (match,) = (await service.browse_page(source, limit=1, query=title)).sessions
    (checked,), complete = await service.resolve_sessions(source, [sid])
    listed = {row.source_id: row for row in await service.list_sessions(source)}
    assert complete
    for row in (match, checked, listed[sid]):
        assert (row.source_id, row.display_title) == (sid, title)
    request = ImportRequest(session_ids={source: [sid]}, include_memory=False)
    (preview,) = (await service.preview(request)).sessions
    assert preview["title"] == title
    (result,) = (await service.import_sessions(request)).sessions
    assert result.outcome == "imported"
    target = config / "sessions" / result.target_session_id
    assert stored_session_title(target) == title
    return target


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source,sid,title",
    [
        ("chatgpt", "cgpt-00", "ChatGPT Topic 00"),
        ("opencode", "ses_oc_00", "OpenCode Chat 00"),
        ("omp", "omp-example", "Custom heading"),
        ("pi", "pi-example", "Named session"),
    ],
)
async def test_native_sidebar_titles(isolated, source, sid, title):
    home, config = isolated
    if source in ("omp", "pi"):
        write = _write_omp_session if source == "omp" else _write_pi_session
        write(home, sid, title, mtime_ns=1_700_000_000_000_000_000)
    else:
        stage = _write_chatgpt_inbox if source == "chatgpt" else _write_opencode_inbox
        stage(config, 1)
    await _round_trip(HarnessImportService(config), config, source, sid, title)


@pytest.mark.asyncio
@pytest.mark.parametrize("sampled", [True, False])
async def test_omp_slot_survives_a_hidden_title_change(isolated, sampled):
    home, config = isolated
    sid = "omp-slot"
    path = _write_omp_session(home, sid, "Previous", mtime_ns=1_700_000_000_000_000_000)
    header, old, message = map(json.loads, path.read_text().splitlines())
    slot = {
        "type": "title",
        "v": 1,
        "title": "Current" if sampled else "Older",
        "updatedAt": header["timestamp"],
        "source": "user",
        "pad": "",
    }
    slot["pad"] = " " * (256 - len(json.dumps(slot)) - 1)
    old.update(type="title_change", id="old", parentId="m1")
    # Only the long journal hides the final rename between the two windows.
    current = {**old, "id": "current", "parentId": "old", "title": "Current"}
    gap = "x" * (70_000 if sampled else 0)
    tail = "y" * (40_000 if sampled else 0)
    records = [slot, header, message, old, {"padding": gap}, current, {"padding": tail}]
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    service = HarnessImportService(config)
    assert not (await service.browse_page("omp", query="Previous")).sessions
    await _round_trip(service, config, "omp", sid, "Current")


def _index_line(sid, name, updated: str | None = "2026-03-01T00:00:00Z"):
    return json.dumps({"id": sid, "thread_name": name, "updated_at": updated}) + "\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("indexed", [True, False])
async def test_codex_sidebar_rename_is_metadata_not_history(codex_store, indexed):
    home, config = codex_store
    root = home / ".codex"
    sid = "codex-synthetic"
    if indexed:
        body = next(root.rglob("rollout-synthetic.jsonl"))
        _write_codex_db(home, [(sid, str(body), 1_700_000_000, "Stale heading")])
    index = root / "session_index.jsonl"
    index.write_text(_index_line(sid, "First name") + _index_line("absent", "Orphan"))
    service = HarnessImportService(config)
    page = await service.browse_page("codex")
    assert {s.source_id for s in page.sessions} == {sid, "codex-rollback"}
    assert next(s for s in page.sessions if s.source_id == sid).display_title == "First name"

    # Only the index changes. Physical order wins, even when clocks disagree.
    with index.open("a") as out:
        out.write(_index_line(sid, "  Revised\nheading  ", "2026-02-01T00:00:00Z"))
        out.write(_index_line(sid, " ") + _index_line(sid, 1) + _index_line([], "Bad ID"))
        for duplicate in ('"id":"codex-rollback"', '"thread_name":"Other"'):
            out.write("{" + duplicate + "," + _index_line(sid, "Conflicting")[1:])
        out.write(_index_line(sid, "Missing timestamp", None) + '[]\n{"partial":')
    before = index.read_bytes(), index.stat().st_mtime_ns
    for stale in ("Stale heading", "First name", "Orphan"):
        assert not (await service.browse_page("codex", query=stale)).sessions
    target = await _round_trip(service, config, "codex", sid, "Revised heading")
    assert (index.read_bytes(), index.stat().st_mtime_ns) == before
    transcript = (target / "transcript.jsonl").read_text()
    assert "Synthetic Codex" in transcript and "Revised heading" not in transcript

    write_session_title(target, "Local edit", user_set=True, past_names=[])
    index.write_text(_index_line(sid, "New upstream name"))
    request = ImportRequest(session_ids={"codex": [sid]}, include_memory=False)
    (again,) = (await service.import_sessions(request)).sessions
    assert (again.outcome, again.target_session_id) == ("skipped_already_imported", target.name)
    assert stored_session_title(target) == "Local edit"


@pytest.mark.asyncio
async def test_partial_retry_preserves_a_local_title_edit(codex_store, monkeypatch):
    home, config = codex_store
    sid = "codex-rollback"
    (home / ".codex" / "session_index.jsonl").write_text(_index_line(sid, "Upstream"))
    request = ImportRequest(session_ids={"codex": [sid]}, include_memory=False)
    service = HarnessImportService(config)
    append = Transcript.append_imported

    async def cancel_after_commit(self, *args, **kwargs):
        result = await append(self, *args, **kwargs)
        service.cancel()
        return result

    with monkeypatch.context() as patch:
        patch.setattr(import_service, "BATCH_ROWS", 1)
        patch.setattr(Transcript, "append_imported", cancel_after_commit)
        assert (await service.import_sessions(request)).state == "cancelled"
    (target,) = (config / "sessions").iterdir()
    assert len(Transcript(target).entry_ids()) == 1
    assert stored_session_title(target) == "Upstream"
    write_session_title(target, "Local edit", user_set=True, past_names=[])
    (retry,) = (await HarnessImportService(config).import_sessions(request)).sessions
    assert retry.target_session_id == target.name and len(Transcript(target).entry_ids()) > 1
    assert stored_session_title(target) == "Local edit"


@pytest.mark.asyncio
async def test_codex_sidebar_index_is_confined_bounded_and_redacted(codex_store):
    home, config = codex_store
    index = home / ".codex" / "session_index.jsonl"
    sid = "codex-rollback"
    outside = home / "outside.jsonl"
    outside.write_text(_index_line(sid, "External name"))
    index.symlink_to(outside)
    service = HarnessImportService(config)
    assert not (await service.browse_page("codex", query="External name")).sessions
    index.unlink()
    with index.open("wb") as handle:
        handle.write(_index_line(sid, "Oversized").encode())
        handle.truncate(store.MAX_LINE_BYTES + 1)
    assert not (await service.browse_page("codex", query="Oversized")).sessions
    index.write_text(_index_line(sid, "Report Bearer " + "z" * 40))
    assert not (await service.browse_page("codex", query="zzz")).sessions
    (row,) = (await service.browse_page("codex", query="Report Bearer")).sessions
    assert "zzz" not in row.display_title
    target = await _round_trip(service, config, "codex", sid, row.display_title)
    assert "rolled back question" not in (target / "transcript.jsonl").read_text()
