"""Codex body identity and history boundaries under active journal changes."""

from __future__ import annotations

import json
from contextlib import contextmanager

import pytest

from local_operator.harness_import import store
from local_operator.harness_import.service import HarnessImportService
from local_operator.harness_import.sources import codex
from local_operator.harness_import.types import ImportRequest
from local_operator.session.transcript import Transcript
from tests.unit.harness_import.test_pagination import _write_codex_db


def _meta(sid, parent=None, **fields):
    if parent:
        fields["source"] = {"subagent": {"thread_spawn": {"parent_thread_id": parent}}}
    return {"type": "session_meta", "payload": {"id": sid, **fields}}


def _turn(text):
    return {
        "type": "response_item",
        "payload": {"type": "message", "role": "user", "content": [text]},
    }


def _write(path, *records, append=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in records).encode()
    if path.suffix == ".zst":
        data = codex._zstd_decoder().compress(data)
    with path.open("ab" if append else "wb") as handle:
        handle.write(data)
    return path


def _request(*ids):
    return ImportRequest(
        session_ids={"codex": list(ids)}, include_subagents=True, include_memory=False
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("shadow", ["a", "z"])
async def test_duplicate_unindexed_id_never_picks_a_filename(isolated, shadow):
    home, config = isolated
    sessions = home / ".codex/sessions"
    for sid in ("p", "q"):
        _write(sessions / f"rollout-{sid}.jsonl", _meta(sid), _turn(sid))
    _write(sessions / "rollout-child.jsonl", _meta("child", "p"), _turn("approved"))
    service = HarnessImportService(config)
    assert (await service.preview(_request("p"))).total_sessions == 2
    adapter = codex.CodexAdapter(config)
    assert adapter.browse_page().total_count == 3  # warm the header cache
    shadow_path = _write(sessions / f"rollout-{shadow}.jsonl", _meta("child", "q"), _turn("shadow"))
    for rows in (
        adapter.browse_page(include_subagents=True).sessions,
        adapter.list_sessions(include_subagents=True),
        adapter.resolve_sessions(["child"], include_subagents=True),
        adapter.resolve_sessions(["child"], full_validation=False),
    ):
        assert not any(r.source_id == "child" and r.availability == "full" for r in rows)
    assert (await service.preview(_request("p", "q"))).total_sessions == 2
    exact = _request("child")
    exact.exact_session_ids = True
    result = await service.import_sessions(exact)
    assert not any(r.outcome == "imported" for r in result.sessions)
    assert not list((config / "sessions").rglob("*.jsonl"))
    _write(shadow_path, _meta("child", "p"), _turn("also shadow"))
    assert (await service.preview(_request("p"))).total_sessions == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "second",
    [
        _meta("other", "p"),
        _meta("child", "q"),
        _meta("child", "p", parent_thread_id="q"),
        _meta("child"),
        _meta("child", "p", subagent_history_start_ordinal=4),
        json.dumps(_meta("child", "p")).replace('"id":', '"id": "other", "id":'),
        json.dumps(_meta("child", "q")).replace("session_meta", r"\u0073ession_meta"),
    ],
)
async def test_conflicting_late_meta_never_maps_either_body(isolated, second):
    home, config = isolated
    path = home / ".codex/sessions/rollout-child.jsonl"
    _write(path, _meta("child", "p"), *[_turn("first")] * 70, second, _turn("other"))
    service = HarnessImportService(config)
    # Direct opt-out reads still check every header, not just the discovery probe.
    request = ImportRequest(session_ids={"codex": ["child"]}, include_memory=False)
    assert (await service.preview(request)).total_messages == 0
    result = await service.import_sessions(request)
    assert [r.outcome for r in result.sessions] == ["failed"]
    assert not list((config / "sessions").rglob("*.jsonl"))
    # An ambiguous child cannot also be a bridge to an otherwise valid agent.
    _write(path.with_name("rollout-p.jsonl"), _meta("p"), _turn("root"))
    _write(path.with_name("rollout-g.jsonl"), _meta("g", "child"), _turn("grandchild"))
    assert [r["source_id"] for r in (await service.preview(_request("p"))).sessions] == ["p"]


@pytest.mark.asyncio
@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.zst"])
async def test_history_cut_counts_skipped_rollout_lines(isolated, monkeypatch, suffix):
    home, config = isolated
    monkeypatch.setattr(store, "MAX_LINE_BYTES", 384)
    _write(
        home / f".codex/sessions/rollout-child{suffix}",
        _meta("child", "p", subagent_history_start_ordinal=4),
        _turn("x" * 1000),
        "{malformed",
        _turn("inherited"),
        _turn("local one"),
        _turn("local two"),
    )
    service = HarnessImportService(config)
    request = _request("child")
    assert (await service.preview(request)).total_messages == 2
    (row,) = (await service.import_sessions(request)).sessions
    assert row.outcome == "imported" and row.messages == 2
    text = Transcript(config / "sessions" / row.target_session_id).path.read_text()
    assert "inherited" not in text and "local one" in text and "local two" in text


@pytest.mark.asyncio
async def test_home_relative_sqlite_path_is_expanded_before_confinement(isolated):
    home, config = isolated
    body = _write(
        home / ".codex/sessions/rollout-ok.jsonl", _meta("ok"), _turn("one"), _turn("two")
    )
    _write(home / "outside.jsonl", _meta("outside"), _turn("private"))
    # SQLite owns the ID; an unindexed shadow must neither substitute for it
    # nor make it unavailable as an ambiguous unindexed claim.
    _write(body.with_name("rollout-shadow.jsonl"), _meta("ok", "outside"), _turn("private"))
    _write_codex_db(
        home,
        [
            ("ok", "~/.codex/sessions/rollout-ok.jsonl", 10, ""),
            ("outside", "~/outside.jsonl", 9, ""),
        ],
    )
    adapter = codex.CodexAdapter(config)
    for rows in (
        adapter.list_sessions(include_subagents=True),
        adapter.browse_page().sessions,
        adapter.resolve_sessions(["ok", "outside"]),
        adapter.resolve_sessions(["ok", "outside"], full_validation=False),
    ):
        ok, outside = rows
        assert ok.path == body and ok.availability == "full"
        assert outside.availability == "metadata_only"
    service = HarnessImportService(config)
    assert (await service.preview(_request("ok"))).total_messages == 2
    (row,) = (await service.import_sessions(_request("ok"))).sessions
    assert row.outcome == "imported" and row.messages == 2
    assert "private" not in Transcript(config / "sessions" / row.target_session_id).path.read_text()


@pytest.mark.asyncio
@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.zst"])
@pytest.mark.parametrize(
    "change", ["id", "parent", "lost_spawn", "history", "late_meta", "symlink", "append"]
)
async def test_worker_validates_current_child_before_mapping(isolated, suffix, change):
    home, config = isolated
    sessions = home / ".codex/sessions"
    _write(sessions / "rollout-p.jsonl", _meta("p"), _turn("root"))
    body = _write(sessions / f"rollout-child{suffix}", _meta("child", "p"), _turn("original"))
    changed = False

    def progress(state):
        nonlocal changed
        if changed or state.phase != "session" or state.session_id != "child":
            return
        changed = True
        if change == "append":
            _write(body, _turn("appended"), append=True)
            return
        if change == "late_meta":
            _write(body, _meta("child", "q"), _turn("replacement"), append=True)
            return
        sid = "other" if change == "id" else "child"
        parent = {"parent": "q", "lost_spawn": None}.get(change, "p")
        meta = _meta(sid, parent, subagent_history_start_ordinal=1 if change == "history" else 0)
        other = _write(home / f"replacement{suffix}", meta, _turn("replacement"))
        if change == "symlink":
            body.unlink()
            body.symlink_to(other)
        else:
            other.replace(body)

    result = await HarnessImportService(config).import_sessions(_request("p"), progress)
    assert changed
    by_id = {r.source_id: r for r in result.sessions}
    assert by_id["p"].outcome == "imported"
    row = by_id["child"]
    if change == "append":
        assert row.outcome == "imported" and row.messages == 2
        text = Transcript(config / "sessions" / row.target_session_id).path.read_text()
        assert "original" in text and "appended" in text
    else:
        assert row.outcome == "failed" and row.warnings
        if row.target_session_id:
            assert not (config / "sessions" / row.target_session_id).exists()
        assert not any(
            b"replacement" in p.read_bytes() for p in (config / "sessions").rglob("*.jsonl")
        )


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.zst"])
def test_mapping_uses_the_confined_descriptor_even_if_path_rotates(isolated, monkeypatch, suffix):
    home, config = isolated
    body = _write(home / f".codex/sessions/rollout-child{suffix}", _meta("child", "p"), _turn("ok"))
    adapter = codex.CodexAdapter(config)
    (row,) = adapter.resolve_sessions(["child"], include_subagents=True)
    other = _write(home / f"replacement{suffix}", _meta("other"), _turn("wrong"))
    original = store.open_source_file

    @contextmanager
    def rotate(*args, **kwargs):
        with original(*args, **kwargs) as handle:
            other.replace(body)
            yield handle

    monkeypatch.setattr(store, "open_source_file", rotate)
    assert [event.text for event in adapter.read_session(row)] == [["ok"]]
    assert not other.exists()
