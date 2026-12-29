"""Regression tests for Phase 5 WS2C binding, preview, placement, avatar, and sort caches."""

from __future__ import annotations

import itertools
import json
import os
from pathlib import Path
from typing import Any

import pytest

from local_operator import agent_avatar, resume
from local_operator.session import catalog, placement


def _write_attachment(sessions_dir: Path, sid: str, *, team: str = "", agent: str = "") -> Path:
    sdir = sessions_dir / sid
    sdir.mkdir(parents=True, exist_ok=True)
    path = sdir / resume.ATTACHMENT_SIDECAR_NAME
    path.write_text(
        json.dumps({"team": team, "agent": agent, "goal": ""}),
        encoding="utf-8",
    )
    return path


def test_binding_cache_hydration_persistence_and_exact_stat_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hydrated roots persist and reload bindings across restarts with exact stat validation."""
    sessions = tmp_path / "sessions"
    s1 = "111111111111"
    s2 = "222222222222"
    p1 = _write_attachment(sessions, s1, team="eng", agent="coder")
    p2 = _write_attachment(sessions, s2, team="ops", agent="reviewer")

    # 1. Unhydrated root NEVER writes session-bindings-cache.v1.json into tmp_path.
    unhydrated_root = tmp_path / "unhydrated"
    _write_attachment(unhydrated_root / "sessions", s1, team="t", agent="a")
    catalog._BINDING_MEMO.clear()
    res_unhydrated = catalog._memoized_bindings_batch(unhydrated_root / "sessions", [s1])
    assert res_unhydrated == {s1: ("t", "a")}
    assert not catalog._binding_cache_path(unhydrated_root).exists()

    # 2. Registering root via hydrate_binding_cache enables persistence on cold batch misses.
    catalog._BINDING_MEMO.clear()
    assert catalog.hydrate_binding_cache(tmp_path) == 0
    res_cold = catalog._memoized_bindings_batch(sessions, [s1, s2])
    assert res_cold == {s1: ("eng", "coder"), s2: ("ops", "reviewer")}
    catalog._wait_binding_cache_saves(timeout=5.0)
    cache_file = catalog._binding_cache_path(tmp_path)
    assert cache_file.is_file()

    # 3. Clearing _BINDING_MEMO WITHOUT calling hydrate_binding_cache does NOT auto-hydrate.
    catalog._BINDING_MEMO.clear()
    loads = 0
    real_load = resume._load_session_binding_file

    def spy_load(path: Path) -> tuple[str, str] | None:
        nonlocal loads
        loads += 1
        return real_load(path)

    monkeypatch.setattr(resume, "_load_session_binding_file", spy_load)
    assert catalog._memoized_bindings_batch(sessions, [s1, s2]) == {
        s1: ("eng", "coder"),
        s2: ("ops", "reviewer"),
    }
    assert loads == 2, "must not auto-hydrate when hydrate_binding_cache was not called"

    # 4. Simulated restart: clear _BINDING_MEMO, call hydrate_binding_cache -> 0 file reads!
    catalog._BINDING_MEMO.clear()
    loads = 0
    assert catalog.hydrate_binding_cache(tmp_path) == 2
    assert catalog._memoized_bindings_batch(sessions, [s1, s2]) == {
        s1: ("eng", "coder"),
        s2: ("ops", "reviewer"),
    }
    assert loads == 0, "hydrated entries matching os.stat must not re-open attachment.json"

    # 5. Editing or deleting an attachment.json invalidates immediately despite hydrated cache.
    tmp_new = p1.with_name(".attachment.tmp")
    tmp_new.write_text(
        json.dumps({"team": "eng-v2", "agent": "architect", "goal": ""}),
        encoding="utf-8",
    )
    os.replace(tmp_new, p1)
    p2.unlink()

    res_changed = catalog._memoized_bindings_batch(sessions, [s1, s2])
    assert res_changed == {s1: ("eng-v2", "architect"), s2: ("", "")}
    assert loads == 1

    # 6. Corrupt cache file degrades cleanly to 0 without raising.
    catalog._BINDING_MEMO.clear()
    cache_file.write_text("{corrupt json", encoding="utf-8")
    assert catalog.hydrate_binding_cache(tmp_path) == 0


def test_session_preview_plain_fast_path_parity_and_skips_tool_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cold plain-transcript preview matches _tail_entries byte-for-byte and skips tool rows."""
    sdir = tmp_path / "sessions" / "preview00001"
    sdir.mkdir(parents=True)
    transcript = sdir / "transcript.jsonl"
    lines: list[str] = []
    # Older assistant line + 25 noisy tool-result lines before the final assistant reply.
    lines.append(
        json.dumps(
            {
                "type": "message",
                "payload": {"role": "assistant", "content": [{"type": "text", "text": "older"}]},
            }
        )
    )
    for idx in range(25):
        lines.append(
            json.dumps(
                {
                    "type": "tool_result",
                    "payload": {
                        "role": "tool",
                        "content": [{"type": "text", "text": f"out-{idx}"}],
                    },
                }
            )
        )
    lines.append(
        json.dumps(
            {
                "type": "message",
                "payload": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Final answer ready."}],
                },
            }
        )
    )
    lines.append(
        json.dumps(
            {
                "type": "message",
                "payload": {"role": "user", "content": [{"type": "text", "text": "thanks"}]},
            }
        )
    )
    transcript.write_text("\n".join(lines) + "\n", encoding="utf-8")

    expected = resume._preview_from_entries(resume._tail_entries(sdir), resume.PREVIEW_MAX_CHARS)
    assert expected == "Final answer ready."

    resume._PREVIEW_CACHE.invalidate(transcript)
    json_parses = 0
    real_parse = resume.load_json_tolerant

    def spy_parse(text: str) -> Any:
        nonlocal json_parses
        json_parses += 1
        return real_parse(text)

    monkeypatch.setattr(resume, "load_json_tolerant", spy_parse)

    # Cold plain preview skips trailing user line and never parses the 25 older tool rows!
    got = resume.session_preview(sdir)
    assert got == expected
    assert json_parses == 1

    # Warm hit parses 0 lines.
    json_parses = 0
    assert resume.session_preview(sdir) == expected
    assert json_parses == 0

    # Unicode-escaped role (\u0061ssistant) is still parsed losslessly!
    sdir_uni = tmp_path / "sessions" / "preview00002"
    sdir_uni.mkdir(parents=True)
    uni_line = (
        '{"type":"message","payload":{"role":"\\u0061ssistant",'
        '"content":[{"type":"text","text":"Unicode role reply"}]}}\n'
    )
    (sdir_uni / "transcript.jsonl").write_text(uni_line, encoding="utf-8")
    assert resume.session_preview(sdir_uni) == "Unicode role reply"


def test_read_stamp_enoent_fast_path_and_positive_stat_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """read_stamp handles ENOENT cleanly, caches positive hits, and invalidates on remove/edit."""
    sid = "stamp0000001"
    assert placement.read_stamp(tmp_path, sid) is None

    stamp = placement.MeshStamp(
        session_id=sid,
        network_id="net_1",
        home_device="dev_home",
        placement=placement.local_placement(),
        replicas=["dev_peer"],
    )
    placement.write_stamp(tmp_path, stamp)

    loads = 0
    real_load = placement._load_stamp_file

    def spy_load(path: Path) -> placement.MeshStamp | None:
        nonlocal loads
        loads += 1
        return real_load(path)

    monkeypatch.setattr(placement, "_load_stamp_file", spy_load)

    first = placement.read_stamp(tmp_path, sid)
    second = placement.read_stamp(tmp_path, sid)
    assert first is not None and second is not None
    assert first.home_device == "dev_home" and second.home_device == "dev_home"
    assert loads == 1, "second read of unchanged mesh.json must hit _STAMP_CACHE"

    # Mutating returned copy must not poison the cache.
    first.replicas.append("mutated")
    third = placement.read_stamp(tmp_path, sid)
    assert third is not None and third.replicas == ["dev_peer"]
    assert loads == 1

    # Removing stamp invalidates immediately.
    placement.remove_stamp(tmp_path, sid)
    assert placement.read_stamp(tmp_path, sid) is None


def test_session_row_fields_empty_bound_agent_skips_attachment_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Passing explicit bound_agent='' must NOT re-read sessions/<id>/attachment.json."""
    sid = "avatar000001"
    _write_attachment(tmp_path / "sessions", sid, team="t", agent="coder")

    reads = 0
    real_read = agent_avatar._read_attachment_agent

    def spy_read(root: Path, session_id: str) -> str:
        nonlocal reads
        reads += 1
        return real_read(root, session_id)

    monkeypatch.setattr(agent_avatar, "_read_attachment_agent", spy_read)

    # Explicit empty string skips disk read of attachment.json completely.
    fields = agent_avatar.session_row_fields(tmp_path, sid, "")
    assert fields == {"agent_id": None, "avatar_sha256": None}
    assert reads == 0

    # Omitting agent_name (None) falls back to reading attachment.json as documented.
    agent_avatar.session_row_fields(tmp_path, sid, None)
    assert reads == 1


def test_catalog_entry_running_fast_path_matches_status_code_exhaustively() -> None:
    """CatalogEntry.running fast path agrees with status_code across every state combination."""
    for (
        jobs_running,
        subagents_running,
        live_state,
        pending,
        waiting_on,
        leaving,
        unseen,
        wakes,
    ) in itertools.product(
        (None, 0, 1),
        (None, 0, 1),
        ("", "idle", "attached", "busy", "wedged"),
        (None, "approval", "question"),
        (0, 1),
        ("", "Leaving"),
        (False, True),
        (0, 1),
    ):
        row = resume.SessionRow(
            id="aaaa11112222",
            mtime=100.0,
            name="test",
            created_at=90.0,
            live_state=live_state,
            pending=pending,
            waiting_on=waiting_on,
            leaving=leaving,
            jobs_running=jobs_running,
            subagents_running=subagents_running,
            wakes=wakes,
        )
        entry = catalog.CatalogEntry(
            row=row,
            unseen=unseen,
            completion_kind="complete" if unseen else "",
            completion_token="tok" if unseen else "",
        )
        expected = entry.status_code in catalog.RUNNING_STATUS_CODES or row.background_work
        assert entry.running is expected, (
            jobs_running,
            subagents_running,
            live_state,
            pending,
            waiting_on,
            leaving,
            unseen,
            wakes,
            entry.status_code,
        )
        assert entry.activity_key == (0 if expected else 1, -row.mtime, row.id)
