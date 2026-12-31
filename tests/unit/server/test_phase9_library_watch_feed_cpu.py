"""Phase 9 CPU-reduction regression tests for Library indexer, MacSessionWatch, and DesktopFeed."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator import resume
from local_operator.library import index as library_index
from local_operator.library import indexer as library_indexer
from local_operator.library import session_watch
from local_operator.server.utils import desktop_feed
from local_operator.session.runtime.types import SessionRecord

PARENT_ID = "aa0000000001"
CHILD_A = "bb0000000001"
CHILD_B = "bb0000000002"


def _write_transcript(session_dir: Path, filename: Path, *, row_id: str = "w1") -> None:
    session_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "id": row_id,
            "ts": 10.0,
            "type": "message",
            "payload": {
                "kind": "message",
                "role": "assistant",
                "content": [],
                "tool_calls": [
                    {
                        "id": f"tc-{row_id}",
                        "name": "write",
                        "arguments": {"path": str(filename), "content": "hi"},
                    }
                ],
            },
        },
        {
            "id": f"{row_id}-res",
            "ts": 10.5,
            "type": "message",
            "payload": {
                "kind": "message",
                "role": "tool",
                "tool_call_id": f"tc-{row_id}",
                "name": "write",
                "content": [{"type": "text", "text": f"Wrote {filename}"}],
            },
        },
    ]
    (session_dir / "transcript.jsonl").write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows),
        encoding="utf-8",
    )


def _atomic_write_json(path: Path, payload: Any) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)


def _roster_payload(
    records: list[dict[str, Any]],
    *,
    generation: int = 1,
    jobs: list[dict[str, Any]] | None = None,
    accounting: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "version": 1,
        "generation": generation,
        "jobs": jobs if jobs is not None else [],
        "records": records,
        "accounting": accounting if accounting is not None else [],
    }


# ---------------------------------------------------------------------------
# A. Library indexer: structural _roster_signature, LRU cap, rescan cooldown
# ---------------------------------------------------------------------------


def test_structural_roster_signature_ignores_volatile_churn_and_catches_structural_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    library_indexer.reset_for_tests()
    library_index._ROSTER_DIGESTS.clear()

    parent_file = tmp_path / "parent.txt"
    parent_file.write_text("parent", encoding="utf-8")
    child_a_file = tmp_path / "child_a.txt"
    child_a_file.write_text("a", encoding="utf-8")
    child_b_file = tmp_path / "child_b.txt"
    child_b_file.write_text("b", encoding="utf-8")

    parent_dir = tmp_path / "sessions" / PARENT_ID
    child_a_dir = tmp_path / "sessions" / CHILD_A
    child_b_dir = tmp_path / "sessions" / CHILD_B
    _write_transcript(parent_dir, parent_file, row_id="p1")
    _write_transcript(child_a_dir, child_a_file, row_id="a1")
    _write_transcript(child_b_dir, child_b_file, row_id="b1")
    (child_a_dir / "origin.json").write_text(json.dumps({"origin": "subagent"}), encoding="utf-8")
    (child_b_dir / "origin.json").write_text(json.dumps({"origin": "subagent"}), encoding="utf-8")

    roster_path = parent_dir / library_index.ROSTER_SIDECAR
    base_record = {
        "job_id": "j1",
        "label": "scout",
        "agent_role": "scout",
        "depth": 1,
        "session_dir": str(child_a_dir),
        "outcome": None,
        "last_step": "step 1",
        "last_progress_at": 100.0,
    }
    _atomic_write_json(roster_path, _roster_payload([dict(base_record)], generation=100))

    assert library_indexer.rebuild_now(tmp_path) == 1
    try:
        key_initial = library_indexer._roster_key(parent_dir)
        assert key_initial.startswith("v1:")

        # Volatile rewrite via atomic os.replace (new inode, new mtime, new size, bumped generation,
        # updated jobs/accounting/progress/outcome/result_text) must produce the EXACT same key
        # and trigger ZERO _session_entry rescans.
        volatile_record = {
            **base_record,
            "outcome": "completed",
            "last_step": "step 999 with lots of extra progress text",
            "last_progress_at": 999999.0,
            "result_text": "done " * 50,
        }
        _atomic_write_json(
            roster_path,
            _roster_payload(
                [volatile_record],
                generation=73351,
                jobs=[{"id": "j1", "status": "running", "tokens": 123456}],
                accounting=[{"model": "test", "input_tokens": 99999}],
            ),
        )
        key_after_volatile = library_indexer._roster_key(parent_dir)
        assert key_after_volatile == key_initial

        idx = library_indexer.LibraryIndexer(tmp_path)
        scan_calls = 0
        real_entry = library_index._session_entry

        def spy_entry(*args: Any, **kwargs: Any) -> Any:
            nonlocal scan_calls
            scan_calls += 1
            return real_entry(*args, **kwargs)

        monkeypatch.setattr(library_index, "_session_entry", spy_entry)
        assert idx.scan_session(PARENT_ID) is False
        assert scan_calls == 0

        # Structural edit 1: rename label -> key changes immediately, rescan runs.
        renamed_record = {**volatile_record, "label": "lead-scout"}
        _atomic_write_json(roster_path, _roster_payload([renamed_record], generation=73352))
        key_renamed = library_indexer._roster_key(parent_dir)
        assert key_renamed != key_initial
        assert idx.scan_session(PARENT_ID) is True
        assert scan_calls == 1

        # Structural edit 2: add child B -> key changes immediately, rescan runs.
        child_b_record = {
            "job_id": "j2",
            "label": "coder",
            "agent_role": "coder",
            "depth": 2,
            "session_dir": str(child_b_dir),
        }
        _atomic_write_json(
            roster_path, _roster_payload([renamed_record, child_b_record], generation=73353)
        )
        key_added = library_indexer._roster_key(parent_dir)
        assert key_added != key_renamed
        assert idx.scan_session(PARENT_ID) is True
        assert scan_calls == 2

        # Structural edit 3: remove child B -> key reverts to key_renamed, rescan runs.
        _atomic_write_json(roster_path, _roster_payload([renamed_record], generation=73354))
        assert library_indexer._roster_key(parent_dir) == key_renamed
        assert idx.scan_session(PARENT_ID) is True
        assert scan_calls == 3

        # Fallback: malformed JSON hashes raw bytes cleanly with "raw:" prefix instead of raising.
        roster_path.write_text("{corrupt-json", encoding="utf-8")
        raw_key_1 = library_indexer._roster_key(parent_dir)
        assert raw_key_1.startswith("raw:")
        roster_path.write_text("{corrupt-json-v2", encoding="utf-8")
        raw_key_2 = library_indexer._roster_key(parent_dir)
        assert raw_key_2.startswith("raw:") and raw_key_2 != raw_key_1
    finally:
        library_indexer.reset_for_tests()


def test_roster_digests_lru_is_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    library_index._ROSTER_DIGESTS.clear()
    monkeypatch.setattr(library_index, "_ROSTER_DIGESTS_MAX", 4)
    dirs: list[Path] = []
    for i in range(7):
        sdir = tmp_path / f"s{i:011d}"
        sdir.mkdir()
        _atomic_write_json(sdir / library_index.ROSTER_SIDECAR, _roster_payload([], generation=i))
        dirs.append(sdir)
        sig = library_index._roster_signature(sdir)
        assert sig is not None and sig["digest"].startswith("v1:")

    assert len(library_index._ROSTER_DIGESTS) == 4
    expected_tail = {os.path.realpath(str(d / library_index.ROSTER_SIDECAR)) for d in dirs[-4:]}
    assert set(library_index._ROSTER_DIGESTS.keys()) == expected_tail


def test_indexer_worker_rescan_cooldown_defers_and_drains_without_blocking_first_seen_or_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    library_indexer.reset_for_tests()
    idx = library_indexer.LibraryIndexer(tmp_path, rescan_cooldown_s=10.0)
    idx.store.ensure_schema()

    scans: list[str] = []

    def fake_scan(sid: str) -> bool:
        scans.append(sid)
        return True

    monkeypatch.setattr(idx, "scan_session", fake_scan)

    # Synchronous (non-worker) calls never enforce cooldown.
    assert idx.process_dirty([PARENT_ID]) == 1
    assert idx.process_dirty([PARENT_ID]) == 1
    assert scans == [PARENT_ID, PARENT_ID]

    # On the worker thread: first-seen session runs immediately, second within cooldown defers.
    scans.clear()
    monkeypatch.setattr(idx, "_thread", threading.current_thread())
    monkeypatch.setattr(idx, "_rest", lambda _spent: None)

    assert idx.process_dirty([PARENT_ID]) == 1
    assert scans == [PARENT_ID]
    assert PARENT_ID not in idx._deferred_dirty

    assert idx.process_dirty([PARENT_ID]) == 0
    assert scans == [PARENT_ID]
    assert PARENT_ID in idx._deferred_dirty
    wait_s = idx._next_deferred_wait()
    assert wait_s is not None and wait_s > 0.0

    # Simulate cooldown expiry: _pop_due_deferred drains it and next process_dirty rescans.
    idx._last_scanned_at[PARENT_ID] = time.monotonic() - 20.0
    idx._deferred_dirty[PARENT_ID] = time.monotonic() - 1.0
    due = idx._pop_due_deferred()
    assert due == [PARENT_ID]
    assert idx.process_dirty(due) == 1
    assert scans == [PARENT_ID, PARENT_ID]


# ---------------------------------------------------------------------------
# B. MacSessionWatch: cold sweep isolation, dir-mtime gating, dormant tiering
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform != "darwin", reason="MacSessionWatch is macOS-only")
def test_mac_session_watch_hot_events_do_not_pin_cold_sweep_cadence(tmp_path: Path) -> None:
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    hot_sid = "111111111111"
    (sessions / hot_sid).mkdir()
    (sessions / hot_sid / "transcript.jsonl").write_text('{"id":"0"}\n', encoding="utf-8")

    watch = session_watch.MacSessionWatch(sessions, lambda _sid: None)
    watch._known_dirs = {hot_sid}
    watch._last_cold_event_at = float("-inf")
    assert watch._sweep_timeout() == session_watch.MAC_SWEEP_IDLE_S

    # Hot-session events advance _last_event_at, NOT _last_cold_event_at.
    watch._last_event_at = time.monotonic()
    watch._dispatch_session_event(hot_sid, "transcript", watch._note_write)
    assert watch._sweep_timeout() == session_watch.MAC_SWEEP_IDLE_S

    # A root directory creation DOES accelerate the cold sweep cadence to MAC_SWEEP_ACTIVE_S.
    new_sid = "222222222222"
    (sessions / new_sid).mkdir()
    watch._reconcile_root_dirs({hot_sid, new_sid})
    assert watch._sweep_timeout() == session_watch.MAC_SWEEP_ACTIVE_S


@pytest.mark.skipif(sys.platform != "darwin", reason="MacSessionWatch is macOS-only")
def test_mac_session_watch_skips_aux_stats_tiers_dormant_and_catches_recent_and_ctime_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sessions = tmp_path / "sessions"
    sessions.mkdir()

    hot_sid = "000000000001"
    recent_cold = "000000000002"
    dormant_cold = "000000000003"
    archived_cold = "000000000004"

    for sid in (hot_sid, recent_cold, dormant_cold, archived_cold):
        (sessions / sid).mkdir()

    (sessions / hot_sid / "transcript.jsonl").write_text('{"id":"h"}\n', encoding="utf-8")
    (sessions / recent_cold / "transcript.jsonl").write_text('{"id":"r"}\n', encoding="utf-8")
    (sessions / dormant_cold / "transcript.jsonl").write_text('{"id":"d"}\n', encoding="utf-8")
    (sessions / archived_cold / "transcript.jsonl.zst").write_bytes(b"zst-bytes")

    # Age dormant_cold (> 48 h old) on both transcript and dir; keep recent_cold fresh (< 1 h).
    old_ts = time.time() - 48.0 * 3600.0
    os.utime(sessions / dormant_cold / "transcript.jsonl", (old_ts, old_ts))
    os.utime(sessions / dormant_cold, (old_ts, old_ts))
    recent_ts = time.time() - 60.0
    os.utime(sessions / recent_cold / "transcript.jsonl", (recent_ts, recent_ts))
    os.utime(sessions / recent_cold, (recent_ts, recent_ts))
    os.utime(sessions / archived_cold, (old_ts, old_ts))

    seen: list[str] = []
    watch = session_watch.MacSessionWatch(
        sessions, seen.append, max_hot_sessions=1, sweep_interval_s=30.0
    )
    # Seed state manually (no background thread) so every sweep is deterministic.
    watch._known_dirs = {hot_sid, recent_cold, dormant_cold, archived_cold}
    watch._hot[hot_sid] = session_watch._HotSession(dir_fd=-1, dir_token=0)
    for sid in (recent_cold, dormant_cold, archived_cold):
        dst = os.lstat(sessions / sid)
        watch._cold_dir_stamps[sid] = (int(dst.st_mtime_ns), int(dst.st_ctime_ns), int(dst.st_ino))
        watch._cold_tx_stamps[sid] = session_watch._stat_file_tuple(
            sessions / sid / "transcript.jsonl"
        )
    # Keep _add_hot_session as a lightweight no-op (no real kqueue opened in this unit test).
    monkeypatch.setattr(watch, "_add_hot_session", lambda _sid: True)

    statted: list[Path] = []
    real_stat = os.stat

    def spy_stat(path: Any, *args: Any, **kwargs: Any) -> Any:
        statted.append(Path(path))
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(session_watch.os, "stat", spy_stat)

    # Sweep 1 (quiet): ONLY recent_cold/transcript.jsonl is statted (0 aux stats,
    # 0 stats for dormant_cold, 0 stats for archived_cold).
    watch._shallow_sweep()
    assert seen == []
    assert statted == [sessions / recent_cold / "transcript.jsonl"]

    # Append to recent_cold/transcript.jsonl -> detected immediately on Sweep 2.
    statted.clear()
    with (sessions / recent_cold / "transcript.jsonl").open("a", encoding="utf-8") as fh:
        fh.write('{"id":"r2"}\n')
    watch._shallow_sweep()
    assert seen == [recent_cold]

    # Append to dormant_cold/transcript.jsonl and preserve its old dir mtime/ctime?
    # Note: in-place append to an existing file does NOT change dir mtime/ctime!
    # Sweeps 3 and 4 skip dormant_cold/transcript.jsonl; Sweep 5 (every 5th) detects it!
    seen.clear()
    with (sessions / dormant_cold / "transcript.jsonl").open("a", encoding="utf-8") as fh:
        fh.write('{"id":"d2"}\n')
    # Backdate transcript mtime slightly so size/mtime changed while still dormant.
    os.utime(sessions / dormant_cold / "transcript.jsonl", (old_ts + 5, old_ts + 5))

    statted.clear()
    watch._shallow_sweep()  # sweep #3
    assert dormant_cold not in seen
    assert (sessions / dormant_cold / "transcript.jsonl") not in statted

    statted.clear()
    watch._shallow_sweep()  # sweep #4
    assert dormant_cold not in seen
    assert (sessions / dormant_cold / "transcript.jsonl") not in statted

    statted.clear()
    watch._shallow_sweep()  # sweep #5 -> tiered dormant transcript check runs!
    assert (sessions / dormant_cold / "transcript.jsonl") in statted
    assert dormant_cold in seen

    # Atomic title.json write on archived_cold WITH restored dir mtime (like
    # resume.write_session_title) bumps dir st_ctime_ns and is caught immediately.
    seen.clear()
    time.sleep(0.01)
    resume.write_session_title(
        sessions / archived_cold, "Renamed archived chat", user_set=True, past_names=[]
    )
    watch._shallow_sweep()
    assert archived_cold in seen


# ---------------------------------------------------------------------------
# C. DesktopFeed: batched periodic probes, error isolation, quiet_ticks, idle backoff
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_desktop_feed_batches_due_periodic_probes_into_one_hop_with_error_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    feed = desktop_feed.DesktopFeed(tmp_path)
    feed._take_baseline()
    sub = feed.subscribe()
    try:
        # Warm the initial attention fingerprint once so steady-state tick tests periodic probes.
        await feed._tick()
        while not sub.queue.empty():
            sub.queue.get_nowait()

        # Make all 8 periodic probes due on the next tick.
        feed._catalogue_probed_at = 0.0
        feed._status_probed_at = 0.0
        feed._authoring_probed_at = 0.0
        feed._avatar_probed_at = 0.0
        feed._code_requests_probed_at = 0.0
        feed._asks_probed_at = 0.0
        feed._approvals_probed_at = 0.0
        feed._voice_probed_at = 0.0

        hops: list[str] = []
        real_rb = desktop_feed.run_background

        async def spy_rb(execs: Any, fn: Any, *args: Any, **kwargs: Any) -> Any:
            hops.append(getattr(fn, "__name__", repr(fn)))
            return await real_rb(execs, fn, *args, **kwargs)

        monkeypatch.setattr(desktop_feed, "run_background", spy_rb)
        await feed._tick()
        # Exactly 1 doorbell hop + 1 batched periodic probe hop (instead of 12+ hops!).
        assert hops == ["_poll_doorbells", "_run_periodic_probes"]

        # Error isolation: if _authoring_probe raises inside the batch, sibling probes
        # (e.g. _catalogue_probe) still run and publish their frames in the same tick.
        (tmp_path / "sessions" / PARENT_ID).mkdir(parents=True)
        (tmp_path / "sessions" / PARENT_ID / "transcript.jsonl").write_text("", encoding="utf-8")

        def boom() -> int:
            raise RuntimeError("synthetic authoring failure")

        monkeypatch.setattr(feed, "_authoring_probe", boom)
        feed._catalogue_probed_at = 0.0
        feed._authoring_probed_at = 0.0
        feed._avatar_probed_at = 0.0
        feed._code_requests_probed_at = 0.0
        feed._status_probed_at = time.monotonic() + 30.0
        feed._asks_probed_at = time.monotonic() + 30.0
        feed._approvals_probed_at = time.monotonic() + 30.0
        feed._voice_probed_at = time.monotonic() + 30.0

        hops.clear()
        await feed._tick()
        assert hops == ["_poll_doorbells", "_run_periodic_probes"]

        frames: list[dict[str, Any]] = []
        while not sub.queue.empty():
            item = sub.queue.get_nowait()
            if item is not None:
                frames.append(item)
        assert any(f["type"] == "catalogue" for f in frames), frames
    finally:
        await feed.close()


@pytest.mark.asyncio
async def test_desktop_feed_heartbeat_only_doorbells_do_not_reset_quiet_ticks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = PARENT_ID
    sdir = tmp_path / "sessions" / sid
    sdir.mkdir(parents=True)
    (sdir / "transcript.jsonl").write_text("", encoding="utf-8")

    run_dir = tmp_path / "run" / "mobile"
    run_dir.mkdir(parents=True)
    live_pid = os.getpid()

    def write_record(pid: int, session_id: str, *, busy: bool, hb: float) -> Path:
        rec = SessionRecord(
            pid=pid,
            kind="daemon",
            session_id=session_id,
            conversation_name="test",
            cwd=str(tmp_path),
            model_label="test",
            control_port=12345,
            control_key="k",
            started_at=1.0,
            heartbeat_at=hb,
            busy=busy,
            detached=True,
        )
        p = run_dir / f"{pid}.json"
        _atomic_write_json(p, rec.to_json())
        return p

    now_t = time.time()
    write_record(live_pid, sid, busy=False, hb=now_t - 3.0)

    feed = desktop_feed.DesktopFeed(tmp_path)
    feed._take_baseline()
    sub = feed.subscribe()
    try:
        # Gate periodic probes shut so we isolate the run/mobile doorbell path.
        future = time.monotonic() + 30.0
        for attr in (
            "_catalogue_probed_at",
            "_status_probed_at",
            "_authoring_probed_at",
            "_avatar_probed_at",
            "_code_requests_probed_at",
            "_asks_probed_at",
            "_approvals_probed_at",
            "_voice_probed_at",
        ):
            setattr(feed, attr, future)
        feed._revision_probed_at = future

        # First tick settles initial fingerprint baseline.
        await feed._tick()

        # 1. Pure heartbeat rewrite on the displayed PID -> _tick_had_change stays False!
        feed._tick_had_change = False
        time.sleep(0.01)
        write_record(live_pid, sid, busy=False, hb=now_t - 2.0)
        await feed._tick()
        assert feed._tick_had_change is False

        # 2. Pure heartbeat/write from a hidden subagent PID in run/mobile ->
        #    needs_probe runs but emits zero frames -> _tick_had_change stays False!
        subagent_sid = CHILD_A
        sub_dir = tmp_path / "sessions" / subagent_sid
        sub_dir.mkdir(parents=True)
        (sub_dir / "origin.json").write_text(json.dumps({"origin": "subagent"}), encoding="utf-8")
        feed._tick_had_change = False
        feed._unattributed_probed_at = 0.0
        time.sleep(0.01)
        write_record(live_pid + 99999, subagent_sid, busy=True, hb=now_t - 1.0)
        await feed._tick()
        assert feed._tick_had_change is False

        # 3. Genuine status transition (busy=False -> busy=True) DOES flip _tick_had_change=True!
        feed._tick_had_change = False
        time.sleep(0.01)
        write_record(live_pid, sid, busy=True, hb=time.time())
        await feed._tick()
        assert feed._tick_had_change is True
        assert not sub.queue.empty()
    finally:
        await feed.close()


@pytest.mark.asyncio
async def test_desktop_feed_unfocused_presence_relaxes_non_urgent_probes_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    feed = desktop_feed.DesktopFeed(tmp_path)
    feed._take_baseline()
    try:
        # 1. Empty presence claims (default / unit tests): 1 s cadence.
        assert feed._non_urgent_probe_interval_s() == desktop_feed.CATALOGUE_PROBE_INTERVAL_S

        # 2. Active claim with focused window: 1 s cadence.
        feed.presence.update(
            "sub-1",
            can_notify=True,
            can_notify_kinds=["complete"],
            window={"exists": True, "focused": True, "visible": True, "minimized": False},
        )
        assert feed._non_urgent_probe_interval_s() == desktop_feed.CATALOGUE_PROBE_INTERVAL_S

        # 3. Unfocused window: non-urgent probes relax to UNFOCUSED_PROBE_INTERVAL_S.
        feed.presence.update(
            "sub-1",
            can_notify=True,
            can_notify_kinds=["complete"],
            window={"exists": True, "focused": False, "visible": True, "minimized": False},
        )
        assert feed._non_urgent_probe_interval_s() == desktop_feed.UNFOCUSED_PROBE_INTERVAL_S

        # Verify on _tick(): 2.0 s elapsed runs urgent probes (catalogue, status,
        # asks, approvals) while skipping non-urgent probes (authoring, avatar,
        # code_requests, voice).
        ran: list[str] = []
        monkeypatch.setattr(feed, "_catalogue_probe", lambda: ran.append("catalogue") or (1, ()))
        monkeypatch.setattr(
            feed,
            "_probe_status_bundle",
            lambda: ran.append("status") or ({}, {}, {}, {}, {}, {}, None),
        )
        monkeypatch.setattr(feed, "_authoring_probe", lambda: ran.append("authoring") or 1)
        monkeypatch.setattr(feed, "_avatar_probe", lambda: ran.append("avatar") or {})
        monkeypatch.setattr(feed, "_code_requests_probe", lambda: ran.append("code_requests") or {})
        monkeypatch.setattr(feed, "_asks_probe", lambda: ran.append("asks") or 0)
        monkeypatch.setattr(
            feed, "_approval_snapshot", lambda: ran.append("approvals") or ((), False, 0.0)
        )
        monkeypatch.setattr(feed, "_crossing_hint_snapshot", lambda: (None, []))
        monkeypatch.setattr(
            desktop_feed.voice_slot, "slot_token", lambda _root: ran.append("voice") or None
        )

        two_s_ago = time.monotonic() - 2.0
        feed._revision_probed_at = time.monotonic() + 30.0
        for attr in (
            "_catalogue_probed_at",
            "_status_probed_at",
            "_authoring_probed_at",
            "_avatar_probed_at",
            "_code_requests_probed_at",
            "_asks_probed_at",
            "_approvals_probed_at",
            "_voice_probed_at",
        ):
            setattr(feed, attr, two_s_ago)

        await feed._tick()
        assert set(ran) == {"catalogue", "status", "asks", "approvals"}

        # Once unfocused backoff elapses (>= UNFOCUSED_PROBE_INTERVAL_S), non-urgent probes run!
        ran.clear()
        six_s_ago = time.monotonic() - (desktop_feed.UNFOCUSED_PROBE_INTERVAL_S + 1.0)
        for attr in (
            "_authoring_probed_at",
            "_avatar_probed_at",
            "_code_requests_probed_at",
            "_voice_probed_at",
        ):
            setattr(feed, attr, six_s_ago)
        await feed._tick()
        assert set(ran) == {"authoring", "avatar", "code_requests", "voice"}
    finally:
        await feed.close()


@pytest.mark.asyncio
async def test_desktop_feed_poll_loop_relaxes_to_idle_interval_during_heartbeats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = PARENT_ID
    sdir = tmp_path / "sessions" / sid
    sdir.mkdir(parents=True)
    (sdir / "transcript.jsonl").write_text("", encoding="utf-8")

    run_dir = tmp_path / "run" / "mobile"
    run_dir.mkdir(parents=True)
    live_pid = os.getpid()

    def write_hb(hb: float) -> None:
        rec = SessionRecord(
            pid=live_pid,
            kind="daemon",
            session_id=sid,
            conversation_name="test",
            cwd=str(tmp_path),
            model_label="test",
            control_port=12345,
            control_key="k",
            started_at=1.0,
            heartbeat_at=hb,
            busy=False,
            detached=True,
        )
        _atomic_write_json(run_dir / f"{live_pid}.json", rec.to_json())

    base = time.time() - 10.0
    write_hb(base)

    feed = desktop_feed.DesktopFeed(tmp_path)
    sub = desktop_feed.FeedSubscription(id="sub-idle", baseline_completion_sequence=0)
    feed.subscribers[sub.id] = sub
    sleeps: list[float] = []
    tick_num = 0
    real_sleep = asyncio.sleep

    async def fake_sleep(interval: float) -> None:
        nonlocal tick_num
        sleeps.append(interval)
        if len(sleeps) >= desktop_feed._IDLE_BACKOFF_QUIET_TICKS + 3:
            feed.subscribers.clear()
            return
        # Gate periodic probes shut and rewrite heartbeat before each tick.
        future = time.monotonic() + 30.0
        for attr in (
            "_catalogue_probed_at",
            "_status_probed_at",
            "_authoring_probed_at",
            "_avatar_probed_at",
            "_code_requests_probed_at",
            "_asks_probed_at",
            "_approvals_probed_at",
            "_voice_probed_at",
            "_revision_probed_at",
        ):
            setattr(feed, attr, future)
        tick_num += 1
        write_hb(base + tick_num * 0.5)
        await real_sleep(0)

    monkeypatch.setattr(desktop_feed.asyncio, "sleep", fake_sleep)
    try:
        await feed._poll_loop()
    finally:
        await feed.close()

    assert sleeps[0] == desktop_feed.DOORBELL_INTERVAL_S
    assert sleeps[-1] == desktop_feed.IDLE_DOORBELL_INTERVAL_S


def test_indexer_wake_preserves_and_indexes_deferred_title_only_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR #2: wake() must merge _deferred_dirty into batch before clearing it."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    library_indexer.reset_for_tests()

    target_file = tmp_path / "doc.txt"
    target_file.write_text("hello", encoding="utf-8")
    session_dir = tmp_path / "sessions" / PARENT_ID
    _write_transcript(session_dir, target_file, row_id="r1")
    resume.write_session_title(session_dir, "Initial Title", user_set=True, past_names=[])

    assert library_indexer.rebuild_now(tmp_path) == 1
    idx = library_indexer.LibraryIndexer(tmp_path, rescan_cooldown_s=60.0)
    idx._start_observer = lambda: None  # type: ignore[method-assign]
    idx._rest = lambda _spent: None  # type: ignore[method-assign]
    idx.start()
    try:
        # First dirty mark scans immediately and primes _last_scanned_at[PARENT_ID].
        idx._mark_dirty(PARENT_ID)
        deadline = time.monotonic() + 5.0
        while PARENT_ID not in idx._last_scanned_at and time.monotonic() < deadline:
            time.sleep(0.01)
        assert PARENT_ID in idx._last_scanned_at

        # Rename title.json ONLY (transcript.jsonl unchanged) within the 60 s cooldown
        # so PARENT_ID lands in _deferred_dirty.
        resume.write_session_title(
            session_dir, "Renamed After Cooldown", user_set=True, past_names=["Initial Title"]
        )
        idx._mark_dirty(PARENT_ID)
        deadline = time.monotonic() + 5.0
        while PARENT_ID not in idx._deferred_dirty and time.monotonic() < deadline:
            time.sleep(0.01)
        assert PARENT_ID in idx._deferred_dirty

        # wake() must preserve _deferred_dirty in the batch rather than dropping it.
        idx.wake()
        deadline = time.monotonic() + 5.0
        found_title = ""
        while time.monotonic() < deadline:
            row = idx.store.session(PARENT_ID)
            if row and row.get("title") == "Renamed After Cooldown":
                found_title = str(row["title"])
                break
            time.sleep(0.02)
        assert found_title == "Renamed After Cooldown"
    finally:
        idx.stop()
        library_indexer.reset_for_tests()


@pytest.mark.asyncio
async def test_desktop_feed_step5_catalogue_flush_does_not_reprobe_after_slow_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MINOR #1: step 5 flushes _catalogue_invalidated without re-running _catalogue_probe."""
    feed = desktop_feed.DesktopFeed(tmp_path)
    sub = desktop_feed.FeedSubscription(id="sub-cat", baseline_completion_sequence=0)
    feed.subscribers[sub.id] = sub
    try:
        clock = [100.0]
        monkeypatch.setattr(desktop_feed.time, "monotonic", lambda: clock[0])
        cat_calls = 0

        def slow_catalogue_probe() -> tuple[int, tuple[str, ...]]:
            nonlocal cat_calls
            cat_calls += 1
            # Simulate a batched worker hop that lasted >= CATALOGUE_PROBE_INTERVAL_S.
            clock[0] += desktop_feed.CATALOGUE_PROBE_INTERVAL_S + 0.5
            return (1, ())

        monkeypatch.setattr(feed, "_catalogue_probe", slow_catalogue_probe)
        monkeypatch.setattr(feed, "_probe_status_bundle", lambda: ({}, {}, {}, {}, {}, {}, None))
        monkeypatch.setattr(feed, "_authoring_probe", lambda: 1)
        monkeypatch.setattr(feed, "_avatar_probe", lambda: {})
        monkeypatch.setattr(feed, "_code_requests_probe", lambda: {})
        monkeypatch.setattr(feed, "_asks_probe", lambda: 0)
        monkeypatch.setattr(feed, "_approval_snapshot", lambda: ((), False, 0.0))
        monkeypatch.setattr(feed, "_crossing_hint_snapshot", lambda: (None, []))
        monkeypatch.setattr(desktop_feed.voice_slot, "slot_token", lambda _root: None)

        # Force status probe step 4 to mark _catalogue_invalidated so step 5 flushes it.
        async def status_marks_catalogue(*_a: Any, **_k: Any) -> None:
            feed._catalogue_invalidated = True

        monkeypatch.setattr(feed, "_maybe_probe_status", status_marks_catalogue)
        feed._catalogue_token = 1
        feed._catalogue_probed_at = 0.0
        feed._revision_probed_at = 999.0

        await feed._tick()
        # Step 3 ran _catalogue_probe once in the batched hop; step 5 flushed the
        # status-induced invalidation WITHOUT re-running _catalogue_probe.
        assert cat_calls == 1
        assert feed._catalogue_revision == 1
    finally:
        await feed.close()
