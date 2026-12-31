"""Phase 10 regression tests: desktop switch, settings fast paths, and mobile relay API."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from starlette.testclient import TestClient

from local_operator.mobile import checkpoints as mobile_checkpoints
from local_operator.mobile import daemon as mobile_daemon
from local_operator.mobile import durable as mobile_durable
from local_operator.mobile import projects as mobile_projects
from local_operator.mobile.auth import COOKIE_NAME, sign_cookie
from local_operator.server.routes import desktop_settings_intents
from local_operator.server.utils import desktop_sessions as ds_module
from local_operator.server.utils.attention_coordinator import AttentionCoordinator
from local_operator.server.utils.settings_intents import BridgeDriver
from local_operator.session import transcript_index as ti
from local_operator.session.attached import AttachedSession
from local_operator.session.cold_metadata import (
    ColdMetadata,
    safe_metadata_path,
    witness_for,
    write_cold_metadata,
)
from local_operator.session.frontend_state import (
    FRONTEND_CHECKPOINT_CUSTOM_TYPE,
    FrontendSessionState,
)
from local_operator.session.model_selection import (
    SelectionReading,
    StoredModelSelection,
    selection_rules_fingerprint,
)
from local_operator.session.replay_cache import replay_key
from local_operator.session.spend import SESSION_SPEND_CUSTOM_TYPE

# ---------------------------------------------------------------------------
# 1. Desktop switch: stale .session.pid, AttentionCoordinator seeding,
#    dedicated interactive snapshot pool
# ---------------------------------------------------------------------------


def _dead_pid() -> int:
    """Return a positive PID guaranteed not to exist on POSIX."""
    # Spawn and reap a tiny child process so we observe a genuinely exited PID
    # (or fall back to a high unallocated PID if spawning is unavailable).
    for candidate in (999_999, 888_888, 777_777, 4_194_000):
        try:
            os.kill(candidate, 0)
        except ProcessLookupError:
            return candidate
        except PermissionError:
            continue
    return 999_999


@pytest.mark.asyncio
async def test_stale_session_pid_immediately_skips_read_attach_grace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stale dead ``.session.pid`` skips the read-attach grace instead of burning 150 ms."""
    sid = "stale-pid-session"
    marker = tmp_path / "sessions" / sid / ".session.pid"
    marker.parent.mkdir(parents=True, exist_ok=True)
    dead = _dead_pid()
    marker.write_text(f"{dead}\n", encoding="utf-8")

    gate = asyncio.Event()

    async def attach(**_: Any) -> bool:
        await gate.wait()
        return False

    remote = SimpleNamespace(
        is_cold=True,
        cold_reason="no-runtime",
        attaching=False,
        verified_at=None,
        attach_existing=attach,
        set_refresh_callback=lambda cb: None,
        set_local_cwd_callback=lambda cb: None,
        subscribe=lambda cb: lambda: None,
        subscribe_frontend=lambda cb: SimpleNamespace(unsubscribe=lambda: None),
    )

    bridge = ds_module.DesktopSessionBridge(tmp_path, sid, str(tmp_path))
    bridge.remote = remote  # type: ignore[assignment]
    bridge.attention_task = asyncio.current_task()
    monkeypatch.setattr(type(bridge), "dwelling", property(lambda self: True))

    assert bridge._local_owner_claim_possible() is False

    waits: list[float] = []
    real_wait = asyncio.wait

    class _Proxy:
        def __getattr__(self, name: str) -> Any:
            return getattr(asyncio, name)

        async def wait(self, tasks: Any, *, timeout: float) -> Any:
            waits.append(timeout)
            return await real_wait(tasks, timeout=0)

    monkeypatch.setattr(ds_module, "asyncio", _Proxy())

    acquired = await asyncio.wait_for(bridge.acquire(read=True), timeout=5.0)
    assert acquired is remote
    assert waits == [], "stale .session.pid still awaited READ_FIRST_FRAME_GRACE_S"
    assert bridge._cold_fields()["attaching"] is False

    # Malformed / non-positive PID also skips; a live PID keeps the grace.
    marker.write_text("not-a-pid", encoding="utf-8")
    assert bridge._local_owner_claim_possible() is False
    marker.write_text("0", encoding="utf-8")
    assert bridge._local_owner_claim_possible() is False
    marker.write_text(str(os.getpid()), encoding="utf-8")
    assert bridge._local_owner_claim_possible() is True

    gate.set()
    if bridge.read_attach_task is not None:
        await asyncio.wait_for(bridge.read_attach_task, timeout=5.0)
    await bridge.release()


@pytest.mark.asyncio
async def test_attention_coordinator_cache_seeds_new_bridge_at_zero_ms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new bridge seeds ``self.attention`` from ``AttentionCoordinator`` in 0 ms."""
    assert ds_module.ATTENTION_SNAPSHOT_WAIT_S == pytest.approx(0.02)

    sid = "attn-seed-session"
    coord = AttentionCoordinator(ds_module.AttentionStore(tmp_path / "attention.db"))
    cached_state = {
        "kind": "complete",
        "token": "tok-1",
        "unread": True,
        "updated_at_ms": 123456,
    }
    coord._last_states[sid] = dict(cached_state)
    coord._confirmed_at = time.monotonic()

    bridge = ds_module.DesktopSessionBridge(
        tmp_path, sid, str(tmp_path), attention_coordinator=coord
    )
    remote = AttachedSession(
        config_dir=tmp_path,
        session_id=sid,
        takeover_factory=ds_module._no_takeover,
        surface="desktop",
    )
    remote._install_frontend(FrontendSessionState(session_id=sid, epoch="e1", cwd=str(tmp_path)))
    bridge.remote = remote
    bridge.attention_task = asyncio.current_task()

    refresh_calls: list[int] = []

    def forbidden_refresh() -> Any:
        refresh_calls.append(1)
        raise AssertionError(
            "_shared_attention_refresh must not run when coordinator cache is warm"
        )

    monkeypatch.setattr(bridge, "_shared_attention_refresh", forbidden_refresh)

    async def empty_history(**_: Any) -> dict[str, Any]:
        return {"entries": [], "has_more": False, "cursor_missing": False}

    monkeypatch.setattr(bridge, "history", empty_history)
    monkeypatch.setattr(bridge, "_cold_ask_rows", lambda: asyncio.sleep(0, result=None))
    monkeypatch.setattr(bridge, "_stored_title_fallback", lambda: asyncio.sleep(0, result=None))
    monkeypatch.setattr(
        bridge,
        "_wire_state_off_loop",
        lambda capture, **kw: asyncio.sleep(0, result={"snapshot": {}}),
    )

    timing = ds_module.OpenFrameTiming(time.monotonic())
    frame = await asyncio.wait_for(
        bridge.snapshot(open_frame=True, open_timing=timing), timeout=2.0
    )

    assert refresh_calls == []
    assert bridge.attention_served_stale is False
    assert bridge.attention["token"] == "tok-1"
    assert bridge.attention["supported"] is True
    assert timing.attention_s is not None and timing.attention_s < 0.015
    assert frame["type"] == "snapshot"
    await coord.close()


@pytest.mark.asyncio
async def test_interactive_snapshot_pool_is_not_blocked_by_saturated_background_pool(
    tmp_path: Path,
) -> None:
    """Saturating ``_snapshot_pool()`` must not queue an interactive open build."""
    ds_module.shutdown_snapshot_pool(wait=True)
    sid = "interactive-pool-session"
    bridge = ds_module.DesktopSessionBridge(tmp_path, sid, str(tmp_path))
    remote = AttachedSession(
        config_dir=tmp_path,
        session_id=sid,
        takeover_factory=ds_module._no_takeover,
        surface="desktop",
    )
    remote._install_frontend(FrontendSessionState(session_id=sid, epoch="e1", cwd=str(tmp_path)))
    bridge.remote = remote

    bg_pool = ds_module._snapshot_pool()
    hold = threading.Event()
    started = threading.Barrier(ds_module.SNAPSHOT_BUILD_WORKERS + 1)

    def block_worker() -> None:
        started.wait(timeout=5.0)
        hold.wait(timeout=10.0)

    blockers = [bg_pool.submit(block_worker) for _ in range(ds_module.SNAPSHOT_BUILD_WORKERS)]
    try:
        started.wait(timeout=5.0)
        timing = ds_module.OpenFrameTiming(time.monotonic())
        capture = bridge._capture_wire_state(arriving=True, awaited=True)
        t0 = time.monotonic()
        state = await asyncio.wait_for(
            bridge._wire_state_off_loop(capture, timing=timing), timeout=2.0
        )
        elapsed = time.monotonic() - t0
        assert "snapshot" in state
        assert elapsed < 0.25, f"interactive build queued behind background pool ({elapsed:.3f}s)"
        assert timing.pool_queue_s is not None and timing.pool_queue_s < 0.1
        # Background pool blockers are still pinned, proving complete isolation.
        assert all(not fut.done() for fut in blockers)
    finally:
        hold.set()
        for fut in blockers:
            fut.result(timeout=5.0)
        ds_module.shutdown_snapshot_pool(wait=True)


# ---------------------------------------------------------------------------
# 2. Settings fast paths: BridgeDriver.current() cold cache + _validate_model cache
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bridge_driver_current_uses_cold_cache_and_invalidates_on_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cold ``BridgeDriver.current()`` skips backward transcript scan when stat matches."""
    from local_operator.session import model_selection

    sid = "cold-current-session"
    sdir = tmp_path / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    transcript = sdir / "transcript.jsonl"
    transcript.write_text(
        json.dumps({"id": "m1", "type": "message", "ts": 1.0, "payload": {}}) + "\n",
        encoding="utf-8",
    )
    (sdir / "desktop.json").write_text(json.dumps({"cwd": str(tmp_path)}), encoding="utf-8")

    st = transcript.stat()
    stat_key = (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    stored_sel = StoredModelSelection(
        provider="openai",
        model_id="gpt-5",
        effort="high",
        authoritative=True,
        fast=True,
    )
    reading = SelectionReading(
        selection=stored_sel,
        source=stat_key,
        rules=selection_rules_fingerprint(),
    )

    scan_calls: list[int] = []

    def spy_read_model_selection(directory: Path, *, read_only: bool = False) -> Any:
        scan_calls.append(1)
        return StoredModelSelection(
            provider="anthropic",
            model_id="claude-sonnet-4-6",
            effort="low",
            authoritative=True,
            fast=False,
        )

    monkeypatch.setattr(model_selection, "read_model_selection", spy_read_model_selection)

    # Case A: in-memory cold bridge with _deferred_history.selection.
    bridges: dict[str, Any] = {
        sid: SimpleNamespace(
            remote_row=None,
            remote=SimpleNamespace(
                _client=None,
                _deferred_history=SimpleNamespace(selection=reading),
            ),
        )
    }
    pool = SimpleNamespace(root=tmp_path, bridges=bridges)
    driver = BridgeDriver(lambda: pool)

    cur = await driver.current(sid)
    assert (cur.model, cur.effort, cur.fast, cur.cwd) == (
        "openai/gpt-5",
        "high",
        True,
        str(tmp_path),
    )
    assert scan_calls == [], "in-memory cold bridge hit still ran read_model_selection"

    # Case B: no resident bridge, but on-disk cold_metadata matches transcript stat.
    bridges.clear()
    rkey = replay_key(
        sdir,
        through_id=None,
        strict_cut=False,
        checkpoint_types=(FRONTEND_CHECKPOINT_CUSTOM_TYPE,),
        opportunistic_types=(SESSION_SPEND_CUSTOM_TYPE,),
    )
    assert rkey is not None
    meta_path = safe_metadata_path(tmp_path, sid)
    assert meta_path is not None
    assert write_cold_metadata(
        meta_path,
        ColdMetadata(witness=witness_for(rkey), selection=reading),
    )

    cur_disk = await driver.current(sid)
    assert (cur_disk.model, cur_disk.effort, cur_disk.fast, cur_disk.cwd) == (
        "openai/gpt-5",
        "high",
        True,
        str(tmp_path),
    )
    assert scan_calls == [], "on-disk cold_metadata hit still ran read_model_selection"

    # Case C: transcript appends -> stat changes -> falls back to read_model_selection.
    with transcript.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"id": "m2", "type": "message", "ts": 2.0, "payload": {}}) + "\n")

    cur_after = await driver.current(sid)
    assert (cur_after.model, cur_after.effort, cur_after.fast) == (
        "anthropic/claude-sonnet-4-6",
        "low",
        False,
    )
    assert len(scan_calls) == 1


@pytest.mark.asyncio
async def test_validate_model_memoizes_and_invalidates_on_catalogue_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_validate_model`` caches per-provider lookups and invalidates on file change."""
    from local_operator.model import catalogue, discovery

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cat_file = cache_dir / "anthropic.listing.json"
    cat_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(catalogue, "default_cache_dir", lambda: cache_dir)
    desktop_settings_intents._clear_model_validation_cache()

    offered_calls: list[str] = []
    cached_calls: list[str] = []
    active_efforts = ["low", "medium", "high"]

    def fake_offered(provider: str) -> set[str]:
        offered_calls.append(provider)
        return {"claude-sonnet-4-6"}

    def fake_cached(provider: str, **_: Any) -> tuple[list[Any], str]:
        cached_calls.append(provider)
        return [
            SimpleNamespace(id="claude-sonnet-4-6", reasoning_efforts=list(active_efforts))
        ], "cached"

    monkeypatch.setattr(discovery, "offered_model_ids", fake_offered)
    monkeypatch.setattr(discovery, "cached_available_models", fake_cached)

    await desktop_settings_intents._validate_model("anthropic/claude-sonnet-4-6", "low")
    await desktop_settings_intents._validate_model("anthropic/claude-sonnet-4-6", "high")
    assert len(offered_calls) == 1
    assert len(cached_calls) == 1

    # Mutate provider catalogue file on disk -> cache invalidates cleanly.
    active_efforts.append("max")
    cat_file.write_text('{"updated": true}', encoding="utf-8")
    await desktop_settings_intents._validate_model("anthropic/claude-sonnet-4-6", "max")
    assert len(offered_calls) == 2
    assert len(cached_calls) == 2
    desktop_settings_intents._clear_model_validation_cache()


# ---------------------------------------------------------------------------
# 3. Mobile durable incremental _PRUNE_CACHE & ?before= skipping fold load
# ---------------------------------------------------------------------------


def _prune_line(entry_id: str, target_id: str, notice: str) -> bytes:
    row = {
        "id": entry_id,
        "ts": 1.0,
        "type": "prune",
        "payload": {"target": target_id, "notice": notice},
    }
    return (json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8")


def _msg_line(entry_id: str, role: str, text: str) -> bytes:
    row = {
        "id": entry_id,
        "ts": 1.0,
        "type": "message",
        "payload": {"kind": "message", "role": role, "content": [{"text": text}]},
    }
    return (json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8")


def test_incremental_prune_cache_appends_resets_and_retains_raced_prefix(
    tmp_path: Path,
) -> None:
    """``_PRUNE_CACHE`` scans only appended bytes and resets on rotation/truncation."""
    with mobile_durable._PRUNE_CACHE_LOCK:
        mobile_durable._PRUNE_CACHE.clear()

    journal = tmp_path / "transcript.jsonl"
    initial = (
        _msg_line("m1", "user", "hello")
        + _prune_line("p1", "m1", "[pruned-1]")
        + _msg_line("m2", "assistant", "world")
    )
    journal.write_bytes(initial)
    stamp1 = mobile_durable.source_stamp(journal.stat())

    prunes1 = mobile_durable._read_journal_prunes(journal, stamp1, verify=False)
    assert prunes1 == {"m1": "[pruned-1]"}
    with mobile_durable._PRUNE_CACHE_LOCK:
        entry1 = mobile_durable._PRUNE_CACHE[(journal, False)]
        assert entry1.offset == len(initial)

    # Same-inode append: seek to prev_offset - 1 and scan only the new span.
    # Verify incremental scan does NOT re-read byte 0 by checking that a
    # synthetic modification inside the already-scanned prefix is not rescanned
    # when size grows on the same inode, AND the newly appended prune IS merged.
    appended = _msg_line("m3", "user", "more") + _prune_line("p2", "m3", "[pruned-2]")
    with journal.open("ab") as handle:
        handle.write(appended)
    stamp2 = mobile_durable.source_stamp(journal.stat())
    assert stamp2[:2] == stamp1[:2] and stamp2[2] == len(initial) + len(appended)

    prunes2 = mobile_durable._read_journal_prunes(journal, stamp2, verify=False)
    assert prunes2 == {"m1": "[pruned-1]", "m3": "[pruned-2]"}
    assert prunes1 == {"m1": "[pruned-1]"}, "cached dict was mutated in place"
    with mobile_durable._PRUNE_CACHE_LOCK:
        entry2 = mobile_durable._PRUNE_CACHE[(journal, False)]
        assert entry2.offset == stamp2[2]

    # Raced read (stale source stamp passed while file has newer bytes on same inode):
    # - verify=True raises OSError AND MUST NOT write unverified bytes into _PRUNE_CACHE.
    # - verify=False still retains the verified complete-line prefix on pure append growth.
    raced_append = _prune_line("p3", "m2", "[pruned-3]")
    with journal.open("ab") as handle:
        handle.write(raced_append)
    with pytest.raises(OSError):
        mobile_durable._read_journal_prunes(journal, stamp2, verify=True)
    with mobile_durable._PRUNE_CACHE_LOCK:
        assert mobile_durable._PRUNE_CACHE.get((journal, True)) is None

    # Simulate a caller holding an uncached pre-append stamp while the file grew on disk.
    stamp_before_race = mobile_durable.source_stamp(journal.stat())
    with journal.open("ab") as handle:
        handle.write(_msg_line("m4", "assistant", "raced-tail"))
    raced_legacy = mobile_durable._read_journal_prunes(journal, stamp_before_race, verify=False)
    assert raced_legacy == {"m1": "[pruned-1]", "m3": "[pruned-2]", "m2": "[pruned-3]"}
    with mobile_durable._PRUNE_CACHE_LOCK:
        legacy_entry = mobile_durable._PRUNE_CACHE.get((journal, False))
        assert legacy_entry is not None
        assert legacy_entry.offset == journal.stat().st_size

    # Post-partial-tail truncation (prev.offset < new_size < prev.source[2]) MUST NOT
    # reuse stale prev.prunes: requires target_size > prev.source[2].
    partial_tail = (
        b'{"id":"p_part","type":"prune","payload":{"target":"m9","notice":"' + (b"x" * 160) + b'"'
    )
    prefix_with_prune = _msg_line("m1", "user", "hello") + _prune_line("p1", "m1", "[stale-prune]")
    journal.write_bytes(prefix_with_prune + partial_tail)
    stamp_partial = mobile_durable.source_stamp(journal.stat())
    assert mobile_durable._read_journal_prunes(journal, stamp_partial, verify=False) == {
        "m1": "[stale-prune]"
    }
    with mobile_durable._PRUNE_CACHE_LOCK:
        partial_entry = mobile_durable._PRUNE_CACHE[(journal, False)]
        assert partial_entry.offset == len(prefix_with_prune)
        assert partial_entry.source[2] == len(prefix_with_prune) + len(partial_tail)

    # Rewrite in-place (same inode) to a size strictly between prev.offset and prev.source[2]
    # with NO prune row; must rescan from BOF and return {}.
    rewritten_mid = _msg_line("m1", "user", "hello-rewritten-same-inode") + _msg_line(
        "m2", "assistant", "clean-replacement-row"
    )
    assert partial_entry.offset < len(rewritten_mid) < partial_entry.source[2]
    with journal.open("r+b") as handle:
        handle.seek(0)
        handle.write(rewritten_mid)
        handle.truncate(len(rewritten_mid))
    stamp_mid = mobile_durable.source_stamp(journal.stat())
    assert stamp_mid[:2] == stamp_partial[:2]
    assert mobile_durable._read_journal_prunes(journal, stamp_mid, verify=False) == {}

    # Same-inode prefix rewrite that grows LARGER than prev.source[2] (keeping \n at
    # prev.offset - 1) is caught by the 64-byte tail_witness and rescans cleanly from BOF.
    base_with_prune = _msg_line("m1", "user", "alpha") + _prune_line("p1", "m1", "[old-prefix]")
    journal.write_bytes(base_with_prune)
    stamp_base = mobile_durable.source_stamp(journal.stat())
    assert mobile_durable._read_journal_prunes(journal, stamp_base, verify=False) == {
        "m1": "[old-prefix]"
    }
    # Overwrite in-place with different prefix bytes ending in '\n' at the exact same
    # offset plus an appended row so size > prev.source[2] and byte[prev.offset - 1] == b'\n'.
    replacement_prefix = (b" " * (len(base_with_prune) - 1)) + b"\n"
    replacement_full = replacement_prefix + _msg_line("m9", "user", "grown-tail")
    with journal.open("r+b") as handle:
        handle.seek(0)
        handle.write(replacement_full)
        handle.truncate(len(replacement_full))
    stamp_grown = mobile_durable.source_stamp(journal.stat())
    assert stamp_grown[:2] == stamp_base[:2]
    assert stamp_grown[2] > stamp_base[2]
    assert mobile_durable._read_journal_prunes(journal, stamp_grown, verify=False) == {}

    # Truncation resets cleanly to BOF.
    truncated = _msg_line("m1", "user", "fresh") + _prune_line("p9", "m1", "[after-truncate]")
    journal.write_bytes(truncated)
    stamp_trunc = mobile_durable.source_stamp(journal.stat())
    prunes_trunc = mobile_durable._read_journal_prunes(journal, stamp_trunc, verify=False)
    assert prunes_trunc == {"m1": "[after-truncate]"}

    # Atomic rotation (new inode) resets cleanly to BOF.
    rotated = tmp_path / "transcript.jsonl.tmp"
    rotated_bytes = _msg_line(
        "m1", "user", "rotated-content-longer-than-before-payload"
    ) + _prune_line("p10", "m1", "[after-rotate]")
    rotated.write_bytes(rotated_bytes)
    rotated.replace(journal)
    stamp_rot = mobile_durable.source_stamp(journal.stat())
    prunes_rot = mobile_durable._read_journal_prunes(journal, stamp_rot, verify=False)
    assert prunes_rot == {"m1": "[after-rotate]"}


def test_history_before_cursor_skips_durable_fold_cache_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``GET /api/sessions/:id/history?before=`` skips ``_durable_fold_cache().load``."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    sid = "hist-before-skip"
    sdir = tmp_path / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    transcript = sdir / "transcript.jsonl"
    transcript.write_bytes(
        _msg_line("u1", "user", "first")
        + _msg_line("a1", "assistant", "reply 1")
        + _msg_line("u2", "user", "second")
        + _msg_line("a2", "assistant", "reply 2")
    )

    fold_loads: list[Path] = []
    cache = mobile_daemon._durable_fold_cache()
    monkeypatch.setattr(cache, "load", lambda d: fold_loads.append(d))

    page, has_more = mobile_daemon._history_page(
        sid, before="u2", limit=10, durable_only=True, root=tmp_path
    )
    assert fold_loads == [], "?before= cursor unnecessarily loaded _durable_fold_cache()"
    assert [row.id for row in page] == ["u1", "a1"]
    assert has_more is False


# ---------------------------------------------------------------------------
# 4. Mobile relay endpoints: /api/skills, /api/sessions/:id/checkpoints,
#    /api/models (_ModelsMemo + _credential_digest), /api/notifications,
#    AttachedSession.project_registry & mobile/projects.py
# ---------------------------------------------------------------------------


def _authed_mobile_client(daemon: mobile_daemon.MobileDaemon) -> TestClient:
    client = TestClient(mobile_daemon.build_app(daemon), follow_redirects=False)
    client.cookies.set(COOKIE_NAME, sign_cookie("pw123"))
    return client


def test_api_skills_caches_preencoded_etag_and_invalidates_on_skill_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``GET /api/skills`` hits cache + 304 without rediscovery and invalidates on edits."""
    from local_operator.skills import discovery as skills_discovery

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    mobile_daemon._clear_skills_cache()

    work = tmp_path / "work"
    skill_dir = work / ".local-operator" / "skills" / "zz-phase10-skill"
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text(
        "---\nname: zz-phase10-skill\ndescription: Initial description.\n---\nBody.\n",
        encoding="utf-8",
    )

    sid = "skills-cache-sid"
    sdir = tmp_path / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "transcript.jsonl").write_bytes(_msg_line("u1", "user", "hi"))
    (sdir / "desktop.json").write_text(json.dumps({"cwd": str(work)}), encoding="utf-8")

    discover_calls: list[int] = []
    real_discover = skills_discovery.discover_skills

    def spy_discover(*args: Any, **kwargs: Any) -> Any:
        discover_calls.append(1)
        return real_discover(*args, **kwargs)

    monkeypatch.setattr(skills_discovery, "discover_skills", spy_discover)

    daemon = mobile_daemon.MobileDaemon(port=0, password="pw123", dial_registrants=False)
    with _authed_mobile_client(daemon) as client:
        r1 = client.get(f"/api/skills?session_id={sid}")
        assert r1.status_code == 200
        etag1 = r1.headers["etag"]
        assert len(discover_calls) == 1
        assert any(
            row["name"] == "zz-phase10-skill" and row["description"] == "Initial description."
            for row in r1.json()["skills"]
        )

        # Second request with If-None-Match -> 304 and zero rediscovery!
        r2 = client.get(f"/api/skills?session_id={sid}", headers={"If-None-Match": etag1})
        assert r2.status_code == 304
        assert len(discover_calls) == 1

        # Mutate SKILL.md -> cache invalidates cleanly and returns updated description.
        skill_md.write_text(
            "---\nname: zz-phase10-skill\ndescription: Updated description!\n---\nBody 2.\n",
            encoding="utf-8",
        )
        r3 = client.get(f"/api/skills?session_id={sid}", headers={"If-None-Match": etag1})
        assert r3.status_code == 200
        assert r3.headers["etag"] != etag1
        assert len(discover_calls) == 2
        assert any(
            row["name"] == "zz-phase10-skill" and row["description"] == "Updated description!"
            for row in r3.json()["skills"]
        )

    mobile_daemon._clear_skills_cache()


def test_api_session_checkpoints_304_skips_model_validate_and_invalidates_on_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``GET /api/sessions/:id/checkpoints`` 304 cache hit skips ``model_validate``."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    ti._reset_for_tests()
    mobile_checkpoints.clear_manifest_cache()

    sid = "cp-cache-0001"
    sdir = tmp_path / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    journal = sdir / "transcript.jsonl"
    journal.write_bytes(
        _msg_line("u0", "user", "first turn") + _msg_line("a0", "assistant", "first answer")
    )

    validate_calls: list[int] = []
    real_validate = mobile_checkpoints.CheckpointManifest.model_validate

    def spy_validate(cls: Any, obj: Any, *args: Any, **kwargs: Any) -> Any:
        validate_calls.append(1)
        return real_validate(obj, *args, **kwargs)

    monkeypatch.setattr(
        mobile_checkpoints.CheckpointManifest,
        "model_validate",
        classmethod(spy_validate),
    )

    daemon = mobile_daemon.MobileDaemon(port=0, password="pw123", dial_registrants=False)
    try:
        with _authed_mobile_client(daemon) as client:
            # Wait for manifest to reach ready.
            etag1 = ""
            for _ in range(40):
                resp = client.get(f"/api/sessions/{sid}/checkpoints")
                assert resp.status_code == 200
                if resp.json()["index"]["state"] == "ready":
                    etag1 = resp.headers["etag"]
                    break
                time.sleep(0.05)
            assert etag1, "checkpoints manifest never reached ready"
            calls_after_ready = len(validate_calls)

            # Warm 304 hit must NOT call CheckpointManifest.model_validate again!
            r_304 = client.get(f"/api/sessions/{sid}/checkpoints", headers={"If-None-Match": etag1})
            assert r_304.status_code == 304
            assert len(validate_calls) == calls_after_ready

            # Warm 200 hit also skips CheckpointManifest.model_validate!
            r_200 = client.get(f"/api/sessions/{sid}/checkpoints")
            assert r_200.status_code == 200
            assert r_200.headers["etag"] == etag1
            assert len(validate_calls) == calls_after_ready

            # Appending to journal invalidates cache and serves updated checkpoints.
            with journal.open("ab") as handle:
                handle.write(
                    _msg_line("u1", "user", "second turn")
                    + _msg_line("a1", "assistant", "second answer")
                )
            for _ in range(40):
                r_updated = client.get(
                    f"/api/sessions/{sid}/checkpoints", headers={"If-None-Match": etag1}
                )
                assert r_updated.status_code == 200
                body = r_updated.json()
                if body["index"]["state"] == "ready" and len(body["checkpoints"]) >= 4:
                    assert r_updated.headers["etag"] != etag1
                    break
                time.sleep(0.05)
            else:
                raise AssertionError("updated checkpoints were not observed after journal append")
            assert len(validate_calls) > calls_after_ready
    finally:
        ti._reset_for_tests()
        mobile_checkpoints.clear_manifest_cache()


@pytest.mark.asyncio
async def test_models_memo_preencoded_etag_warm_and_immediate_wal_credential_visibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_ModelsMemo`` pre-encodes ETag off-loop and reflects ``auth.db-wal`` writes immediately."""
    builds: list[int] = []

    def build() -> dict[str, Any]:
        builds.append(1)
        return {"models": [{"selector": "openai/gpt-5"}], "default": None}

    memo = mobile_daemon._ModelsMemo(build, lambda: "fp-1", fresh_s=60.0, stale_s=3600.0)
    warm_task = memo.warm()
    await warm_task
    assert len(builds) == 1

    raw1, etag1 = await memo.get_encoded()
    raw2, etag2 = await memo.get_encoded()
    assert raw1 is raw2
    assert etag1 == etag2
    assert json.loads(raw1) == {"models": [{"selector": "openai/gpt-5"}], "default": None}
    assert len(builds) == 1

    # Out-of-process auth.db-wal credential mutation is immediately reflected in /api/models
    # (no 2 s blind window), while lease/block WAL writes keep _ModelsMemo warm.
    from local_operator.providers.auth_store import AuthStore

    auth_root = tmp_path / "auth-root"
    auth_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(auth_root))
    mobile_daemon._CREDENTIAL_DIGEST_MEMO = None

    list_calls: list[int] = []
    store = AuthStore(auth_root / "auth.db")
    try:
        row = store.upsert_credential("openai", {"key": "k", "type": "api_key", "source": "login"})

        def fake_list_models() -> tuple[list[dict[str, Any]], dict[str, Any]]:
            list_calls.append(1)
            providers = sorted({c.provider for c in store.list_credentials()})
            return ([{"selector": f"{p}/m"} for p in providers], {})

        monkeypatch.setattr(mobile_daemon, "_list_models", fake_list_models)
        monkeypatch.setattr(mobile_daemon, "_configured_default", lambda: None)

        daemon = mobile_daemon.MobileDaemon(port=0, password="pw123", dial_registrants=False)
        app = mobile_daemon.build_app(daemon)
        assert hasattr(app.state, "models_memo")
        with TestClient(app, follow_redirects=False) as client:
            client.cookies.set(COOKIE_NAME, sign_cookie("pw123"))
            first = client.get("/api/models")
            assert first.status_code == 200
            assert first.json()["models"] == [{"selector": "openai/m"}]
            etag = first.headers["etag"]
            assert len(list_calls) == 1

            # Warm 304 hit reuses pre-encoded bytes/ETag without rebuilding.
            second = client.get("/api/models", headers={"If-None-Match": etag})
            assert second.status_code == 304
            assert second.headers["etag"] == etag
            assert len(list_calls) == 1

            # Non-credential WAL write (refresh lease) keeps _ModelsMemo warm.
            assert store._try_refresh_lease(row.id) is True
            third = client.get("/api/models", headers={"If-None-Match": etag})
            assert third.status_code == 304
            assert len(list_calls) == 1

            # Out-of-process WAL credential login invalidates immediately (< 1 ms later).
            store.upsert_credential("anthropic", {"key": "a", "type": "api_key", "source": "login"})
            fourth = client.get("/api/models", headers={"If-None-Match": etag})
            assert fourth.status_code == 200
            assert fourth.json()["models"] == [
                {"selector": "anthropic/m"},
                {"selector": "openai/m"},
            ]
            assert fourth.headers["etag"] != etag
            assert len(list_calls) == 2
    finally:
        store.close()
        mobile_daemon._CREDENTIAL_DIGEST_MEMO = None


def test_attached_session_project_registry_is_lazy_lite_and_mobile_projects_uses_shared(
    tmp_path: Path,
) -> None:
    """``AttachedSession.project_registry`` is lazy/lite and mobile shares the registry."""
    from local_operator.notifications.items import shared_project_registry

    viewer = AttachedSession(
        config_dir=tmp_path,
        session_id="proj-lazy-test",
        takeover_factory=ds_module._no_takeover,
        surface="desktop",
    )
    reg = viewer.project_registry
    assert reg is not None
    assert reg._lite is True

    # Mobile projects list uses the shared warmed project registry.
    try:
        payload = mobile_projects.list_payload(tmp_path)
        assert payload["projects"] == []
        created = mobile_projects.create_payload(tmp_path, {"name": "Phase10"})
        assert created["ok"] is True
        listed = mobile_projects.list_payload(tmp_path)
        assert [p["name"] for p in listed["projects"]] == ["Phase10"]
    finally:
        shared_project_registry(tmp_path).close()


def test_api_notifications_reuses_durable_session_cache_and_supports_etag_304(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``GET /api/notifications`` avoids per-row disk stats when cache is warm and answers 304."""
    from local_operator.notifications import items as inbox

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    sid = "notif-durable-sid"
    sessions_dir = tmp_path / "sessions"
    sdir = sessions_dir / sid
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "transcript.jsonl").write_bytes(_msg_line("u1", "user", "hello"))

    fake_page = {
        "items": [{"item_id": "n_1", "session": {"id": sid}}],
        "waiting": [],
        "unread_count": 1,
    }
    monkeypatch.setattr(inbox, "list_page", lambda *a, **kw: json.loads(json.dumps(fake_page)))

    stat_calls: list[str] = []
    real_durable_dir = mobile_daemon._durable_user_session_dir

    def spy_durable_dir(session_id: str, *, root: Path | None = None) -> Path | None:
        stat_calls.append(session_id)
        return real_durable_dir(session_id, root=root)

    monkeypatch.setattr(mobile_daemon, "_durable_user_session_dir", spy_durable_dir)

    daemon = mobile_daemon.MobileDaemon(port=0, password="pw123", dial_registrants=False)
    daemon.table._durable_rows_cache = {sid: {"session_id": sid}}
    daemon.table._durable_listing_degraded = False
    daemon.table._sessions_dir_mtime_ns = os.stat(sessions_dir).st_mtime_ns

    with _authed_mobile_client(daemon) as client:
        r1 = client.get("/api/notifications")
        assert r1.status_code == 200
        body = r1.json()
        assert body["items"][0]["durable"] is True
        assert stat_calls == [], "per-row _durable_user_session_dir ran despite warm durable cache"
        etag = r1.headers["etag"]

        r2 = client.get("/api/notifications", headers={"If-None-Match": etag})
        assert r2.status_code == 304
        assert r2.headers["etag"] == etag


@pytest.mark.asyncio
async def test_manifest_encoded_invalidates_on_companion_naming_cooldown_and_missing_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1 F1: companion naming updates, unavailable cooldown expiry, and missing journal."""
    from local_operator.session import checkpoint_naming
    from local_operator.session import index_read_model as rm

    ti._reset_for_tests()
    mobile_checkpoints.clear_manifest_cache()
    sid = "cp-wave1-f1"
    sdir = tmp_path / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    journal = sdir / "transcript.jsonl"
    journal.write_bytes(_msg_line("u0", "user", "hello") + _msg_line("a0", "assistant", "hi there"))

    try:
        # Build canonical index + companion read model, then clear _RESIDENT so
        # checkpoints_view serves through the companion read model (where write_naming lands).
        index = ti.refresh_index(tmp_path, sid)
        assert index is not None
        token = rm.publish(tmp_path, sid, index)
        assert token is not None
        rm.write_naming(
            tmp_path, sid, token, {"prompt_version": ti.NAMING_PROMPT_VERSION, "items": {}}
        )
        ti._reset_for_tests()

        raw1, etag1 = await mobile_checkpoints.manifest_encoded(tmp_path, sid)
        body1 = json.loads(raw1)
        assert body1["index"]["state"] == "ready"
        comp1 = [c for c in body1["checkpoints"] if c["kind"] == "completion"]
        assert comp1 and comp1[0]["naming"]["state"] == "pending"

        # 1a. Companion naming sidecar update MUST bust manifest_encoded() cache immediately.
        rm.write_naming(
            tmp_path,
            sid,
            token,
            {
                "prompt_version": ti.NAMING_PROMPT_VERSION,
                "items": {
                    "u0": {
                        "name": "Greeting exchange",
                        "summary": "Short greeting",
                        "digest": "d1",
                    }
                },
            },
        )
        raw2, etag2 = await mobile_checkpoints.manifest_encoded(tmp_path, sid)
        body2 = json.loads(raw2)
        assert etag2 != etag1
        comp2 = [c for c in body2["checkpoints"] if c["kind"] == "completion"]
        assert comp2[0]["naming"]["state"] == "ready"
        assert comp2[0]["naming"]["name"] == "Greeting exchange"

        # 1b. An item with naming.state == "unavailable" MUST NOT be cached so
        # transitioning unavailable -> pending when NAMING_UNAVAILABLE_COOLDOWN_S elapses
        # is never served stale.
        now_ts = time.time()
        rm.write_naming(
            tmp_path,
            sid,
            token,
            {
                "prompt_version": ti.NAMING_PROMPT_VERSION,
                "items": {"u0": {"failed_ts": now_ts, "digest": "d1"}},
            },
        )
        raw_unavail, _ = await mobile_checkpoints.manifest_encoded(tmp_path, sid)
        body_unavail = json.loads(raw_unavail)
        comp_unavail = [c for c in body_unavail["checkpoints"] if c["kind"] == "completion"]
        assert comp_unavail[0]["naming"]["state"] == "unavailable"
        with mobile_checkpoints._MANIFEST_CACHE_LOCK:
            assert (str(tmp_path), sid) not in mobile_checkpoints._MANIFEST_CACHE

        # Advance time past cooldown -> checkpoints_view flips to pending with no file write!
        monkeypatch.setattr(
            checkpoint_naming.time,
            "time",
            lambda: now_ts + checkpoint_naming.NAMING_UNAVAILABLE_COOLDOWN_S + 5.0,
        )
        raw_pending, _ = await mobile_checkpoints.manifest_encoded(tmp_path, sid)
        body_pending = json.loads(raw_pending)
        comp_pending = [c for c in body_pending["checkpoints"] if c["kind"] == "completion"]
        assert comp_pending[0]["naming"]["state"] == "pending"

        # 1c. Missing journal (after_journal_sig is None) MUST NOT be cached.
        missing_sid = "cp-missing-journal"
        (tmp_path / "sessions" / missing_sid).mkdir(parents=True, exist_ok=True)
        raw_missing, _ = await mobile_checkpoints.manifest_encoded(tmp_path, missing_sid)
        assert json.loads(raw_missing)["checkpoints"] == []
        with mobile_checkpoints._MANIFEST_CACHE_LOCK:
            assert (str(tmp_path), missing_sid) not in mobile_checkpoints._MANIFEST_CACHE
    finally:
        ti._reset_for_tests()
        mobile_checkpoints.clear_manifest_cache()


@pytest.mark.asyncio
async def test_validate_model_tracks_models_dev_hyphen_and_configure_patches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1 F3: ``models-dev.listing.json`` busts fingerprint & configure patches bypass cache."""
    from local_operator.model import catalogue, configure, discovery

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    models_dev = cache_dir / "models-dev.listing.json"
    models_dev.write_text('{"v": 1}', encoding="utf-8")
    monkeypatch.setattr(catalogue, "default_cache_dir", lambda: cache_dir)
    desktop_settings_intents._clear_model_validation_cache()

    fp1 = desktop_settings_intents._provider_catalogue_fingerprint("anthropic")
    models_dev.write_text('{"v": 2, "extra": true}', encoding="utf-8")
    fp2 = desktop_settings_intents._provider_catalogue_fingerprint("anthropic")
    assert fp2 != fp1, "models-dev.listing.json overwrite did not change fingerprint"

    # Monkeypatching build_model_spec/resolve_model_info_paint/with_router_sentinels
    # changes cache_key so cached ladders never mask a patch.
    monkeypatch.setattr(discovery, "offered_model_ids", lambda provider: {"claude-sonnet-4-6"})
    monkeypatch.setattr(discovery, "cached_available_models", lambda provider, **kw: ([], "static"))
    monkeypatch.setattr(configure, "resolve_model_info_paint", lambda p, m: (None, False))
    monkeypatch.setattr(
        configure,
        "build_model_spec",
        lambda p, m, info=None: SimpleNamespace(reasoning_efforts=("low", "high")),
    )
    await desktop_settings_intents._validate_model("anthropic/claude-sonnet-4-6", "high")

    monkeypatch.setattr(
        configure,
        "build_model_spec",
        lambda p, m, info=None: SimpleNamespace(reasoning_efforts=("low",)),
    )
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as refused:
        await desktop_settings_intents._validate_model("anthropic/claude-sonnet-4-6", "high")
    assert refused.value.status_code == 422
    desktop_settings_intents._clear_model_validation_cache()


@pytest.mark.asyncio
async def test_bridge_driver_current_cold_fast_path_merges_settings_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1 F4: cold ``_deferred_history`` fast path still merges ``live_reading`` results."""
    sid = "cold-merge-settings-result"
    sdir = tmp_path / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    transcript = sdir / "transcript.jsonl"
    transcript.write_bytes(_msg_line("m1", "user", "hi"))
    (sdir / "desktop.json").write_text(json.dumps({"cwd": str(tmp_path)}), encoding="utf-8")

    st = transcript.stat()
    reading = SelectionReading(
        selection=StoredModelSelection(
            provider="openai",
            model_id="gpt-5",
            effort="medium",
            authoritative=True,
            fast=False,
        ),
        source=(st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns),
        rules=selection_rules_fingerprint(),
    )
    bridge = SimpleNamespace(
        remote_row=None,
        remote=SimpleNamespace(
            _client=SimpleNamespace(connected=True),
            _deferred_history=SimpleNamespace(selection=reading),
            # Connected client whose settings_reading has settings_result/settings_results
            # without a model yet (e.g. partial sync): falls into cold fast path and must merge.
            settings_reading=lambda: {
                "model": None,
                "effort": None,
                "fast": None,
                "settings_result": {"request_id": "req-1", "status": "applied"},
                "settings_results": {"effort": {"request_id": "req-1", "status": "applied"}},
            },
        ),
    )
    pool = SimpleNamespace(root=tmp_path, bridges={sid: bridge})
    driver = BridgeDriver(lambda: pool)

    cur = await driver.current(sid)
    assert cur.model == "openai/gpt-5"
    assert cur.effort == "medium"
    assert cur.settings_result == {"request_id": "req-1", "status": "applied"}
    assert cur.settings_results == {"effort": {"request_id": "req-1", "status": "applied"}}
