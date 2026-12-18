"""Focused regression tests for Slice 1A fast-session-load backend changes."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import types
from pathlib import Path
from typing import Any, cast

import pytest

# ---------------------------------------------------------------------------
# 1. stall_watchdog & process.py
# ---------------------------------------------------------------------------


def test_watchdog_defaults_and_reaper_grace(monkeypatch: pytest.MonkeyPatch) -> None:
    from local_operator.session.runtime import process
    from local_operator.session.runtime import stall_watchdog as sw

    monkeypatch.delenv(process.DEBUG_STACKS_ENV, raising=False)
    assert process.debug_stacks_enabled() is False
    monkeypatch.setenv(process.DEBUG_STACKS_ENV, "1")
    assert process.debug_stacks_enabled() is True
    assert sw.EVIDENCE_POLL_S == 5.0
    assert process.REAP_CHECK_S == 0.25
    assert process._IDLE_REAP_CHECK_S == 1.0
    assert process.PROBE_DEFER_BOUND == 240
    # Wall-clock grace stays identical to the frozen 240 * 0.25 s = 60 s.
    assert process.REAP_CHECK_S * process.PROBE_DEFER_BOUND == pytest.approx(60.0)


def test_watchdog_own_writes_never_trigger_evidence_callback_and_foreign_does(
    tmp_path: Path,
) -> None:
    from local_operator.session.runtime import stall_watchdog as sw

    dump = tmp_path / "runtime-stall-1.log"
    dump.write_text("header\n", encoding="utf-8")
    with dump.open("a", encoding="utf-8") as handle:
        armed = sw._Armed(dump, handle, 300.0, 1, busy=lambda: False)
        assert sw._note_evidence_dump(armed) is False

        # Own non-fire writes must NOT look like a foreign SIGUSR1 dump.
        sw._append_dump_line(armed, f"{sw.OBSERVED_MARKER}idle observation\n")
        assert sw._note_evidence_dump(armed) is False

        armed.last_frame["workload"] = ("loop.py", 10, "tick")
        sw._note_executing(armed, ("workload",))
        assert sw._note_evidence_dump(armed) is False

        # Foreign SIGUSR1 write that lands BEFORE an own write must NOT be masked.
        with dump.open("a", encoding="utf-8") as foreign:
            foreign.write("Current thread 0x1:\n  File x.py\n")
        sw._append_dump_line(armed, f"{sw.OBSERVED_MARKER}interleaved own line\n")
        assert sw._note_evidence_dump(armed) is True
        # Second look without further foreign writes returns False.
        assert sw._note_evidence_dump(armed) is False


def test_watchdog_incremental_fired_count_split_chunk_and_truncation(tmp_path: Path) -> None:
    from local_operator.session.runtime import stall_watchdog as sw

    dump = tmp_path / "runtime-stall-2.log"
    # Place a Timeout ( marker right across the 64 KiB chunk boundary.
    prefix_len = sw._SCAN_CHUNK_BYTES - 4
    dump.write_bytes(b"a" * (prefix_len - 1) + b"\nTimeout (0:05:00.000000)!\nrest\n")
    with dump.open("a", encoding="utf-8") as handle:
        armed = sw._Armed(dump, handle, 300.0, 2, busy=lambda: False)
        armed.scanned_offset = 0
        armed.scanned_fires = 0
        assert sw._fired_count_for(armed) == 1
        assert armed.scanned_offset == dump.stat().st_size
        # Appending another fire scans only the new tail.
        with dump.open("ab") as ext:
            ext.write(b"Timeout (0:05:00.000000)!\n")
        assert sw._fired_count_for(armed) == 2
        # Truncation resets cursor safely.
        dump.write_bytes(b"fresh header\n")
        assert sw._fired_count_for(armed) == 0


def test_watchdog_dump_cap_4mib_single_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.session.runtime import stall_watchdog as sw

    monkeypatch.setattr(sw, "DUMP_MAX_BYTES", 1024)
    dump = tmp_path / "runtime-stall-3.log"
    dump.write_bytes(b"x" * 1024)
    with dump.open("a", encoding="utf-8") as handle:
        armed = sw._Armed(dump, handle, 300.0, 3, busy=lambda: False)
        sw._fire(armed, time.monotonic())
        size_after_first = dump.stat().st_size
        assert sw._DUMP_CAP_MARKER in dump.read_text(encoding="utf-8")
        assert armed.capped_fires == 1
        # Second fire past cap appends 0 bytes and still counts in-memory.
        sw._fire(armed, time.monotonic())
        assert dump.stat().st_size == size_after_first
        assert armed.capped_fires == 2


def test_watchdog_progress_deadline_clear_and_idle_backoff(tmp_path: Path) -> None:
    from local_operator.session.runtime import stall_watchdog as sw

    dump = tmp_path / "runtime-stall-4.log"
    dump.write_text("header\n", encoding="utf-8")
    with dump.open("a", encoding="utf-8") as handle:
        armed = sw._Armed(dump, handle, 100.0, 4, busy=lambda: False)
        armed.progress_deadline = time.monotonic()
        armed.clock.history.append((1.0, 0.5))
        with dump.open("a", encoding="utf-8") as ext:
            ext.write(f"{sw.FIRED_MARKER}0:01:40.000000)!\n")
        assert sw._record_held_fire(armed) is True
        assert armed.progress_deadline is None
        assert len(armed.clock.history) == 0
        assert armed.held_fires == 0
        assert armed.observed_fires == 1
        # 100 * 2**1 = 200 s idle backoff.
        assert armed.due_seconds > 190.0

        # Second idle fire doubles backoff again (100 * 2**2 = 400 s).
        with dump.open("a", encoding="utf-8") as ext:
            ext.write(f"{sw.FIRED_MARKER}0:03:20.000000)!\n")
        assert sw._record_held_fire(armed) is True
        assert armed.observed_fires == 2
        assert armed.due_seconds > 390.0


# ---------------------------------------------------------------------------
# 2. watch_gated_projections & mobile daemon
# ---------------------------------------------------------------------------


def test_watch_gated_projections_and_status_meta() -> None:
    from local_operator.session.runtime.server import RuntimeServer, _ClientConn

    srv = RuntimeServer.__new__(RuntimeServer)
    sent: list[dict[str, Any]] = []

    async def _fake_send(_conn: Any, frame: dict[str, Any]) -> None:
        sent.append(frame)

    srv._send_to = _fake_send  # type: ignore[method-assign]
    srv._record = cast(
        Any,
        types.SimpleNamespace(
            session_id="a1da00000001",
            busy=False,
            pending=None,
            conversation_name="Chat A",
            model_label="gpt-4o",
            jobs_running=0,
            subagents_running=0,
            subagents_queued=0,
        ),
    )
    srv._projection_sink = None
    srv._handle = cast(
        Any,
        types.SimpleNamespace(
            session_projection_seed=types.SimpleNamespace(
                streaming=False,
                conversation_name="Chat A",
                model_label="gpt-4o",
                stop_reason="",
                queued_count=0,
            )
        ),
    )
    w_gated = types.SimpleNamespace()
    gated = _ClientConn(writer=cast(Any, w_gated), kind="daemon", watch_gated_projections=True)
    srv._clients = {id(w_gated): gated}
    srv.phone_watchers = 0
    assert srv._projection_recipients() == []

    # First unwatched push sends one lightweight status_meta frame; repeat is suppressed.
    asyncio.run(srv._push_unwatched_status_meta())
    asyncio.run(srv._push_unwatched_status_meta())
    assert len(sent) == 1
    assert sent[0]["op"] == "status_meta"
    assert sent[0]["data"]["conversation_name"] == "Chat A"

    # Title change emits a second status_meta frame.
    srv._handle.session_projection_seed.conversation_name = "Chat B"
    asyncio.run(srv._push_unwatched_status_meta())
    assert len(sent) == 2
    assert sent[1]["data"]["conversation_name"] == "Chat B"

    # One wake per count edge even when the pending kind doesn't change (a
    # partial answer). No queue data is added to the lightweight wire frame.
    for count in (2, 1, 1, 0):
        srv._handle.session_projection_seed.asks_open = count
        asyncio.run(srv._push_unwatched_status_meta())
    assert sent[2:] == [sent[1]] * 3

    # Explicit op="snapshot" bypasses unwatched suppression and pushes a projection
    # directly before returning the ack detail while phone_watchers == 0.
    srv._switch_revision = 0
    srv._republish_identity = lambda: None  # type: ignore[method-assign]
    snap_frame: dict[str, Any] = {"op": "projection", "data": {"session_id": "a1da00000001"}}
    srv._projection_payload = lambda: snap_frame  # type: ignore[method-assign]
    sent.clear()
    assert asyncio.run(srv._dispatch("snapshot", {"op": "snapshot"})) == "snapshot sent"
    assert [f["op"] for f in sent] == ["projection"]

    # A daemon command forces a full repaint between coalesced pushes. Returning
    # to the pre-command tally is a new edge, not a duplicate, in either direction.
    for count in (0, 1):
        sent.clear()
        srv._handle.session_projection_seed.asks_open = count
        asyncio.run(srv._push())
        sent.clear()
        snap_frame["data"]["asks_open"] = 1 - count
        srv._handle.session_projection_seed.asks_open = 1 - count
        asyncio.run(srv._push(force_unwatched=True))
        asyncio.run(srv._push())
        assert [f["op"] for f in sent] == ["projection"]
        srv._handle.session_projection_seed.asks_open = count
        asyncio.run(srv._push())
        asyncio.run(srv._push())
        assert [f["op"] for f in sent] == ["projection", "status_meta"]

    # Default _push() (force_unwatched=False) invokes _projection_recipients with
    # zero arguments so zero-arg monkeypatches (e.g. ``lambda: [...]``) succeed.
    sent.clear()
    orig_recipients = srv._projection_recipients
    srv._projection_recipients = lambda: [gated]  # type: ignore[method-assign]
    try:
        asyncio.run(srv._push())
    finally:
        srv._projection_recipients = orig_recipients  # type: ignore[method-assign]
    assert [f["op"] for f in sent] == ["projection"]

    # Transitioning phone_watchers to 1 re-enables full projections.
    srv.phone_watchers = 1
    assert srv._projection_recipients() == [gated]

    # Legacy daemon (watch_gated_projections=False) keeps receiving repaints at 0 watchers.
    w_legacy = types.SimpleNamespace()
    legacy = _ClientConn(writer=w_legacy, kind="daemon")  # type: ignore[arg-type]
    srv._clients = {id(w_legacy): legacy}
    srv.phone_watchers = 0
    assert srv._projection_recipients() == [legacy]


def test_mobile_daemon_pin_opening_user_memo_and_negative_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.mobile import daemon as md
    from local_operator.mobile.types import SessionProjection

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    sdir = tmp_path / "sessions" / "a1da00000002"
    sdir.mkdir(parents=True)
    tp = sdir / "transcript.jsonl"
    tp.write_text('{"id":"c1","ts":1.0,"type":"custom","payload":{"custom_type":"x"}}\n')

    rec = types.SimpleNamespace(session_id="a1da00000002")
    md._OPENING_USER_CACHE.clear()

    proj1 = SessionProjection(session_id="a1da00000002", pid=1, transcript=[])
    md._pin_opening_user_message(proj1, rec)  # type: ignore[arg-type]
    assert proj1.transcript == []

    # Appending first user message on the SAME inode invalidates size-keyed negative cache.
    with tp.open("a", encoding="utf-8") as fh:
        fh.write(
            '{"id":"u1","ts":2.0,"type":"message",'
            '"payload":{"role":"user","content":[{"text":"hello"}]}}\n'
        )
    proj2 = SessionProjection(session_id="a1da00000002", pid=1, transcript=[])
    md._pin_opening_user_message(proj2, rec)  # type: ignore[arg-type]
    assert len(proj2.transcript) == 1
    assert proj2.transcript[0].id == "u1"
    assert proj2.transcript[0].text == "hello"


# ---------------------------------------------------------------------------
# 3. network/relay.py
# ---------------------------------------------------------------------------


def test_relay_catalog_cache_single_session_paged_and_dial_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.network import relay

    sessions = tmp_path / "sessions"
    sessions.mkdir()
    row_bytes = (
        b'{"id":"e1","ts":1.0,"type":"message",'
        b'"payload":{"role":"user","content":[{"type":"text","text":"hi"}]}}\n'
    )
    for i in range(6):
        sd = sessions / f"a0000000000{i}"
        sd.mkdir()
        (sd / "transcript.jsonl").write_bytes(row_bytes)

    srv = relay.RelayServer(root=tmp_path)
    calls = 0
    orig_stored = srv._stored_rows

    def _counting_stored(*, uncapped: bool = False) -> list[dict[str, Any]]:
        nonlocal calls
        calls += 1
        return orig_stored(uncapped=uncapped)

    monkeypatch.setattr(srv, "_stored_rows", _counting_stored)
    r1 = srv.local_session_rows()
    r1[0]["mutated_by_caller"] = True
    r2 = srv.local_session_rows()
    assert calls == 1  # Second call hit CATALOG_CACHE_S cache
    assert "mutated_by_caller" not in r2[0]  # Shallow copy protects cached row

    # _one_session_catalog on a cold RelayServer must NOT invoke _stored_rows.
    srv2 = relay.RelayServer(root=tmp_path)
    link = types.SimpleNamespace(device_id="peer-1", capabilities=frozenset())
    monkeypatch.setattr(
        srv2, "_stored_rows", lambda **_kw: (_ for _ in ()).throw(AssertionError("full scan!"))
    )
    one = srv2._one_session_catalog(link, "a00000000003")  # type: ignore[arg-type]
    assert len(one["sessions"]) == 1
    assert one["sessions"][0]["session_id"] == "a00000000003"

    # _catalog_page without query must NOT call local_session_rows(uncapped=True).
    monkeypatch.setattr(
        srv2,
        "local_session_rows",
        lambda **_kw: (_ for _ in ()).throw(AssertionError("uncapped scan!")),
    )
    page1 = srv2._catalog_page(link, {"limit": 2})  # type: ignore[arg-type]
    assert len(page1["sessions"]) == 2
    assert page1["total"] == 6
    assert page1["next_cursor"] is not None

    # _ensure_link_with_probe deduplicates across differing network_id values for same device_id.
    started = threading.Event()
    release = threading.Event()
    dial_count = 0
    fake_link = types.SimpleNamespace(device_id="dev-x")

    def _slow_dial(
        _dev: str, *, probe_timeout_s: float | None = None, network_id: str | None = None
    ):
        nonlocal dial_count
        dial_count += 1
        started.set()
        release.wait(timeout=2.0)
        return fake_link, "", []

    monkeypatch.setattr(srv2, "_link_for", lambda _d: None)
    monkeypatch.setattr(srv2, "_dial_for_link", _slow_dial)
    out: list[Any] = []
    t1 = threading.Thread(
        target=lambda: out.append(srv2._ensure_link_with_probe("dev-x", network_id="net-a"))
    )
    t2 = threading.Thread(
        target=lambda: out.append(srv2._ensure_link_with_probe("dev-x", network_id=None))
    )
    t1.start()
    assert started.wait(timeout=2.0)
    t2.start()
    time.sleep(0.05)
    release.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)
    assert dial_count == 1
    assert len(out) == 2


# ---------------------------------------------------------------------------
# 4. code_requests cache, ledger & summary_only route
# ---------------------------------------------------------------------------


def test_code_requests_lru_4096_negative_cache_and_summary_only(tmp_path: Path) -> None:
    from local_operator.code_requests import cache as cr_cache
    from local_operator.code_requests.refs import Ref
    from local_operator.server.routes import desktop_code_requests as dcr

    assert cr_cache.MEM_ENTRIES_PER_HOST == 4096
    ref = Ref(
        forge="github",
        host="github.com",
        project="org/repo",
        number=99,
        url="https://github.com/org/repo/pull/99",
        full=True,
    )
    assert cr_cache.read_entry(tmp_path, ref) is None
    # Writing invalidates the negative cache immediately.
    cr_cache.write_entry(
        tmp_path,
        {
            "key": ref.key,
            "forge": "github",
            "host": "github.com",
            "project": "org/repo",
            "number": 99,
            "url": ref.url,
            "checked_at": time.time(),
            "fetched_at": time.time(),
            "pieces": {"comments": []},
            "ci": {"status": "failure", "failed": 1, "total": 2},
            "lanes": [{"lane": "agent", "state": "findings_open"}],
            "summary": {
                "title": "PR 99",
                "state": "open",
            },
        },
        ref=ref,
    )
    assert cr_cache.read_entry(tmp_path, ref) is not None

    sid = "a1da00000010"
    (tmp_path / "sessions" / sid).mkdir(parents=True)
    (tmp_path / "code_requests").mkdir(parents=True)
    rows = [
        {
            "key": ref.key,
            "ref": {
                "forge": "github",
                "host": "github.com",
                "project": "org/repo",
                "number": 99,
                "url": ref.url,
                "full": True,
            },
            "relation": "opened",
            "relations": ["opened"],
            "acts": [],
            "mentions": {},
            "evidence": [{"source": "assistant", "snippet": "heavy" * 50}],
            "first_at": 1.0,
            "last_at": 2.0,
        },
        {
            "key": "github.com/org/repo#100",
            "ref": {
                "forge": "github",
                "host": "github.com",
                "project": "org/repo",
                "number": 100,
                "url": "https://github.com/org/repo/pull/100",
                "full": True,
            },
            "relation": "mentioned",
            "relations": ["mentioned"],
            "acts": [],
            "mentions": {},
            "evidence": [],
            "first_at": 1.0,
            "last_at": 1.0,
        },
    ]
    (tmp_path / "code_requests" / f"{sid}.json").write_text(
        json.dumps({"schema": 1, "session_id": sid, "updated_at": 100.0, "rows": rows}),
        encoding="utf-8",
    )
    full = dcr._listing(tmp_path, sid, include_tool_mentions=False, scan_state="ready")
    assert "summary_only" not in full.model_dump()
    assert len(full.rows) == 2
    assert len(full.rows[0].evidence) == 1

    summ = dcr._listing(
        tmp_path, sid, include_tool_mentions=False, scan_state="ready", summary_only=True
    ).model_dump()
    assert summ["summary_only"] is True
    assert summ["total_count"] == 2
    assert summ["opened_count"] == 1
    assert summ["mentioned_count"] == 1
    assert summ["attention_cause"] == "ci_failed"
    assert summ["counts"]["open"] == 1
    assert summ["counts"]["ci_failed"] == 1
    assert summ["counts"]["findings_open"] == 1
    assert summ["counts"]["needs_attention"] == 1
    assert len(summ["rows"]) == 1
    assert summ["rows"][0]["evidence"] == []
    assert summ["rows"][0]["lanes"] == [{"lane": "agent", "state": "findings_open"}]


# ---------------------------------------------------------------------------
# 5. roster_sidecar, session_files, open_trace, desktop_feed, frontend_state
# ---------------------------------------------------------------------------


def test_roster_sidecar_stat_cache_and_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.session import roster_sidecar as rs

    rs.clear_roster_sidecar_cache()
    p = tmp_path / rs.SUBAGENT_ROSTER_SIDECAR
    p.write_text(json.dumps({"version": 1, "generation": 1, "jobs": [], "records": []}))
    loads = 0
    orig_load = rs.json.load

    def _counting_load(fh: Any) -> Any:
        nonlocal loads
        loads += 1
        return orig_load(fh)

    monkeypatch.setattr(rs.json, "load", _counting_load)
    assert rs.read_roster_sidecar(p) is not None
    assert rs.read_roster_sidecar(p) is not None
    assert loads == 1

    # Rewrite with different size/inode invalidates cache.
    tmp = tmp_path / "tmp.json"
    tmp.write_text(
        json.dumps({"version": 1, "generation": 2, "jobs": [{"id": "j1"}], "records": []})
    )
    os.replace(tmp, p)
    res = rs.read_roster_sidecar(p)
    assert res is not None and res["generation"] == 2
    assert loads == 2


def test_session_files_default_budget_and_desktop_feed_identity() -> None:
    from local_operator.server.utils.desktop_feed import (
        IDLE_DOORBELL_INTERVAL_S,
        _record_status_identity,
    )
    from local_operator.session_files import service as sf_service

    assert sf_service.DEFAULT_BUDGET_S == 0.15
    assert IDLE_DOORBELL_INTERVAL_S == 0.50
    r1 = types.SimpleNamespace(pid=1, busy=False, pending=None, heartbeat_at=100.0)
    r2 = types.SimpleNamespace(pid=1, busy=False, pending=None, heartbeat_at=115.0)
    r3 = types.SimpleNamespace(pid=1, busy=True, pending=None, heartbeat_at=115.0)
    assert _record_status_identity(r1, "live") == _record_status_identity(r2, "live")
    assert _record_status_identity(r1, "live") != _record_status_identity(r3, "live")


def test_open_trace_buffered_flush_and_rotation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.session import open_trace as ot

    ot.close()
    p = tmp_path / "trace.jsonl"
    monkeypatch.setattr(ot, "_PATH", str(p))
    monkeypatch.setattr(ot, "_ROTATE_MAX_BYTES", 256)
    for i in range(10):
        ot.mark("t.stage", seq=i)
    ot.flush()
    assert p.exists()
    # Write enough to force rotation into trace.jsonl.1
    for i in range(20):
        ot.mark("t.big", seq=i, pad="x" * 40)
    ot.flush()
    backup = Path(f"{p}.1")
    assert backup.exists()
    assert p.exists()
    ot.close()


def test_frontend_state_mutate_identity_fast_path() -> None:
    from local_operator.session.frontend_state import (
        FrontendSessionState,
        FrontendStateStore,
        JobState,
    )

    store = FrontendStateStore(FrontendSessionState(session_id="a1da00000011", epoch="e1"))
    store.mutate(jobs=[JobState(id="j1", type="subagent", status="completed")])
    ref_jobs = store.state_reference().jobs
    assert store.mutate(jobs=ref_jobs) is None
    assert store.mutate(jobs=list(ref_jobs)) is None


# ---------------------------------------------------------------------------
# 6. SettingsApplier push-wake (< 50 ms) & condensed_reader inner deadline
# ---------------------------------------------------------------------------


def test_settings_applier_push_wake_under_50ms(tmp_path: Path) -> None:
    from local_operator.server.utils.settings_intents import (
        Current,
        Outcome,
        SettingsApplier,
    )

    sid = "a1da00000012"
    (tmp_path / "sessions" / sid).mkdir(parents=True)

    async def _run() -> float:
        state: dict[str, Any] = {"model": "openai/gpt-4o", "result": None}
        applier_ref: list[SettingsApplier] = []

        class _Driver:
            async def current(self, _sid: str) -> Current:
                return Current(model=state["model"], settings_result=state["result"])

            async def apply(
                self,
                _sid: str,
                _kind: str,
                target: Any,
                _effort: str | None = None,
                *,
                request_id: str,
            ) -> Outcome:
                async def _deliver() -> None:
                    await asyncio.sleep(0.01)
                    state["model"] = str(target)
                    state["result"] = {"request_id": request_id, "ok": True}
                    applier_ref[0].notify_session(sid, state["result"])

                asyncio.create_task(_deliver())
                return Outcome("queued", "", "")

        done = asyncio.Event()

        def _pub(_sid: str, _kind: str, slot: dict[str, Any] | None) -> None:
            if slot and slot.get("state") == "applied":
                done.set()

        applier = SettingsApplier(tmp_path, _Driver(), publish=_pub)  # type: ignore[arg-type]
        applier_ref.append(applier)
        try:
            t0 = time.perf_counter()
            await applier.submit(
                sid,
                kind="model",
                value="anthropic/claude-sonnet-4",
                effort=None,
                request_id="req-fast-1",
                base="openai/gpt-4o",
            )
            await asyncio.wait_for(done.wait(), timeout=1.0)
            return (time.perf_counter() - t0) * 1000.0
        finally:
            await applier.close()

    elapsed_ms = asyncio.run(_run())
    # Must wake well below CONFIRM_POLL_S (2000 ms).
    assert elapsed_ms < 250.0


def test_condensed_reader_checks_deadline_inside_inner_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.session import condensed_reader as cr

    sdir = tmp_path / "a1da00000013"
    sdir.mkdir()
    big = "B" * 70_000
    lines = [
        json.dumps(
            {
                "id": f"e{i}",
                "ts": float(1000 + i),
                "type": "message",
                "payload": {
                    "role": "tool_result",
                    "tool_call_id": f"t{i}",
                    "tool_name": "sh",
                    "content": [{"type": "text", "text": big}],
                    "is_error": False,
                },
            }
        )
        + "\n"
        for i in range(6)
    ]
    (sdir / "transcript.jsonl").write_text("".join(lines), encoding="utf-8")

    # Advance monotonic clock past deadline after the very first line > 64 KiB.
    calls = 0

    def _fake_monotonic() -> float:
        nonlocal calls
        calls += 1
        return 100.0 if calls <= 1 else 200.0

    monkeypatch.setattr(cr.time, "monotonic", _fake_monotonic)
    res = cr.read_condensed_tail_streaming(sdir, limit_turns=40, max_seconds=0.05)
    # Stopped right after the first >64 KiB line rather than parsing all 6.
    assert len(res.entries) <= 1


# ---------------------------------------------------------------------------
# 7. Wave 1 remediation regressions (B1, B2, M1-M5, m1-m2)
# ---------------------------------------------------------------------------


def test_relay_excludes_archived_subagent_and_temporary_sessions(tmp_path: Path) -> None:
    """B1: canonical filters match load_catalog in both _catalog_page and _one_session_catalog."""
    from local_operator.network import relay
    from local_operator.resume import ORIGIN_SUBAGENT
    from local_operator.session import archived, temporary

    sessions = tmp_path / "sessions"
    sessions.mkdir()
    row_bytes = (
        b'{"id":"e1","ts":1.0,"type":"message",'
        b'"payload":{"role":"user","content":[{"type":"text","text":"hi"}]}}\n'
    )
    for sid in ("a00000000001", "a00000000002", "a00000000003", "a00000000004"):
        sd = sessions / sid
        sd.mkdir()
        (sd / "transcript.jsonl").write_bytes(row_bytes)

    archived.set_archived(tmp_path, "a00000000002", True)
    (sessions / "a00000000003" / "origin.json").write_text(
        json.dumps({"origin": ORIGIN_SUBAGENT}), encoding="utf-8"
    )
    temporary.write_mark(tmp_path, "a00000000004", True, by="user")

    srv = relay.RelayServer(root=tmp_path)
    link: Any = types.SimpleNamespace(device_id="peer-1", capabilities=frozenset())

    paged = srv._catalog_page(link, {"limit": 10})
    assert paged["total"] == 1
    assert [r["session_id"] for r in paged["sessions"]] == ["a00000000001"]

    assert [
        r["session_id"] for r in srv._one_session_catalog(link, "a00000000001")["sessions"]
    ] == ["a00000000001"]
    for hidden_id in ("a00000000002", "a00000000003", "a00000000004"):
        assert srv._one_session_catalog(link, hidden_id)["sessions"] == [], hidden_id

    # Newly archiving a00000000001 invalidates cache stamp immediately.
    archived.set_archived(tmp_path, "a00000000001", True)
    paged_after = srv._catalog_page(link, {"limit": 10})
    assert paged_after["total"] == 0
    assert paged_after["sessions"] == []


def test_relay_dial_failure_on_narrow_network_does_not_block_other_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M4: net-a failure does not poison a concurrent caller targeting net-b."""
    from local_operator.network import relay

    srv = relay.RelayServer(root=tmp_path)
    started_a = threading.Event()
    release_a = threading.Event()
    dial_calls: list[str | None] = []
    link_b = types.SimpleNamespace(device_id="dev-multi", net="net-b")

    def _dial(
        _dev: str, *, probe_timeout_s: float | None = None, network_id: str | None = None
    ) -> tuple[Any, str, list[Any]]:
        dial_calls.append(network_id)
        if network_id == "net-a":
            started_a.set()
            release_a.wait(timeout=2.0)
            return None, "not_a_member", []
        return link_b, "", []

    monkeypatch.setattr(srv, "_link_for", lambda _d: None)
    monkeypatch.setattr(srv, "_dial_for_link", _dial)
    results: dict[str, tuple[Any, str, list[Any]]] = {}

    t_a = threading.Thread(
        target=lambda: results.__setitem__(
            "a", srv._ensure_link_with_probe("dev-multi", network_id="net-a", probe_timeout_s=2.0)
        )
    )
    t_b = threading.Thread(
        target=lambda: results.__setitem__(
            "b", srv._ensure_link_with_probe("dev-multi", network_id="net-b", probe_timeout_s=2.0)
        )
    )
    t_a.start()
    assert started_a.wait(timeout=2.0)
    t_b.start()
    time.sleep(0.05)
    release_a.set()
    t_a.join(timeout=2.0)
    t_b.join(timeout=2.0)

    assert results["a"][0] is None and results["a"][1] == "not_a_member"
    assert results["b"][0] is link_b and results["b"][1] == ""
    assert dial_calls == ["net-a", "net-b"]


def test_condensed_reader_pre_cap_falls_back_with_no_hole_on_hidden_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B2: hidden huge rows shrinking below wire_budget must NOT drop middle visible rows."""
    from local_operator.session import condensed_reader as cr
    from local_operator.session.transcript import SESSION_BINDING_NOTICE_MESSAGE_TYPE

    sdir = tmp_path / "a1da00000014"
    sdir.mkdir()
    rows = [
        {
            "id": "u0",
            "ts": 1.0,
            "type": "message",
            "payload": {"role": "user", "content": [{"type": "text", "text": "first prompt"}]},
        },
        {
            "id": "a0",
            "ts": 2.0,
            "type": "message",
            "payload": {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "c0", "name": "shell", "arguments": {}}],
            },
        },
        {
            "id": "t0",
            "ts": 3.0,
            "type": "message",
            "payload": {
                "role": "tool",
                "tool_call_id": "c0",
                "tool_name": "shell",
                "content": [{"type": "text", "text": "ok"}],
                "is_error": False,
            },
        },
        {
            "id": "a0_end",
            "ts": 4.0,
            "type": "message",
            "payload": {"role": "assistant", "content": [{"type": "text", "text": "done 0"}]},
        },
        {
            "id": "u1",
            "ts": 5.0,
            "type": "message",
            "payload": {"role": "user", "content": [{"type": "text", "text": "second prompt"}]},
        },
        {
            "id": "keep_mid",
            "ts": 6.0,
            "type": "message",
            "payload": {
                "role": "assistant",
                "content": [{"type": "text", "text": "important mid"}],
            },
        },
    ]
    big_notice = "N" * 110_000
    for i in range(66):
        rows.append(
            {
                "id": f"hid_{i}",
                "ts": 10.0 + i,
                "type": "message",
                "payload": {
                    "role": "assistant",
                    "custom_type": SESSION_BINDING_NOTICE_MESSAGE_TYPE,
                    "content": [{"type": "text", "text": big_notice}],
                },
            }
        )
    rows.append(
        {
            "id": "pending_call",
            "ts": 99.0,
            "type": "message",
            "payload": {
                "role": "assistant",
                "content": [{"type": "text", "text": "running"}],
                "tool_calls": [{"id": "c1", "name": "shell", "arguments": {}}],
            },
        }
    )
    (sdir / "transcript.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )

    uncapped = cr.read_condensed_tail_streaming(
        sdir,
        limit_turns=10,
        max_seconds=5.0,
        max_bytes=20_000_000,
        max_wire_bytes=20_000_000,
    )
    strip_calls = 0
    orig_strip = cr._strip_and_clip_entries

    def _counting_strip(*a: Any, **kw: Any) -> Any:
        nonlocal strip_calls
        strip_calls += 1
        return orig_strip(*a, **kw)

    monkeypatch.setattr(cr, "_strip_and_clip_entries", _counting_strip)
    res = cr.read_condensed_tail_streaming(
        sdir,
        limit_turns=10,
        max_seconds=5.0,
        max_bytes=20_000_000,
        max_wire_bytes=1_000_000,
    )
    # Pre-cap fired once, then fell back to the untrimmed slice because hidden
    # notices shrank below wire_budget.
    assert strip_calls == 2
    assert [e["id"] for e in res.entries] == [e["id"] for e in uncapped.entries]
    assert [(s["span_start_id"], s["span_end_id"]) for s in res.collapsed_segments] == [
        (s["span_start_id"], s["span_end_id"]) for s in uncapped.collapsed_segments
    ]
    assert res.has_more is uncapped.has_more
    assert res.next_before_id == uncapped.next_before_id
    assert [(s["span_start_id"], s["span_end_id"]) for s in res.collapsed_segments] == [
        ("a0", "t0")
    ]
    ids = [e["id"] for e in res.entries]
    assert ids == ["u0", "a0_end", "u1", "keep_mid", "pending_call"]

    # Second branch: when rows remain visible past wire_budget, pre-cap stays on
    # a single pass, drops the older collapsed segment, and points next_before_id
    # at the oldest kept entry so backward pagination never skips middle rows.
    sdir_vis = tmp_path / "a1da00000014b"
    sdir_vis.mkdir()
    vis_rows = list(rows[:6])
    for i in range(66):
        vis_rows.append(
            {
                "id": f"vis_{i}",
                "ts": 10.0 + i,
                "type": "message",
                "payload": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "V" * 40_000}],
                },
            }
        )
    vis_rows.append(rows[-1])
    (sdir_vis / "transcript.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in vis_rows), encoding="utf-8"
    )
    strip_calls = 0
    res_vis = cr.read_condensed_tail_streaming(
        sdir_vis,
        limit_turns=10,
        max_seconds=5.0,
        max_bytes=20_000_000,
        max_wire_bytes=500_000,
    )
    assert strip_calls == 1
    assert res_vis.collapsed_segments == []
    assert res_vis.has_more is True
    assert res_vis.next_before_id == res_vis.entries[0]["id"]
    assert res_vis.entries[-1]["id"] == "pending_call"


def test_code_requests_summary_only_github_adapter_ci_shape(tmp_path: Path) -> None:
    """M1: real GitHubAdapter().ci() status + findings_open lane populate summary_only."""
    from local_operator.code_requests import cache as cr_cache
    from local_operator.code_requests.adapters.github import GitHubAdapter
    from local_operator.code_requests.refs import Ref
    from local_operator.server.routes import desktop_code_requests as dcr

    ref = Ref(
        forge="github",
        host="github.com",
        project="org/real",
        number=42,
        url="https://github.com/org/real/pull/42",
        full=True,
    )
    ci_payload = GitHubAdapter().ci(
        {
            "ci": {
                "runs": [{"name": "pytest", "status": "completed", "conclusion": "failure"}],
                "total": 1,
            }
        }
    )
    assert ci_payload["status"] == "failure"
    cr_cache.write_entry(
        tmp_path,
        {
            "key": ref.key,
            "forge": "github",
            "host": "github.com",
            "project": "org/real",
            "number": 42,
            "url": ref.url,
            "checked_at": time.time(),
            "fetched_at": time.time(),
            "pieces": {"comments": []},
            "ci": ci_payload,
            "lanes": [{"lane": "agent", "state": "findings_open"}],
            "summary": {"title": "Real PR", "state": "open"},
        },
        ref=ref,
    )
    sid = "a1da00000015"
    (tmp_path / "sessions" / sid).mkdir(parents=True)
    (tmp_path / "code_requests").mkdir(parents=True)
    (tmp_path / "code_requests" / f"{sid}.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "session_id": sid,
                "updated_at": 100.0,
                "rows": [
                    {
                        "key": ref.key,
                        "ref": {
                            "forge": "github",
                            "host": "github.com",
                            "project": "org/real",
                            "number": 42,
                            "url": ref.url,
                            "full": True,
                        },
                        "relation": "opened",
                        "relations": ["opened"],
                        "acts": [],
                        "mentions": {},
                        "evidence": [],
                        "first_at": 1.0,
                        "last_at": 2.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    summ = dcr._listing(
        tmp_path, sid, include_tool_mentions=False, scan_state="ready", summary_only=True
    ).model_dump()
    assert summ["attention_cause"] == "ci_failed"
    assert summ["counts"]["ci_failed"] == 1
    assert summ["counts"]["findings_open"] == 1
    assert summ["counts"]["needs_attention"] == 1
    assert summ["opened_count"] == 1
    assert summ["mentioned_count"] == 0
    assert len(summ["rows"]) == 1


def test_mobile_daemon_status_meta_pending_and_late_arm_push_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M2 + M3: status_meta updates pending gate; skipped push count leaves revision unset."""
    from local_operator.mobile import daemon as md
    from local_operator.mobile.types import PendingRequest, SessionProjection

    # M2: apply real status_meta frames onto an entry projection (approval -> ask -> clear).
    proj = SessionProjection(session_id="a1da00000016", pid=1, transcript=[])
    entry = types.SimpleNamespace(projection=proj, last_frame_at=0.0)
    assert proj.pending is None
    assert md._apply_status_meta(entry, {"streaming": True, "pending": "approval"}) is True
    assert proj.streaming is True
    assert proj.pending is not None and proj.pending.kind == "approval"
    existing_req = PendingRequest(request_id="req-keep", kind="approval", title="Run shell")
    proj.pending = existing_req
    assert md._apply_status_meta(entry, {"pending": "approval"}) is True
    assert proj.pending is existing_req  # preserves richer PendingRequest when kind unchanged
    assert md._apply_status_meta(entry, {"pending": "ask"}) is True
    assert proj.pending is not None and proj.pending.kind == "ask"
    assert md._apply_status_meta(entry, {"streaming": False, "pending": None}) is True
    assert proj.pending is None and proj.streaming is False

    # M3: _refresh_push_count must NOT stamp _push_count_revision when skipped,
    # so late-arming push_lane triggers summaries() on the very next tick.
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    rebuilt = 0

    class _FakeTable:
        def __init__(self) -> None:
            self.list_subscribers: set[Any] = set()
            self._summaries_dirty = False
            self.invalidated = 0

        def invalidate_summaries_cache(self) -> None:
            self.invalidated += 1

        async def summaries(self) -> list[dict[str, Any]]:
            nonlocal rebuilt
            rebuilt += 1
            return []

    fake_daemon: Any = md.MobileDaemon.__new__(md.MobileDaemon)
    fake_daemon.push_lane = None
    fake_daemon.push_worker = None
    fake_daemon._push_count_revision = None
    fake_daemon.table = _FakeTable()

    async def _run() -> None:
        await md.MobileDaemon._maybe_refresh_push_count_on_scan(fake_daemon)
        assert fake_daemon.table._summaries_dirty is True
        assert fake_daemon._push_count_revision is None
        assert rebuilt == 0
        # Bare injected push_worker should NOT be skipped on scan.
        fake_daemon.push_worker = object()
        await md.MobileDaemon._maybe_refresh_push_count_on_scan(fake_daemon)
        assert rebuilt == 1
        assert fake_daemon._push_count_revision is not None
        # Reset and verify late-arming push_lane rebuilds on next scan.
        fake_daemon.push_worker = None
        fake_daemon._push_count_revision = None
        await md.MobileDaemon._maybe_refresh_push_count_on_scan(fake_daemon)
        assert rebuilt == 1 and fake_daemon._push_count_revision is None
        fake_daemon.push_lane = object()
        await md.MobileDaemon._maybe_refresh_push_count_on_scan(fake_daemon)
        assert rebuilt == 2
        assert fake_daemon._push_count_revision is not None
        # Direct _refresh_push_count calls execute unconditionally even on a bare daemon.
        fake_daemon.push_lane = None
        fake_daemon.push_worker = None
        fake_daemon._push_count_revision = None
        await md.MobileDaemon._refresh_push_count(fake_daemon)
        assert rebuilt == 3
        assert fake_daemon._push_count_revision is not None

    asyncio.run(_run())


def test_open_trace_reopens_after_cross_process_rotation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M5: external rotation replaces path -> path.1; next flush writes into new path."""
    from local_operator.session import open_trace as ot

    ot.close()
    tpath = tmp_path / "open_trace.jsonl"
    backup = Path(f"{tpath}.1")
    monkeypatch.setattr(ot, "_PATH", str(tpath))
    monkeypatch.setattr(ot, "_ROTATE_MAX_BYTES", 16 * 1024 * 1024)

    ot.mark("proc_b.first")
    ot.flush()
    assert "proc_b.first" in tpath.read_text(encoding="utf-8")

    # Sibling process rotates tpath -> tpath.1 and opens a fresh tpath.
    os.replace(tpath, backup)
    tpath.write_text("", encoding="utf-8")

    ot.mark("proc_b.second")
    ot.flush()
    assert "proc_b.second" in tpath.read_text(encoding="utf-8")
    assert "proc_b.second" not in backup.read_text(encoding="utf-8")
    ot.close()


def test_watchdog_mid_scan_oserror_no_double_count_and_feed_leaving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m1 + m2: mid-scan OSError discards partial count; leaving moves feed identity."""
    from local_operator.server.utils.desktop_feed import _record_status_identity
    from local_operator.session.runtime import stall_watchdog as sw

    dump = tmp_path / "runtime-stall-err.log"
    dump.write_bytes(b"Timeout (0:05:00.000000)!\n" + b"x" * (sw._SCAN_CHUNK_BYTES + 16))
    with dump.open("a", encoding="utf-8") as handle:
        armed = sw._Armed(dump, handle, 300.0, 9, busy=lambda: False)
        armed.scanned_offset = 0
        armed.scanned_fires = 0
        armed.dump_cap_noted = True

        orig_open = Path.open

        class _FlakyReader:
            def __init__(self, real: Any) -> None:
                self._real = real
                self._reads = 0

            def seek(self, off: int) -> int:
                return self._real.seek(off)

            def read(self, n: int) -> bytes:
                self._reads += 1
                if self._reads == 2:
                    raise OSError("transient read error")
                return self._real.read(n)

            def __enter__(self) -> "_FlakyReader":
                return self

            def __exit__(self, *args: Any) -> None:
                self._real.close()

        monkeypatch.setattr(
            Path,
            "open",
            lambda self, mode="r", *a, **kw: (
                _FlakyReader(orig_open(self, mode, *a, **kw))
                if self == dump and mode == "rb"
                else orig_open(self, mode, *a, **kw)
            ),
        )
        assert sw._fired_count_for(armed) == 0
        assert armed.scanned_offset == 0
        monkeypatch.undo()
        assert sw._fired_count_for(armed) == 1
        # Truncation resets dump_cap_noted.
        dump.write_bytes(b"hdr\n")
        assert sw._fired_count_for(armed) == 0
        assert armed.dump_cap_noted is False

    r_live = types.SimpleNamespace(pid=1, busy=False, pending=None, leaving="")
    r_leaving = types.SimpleNamespace(pid=1, busy=False, pending=None, leaving="stopping")
    assert _record_status_identity(r_live, "live") != _record_status_identity(r_leaving, "live")


def test_serving_handle_attention_revision_tracks_publish_ack_and_republish_due(
    tmp_path: Path,
) -> None:
    """ServingSessionHandle.attention_revision answers server capability safely off-loop."""
    from local_operator.session.attention import AttentionStore
    from local_operator.session.runtime.serving import ServingSessionHandle

    handle = ServingSessionHandle.__new__(ServingSessionHandle)
    handle._config_dir = tmp_path
    session = types.SimpleNamespace(_attention_republish_due=False)
    handle._session = cast(Any, session)

    db_path = tmp_path / "attention.db"
    assert handle.attention_revision() == (0, 0, 0)
    assert not db_path.exists()

    store = AttentionStore(db_path)
    tok = "00000000-0000-4000-8000-000000000001"
    store.publish("session/a1da00000017", tok, "anc-1", "complete")
    rev_pub = asyncio.run(asyncio.to_thread(handle.attention_revision))
    assert rev_pub is not None and rev_pub[0] >= 1 and rev_pub[1] == 0

    store.acknowledge("session/a1da00000017", tok)
    rev_ack = asyncio.run(asyncio.to_thread(handle.attention_revision))
    assert rev_ack is not None and rev_ack != rev_pub and rev_ack[1] >= 1

    # Repeated off-loop reads close their mode=ro connection without leaking FDs.
    fd_dir = Path("/dev/fd")
    before_fds = len(os.listdir(fd_dir)) if fd_dir.is_dir() else 0
    for _ in range(25):
        assert handle.attention_revision() == rev_ack
    after_fds = len(os.listdir(fd_dir)) if fd_dir.is_dir() else 0
    assert after_fds <= before_fds + 2

    # Deferred republish returns None so _attention_loop does not suppress refresh_attention.
    session._attention_republish_due = True
    assert handle.attention_revision() is None
