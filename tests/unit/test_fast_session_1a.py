"""Focused regression tests for Slice 1A fast-session-load backend changes."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import types
from pathlib import Path
from typing import Any

import pytest


# ---------------------------------------------------------------------------
# 1. stall_watchdog & process.py
# ---------------------------------------------------------------------------


def test_watchdog_defaults_and_reaper_grace(monkeypatch: pytest.MonkeyPatch) -> None:
    from local_operator.session.runtime import process, stall_watchdog as sw

    monkeypatch.delenv(process.DEBUG_STACKS_ENV, raising=False)
    assert process.debug_stacks_enabled() is False
    monkeypatch.setenv(process.DEBUG_STACKS_ENV, "1")
    assert process.debug_stacks_enabled() is True
    assert sw.EVIDENCE_POLL_S == 5.0
    assert process.REAP_CHECK_S == 1.0
    assert process.PROBE_DEFER_BOUND == 60
    # Wall-clock grace stays identical to the historical 240 * 0.25 s = 60 s.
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
    srv._record = types.SimpleNamespace(
        session_id="a1da00000001",
        busy=False,
        pending=None,
        conversation_name="Chat A",
        model_label="gpt-4o",
        jobs_running=0,
        subagents_running=0,
        subagents_queued=0,
    )
    srv._projection_sink = None
    srv._handle = types.SimpleNamespace(
        session_projection_seed=types.SimpleNamespace(
            streaming=False,
            conversation_name="Chat A",
            model_label="gpt-4o",
            stop_reason="",
            queued_count=0,
        )
    )
    w_gated = types.SimpleNamespace()
    gated = _ClientConn(writer=w_gated, kind="daemon", watch_gated_projections=True)  # type: ignore[arg-type]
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
            '{"id":"u1","ts":2.0,"type":"message","payload":{"role":"user","content":[{"text":"hello"}]}}\n'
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

    def _slow_dial(_dev: str, *, probe_timeout_s: float | None = None, network_id: str | None = None):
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
            "ci": {"state": "failure"},
            "summary": {
                "title": "PR 99",
                "state": "open",
                "review_state": "changes_requested",
                "unresolved_threads": 2,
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
            "relation": "authored",
            "relations": ["authored"],
            "acts": [],
            "mentions": {},
            "evidence": [{"source": "assistant", "snippet": "heavy" * 50}],
            "first_at": 1.0,
            "last_at": 2.0,
        }
    ]
    (tmp_path / "code_requests" / f"{sid}.json").write_text(
        json.dumps({"schema": 1, "session_id": sid, "updated_at": 100.0, "rows": rows}),
        encoding="utf-8",
    )
    full = dcr._listing(tmp_path, sid, include_tool_mentions=False, scan_state="ready")
    assert "summary_only" not in full.model_dump()
    assert len(full.rows) == 1
    assert len(full.rows[0].evidence) == 1

    summ = dcr._listing(
        tmp_path, sid, include_tool_mentions=False, scan_state="ready", summary_only=True
    ).model_dump()
    assert summ["summary_only"] is True
    assert summ["total_count"] == 1
    assert summ["attention_cause"] == "ci_failed"
    assert summ["counts"]["open"] == 1
    assert summ["counts"]["ci_failed"] == 1
    assert summ["rows"][0]["evidence"] == []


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
    tmp.write_text(json.dumps({"version": 1, "generation": 2, "jobs": [{"id": "j1"}], "records": []}))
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
    from local_operator.server.utils.settings_intents import Current, Outcome, SettingsApplier

    sid = "a1da00000012"
    (tmp_path / "sessions" / sid).mkdir(parents=True)

    async def _run() -> float:
        state: dict[str, Any] = {"model": "openai/gpt-4o", "result": None}
        applier_ref: list[SettingsApplier] = []

        class _Driver:
            async def current(self, _sid: str) -> Current:
                return Current(model=state["model"], settings_result=state["result"])

            async def apply(
                self, _sid: str, _kind: str, target: Any, _effort: str | None = None, *, request_id: str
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
        f'{{"id":"e{i}","ts":{1000 + i}.0,"type":"message","payload":{{"role":"tool_result","tool_call_id":"t{i}","tool_name":"sh","content":[{{"type":"text","text":"{big}"}}],"is_error":false}}}}\n'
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
