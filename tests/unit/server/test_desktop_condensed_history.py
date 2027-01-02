"""HTTP + SSE integration tests for condensed transcript loading and /history/span."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator.config import ConfigManager
from local_operator.harness.types import Message
from local_operator.resume import ORIGIN_NAME, SessionRow, write_session_title
from local_operator.server.features import DESKTOP_ONLY_FEATURES, feature_flags
from local_operator.server.routes import capabilities, desktop_sessions
from local_operator.server.utils.desktop_sessions import (
    DesktopSessionBridge,
    DesktopSessions,
    _LocatedSession,
)
from local_operator.session import index_read_model, page_cache, replay_cache
from local_operator.session import transcript_index as ti
from local_operator.session.transcript import (
    TRANSCRIPT_FILENAME,
    Transcript,
    TranscriptEntry,
)

TOKEN = "synthetic-condensed-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture(autouse=True)
def _clean_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    ti._reset_for_tests()
    index_read_model.reset_for_tests()
    page_cache.reset_page_cache()
    replay_cache.replay_cache().clear()
    yield
    ti._reset_for_tests()
    index_read_model.reset_for_tests()
    page_cache.reset_page_cache()
    replay_cache.replay_cache().clear()


def _line(entry_id: str, ts: float, etype: str, payload: dict[str, Any]) -> bytes:
    return (
        TranscriptEntry(id=entry_id, ts=ts, type=etype, payload=payload).to_json().encode("utf-8")
        + b"\n"
    )


def _make_dense_journal(
    root: Path,
    sid: str,
    *,
    turns: int = 4,
    tools_per_turn: int = 3,
    with_narration: bool = False,
    with_cross_session: bool = False,
    unsettled_tail: bool = False,
) -> Path:
    sdir = root / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    lines: list[bytes] = []
    for i in range(turns):
        t = 1_700_000_000.0 + i * 100.0
        lines.append(
            _line(
                f"u-{i}",
                t,
                "message",
                {"role": "user", "content": [{"type": "text", "text": f"Prompt {i}"}]},
            )
        )
        lines.append(
            _line(
                f"att-s-{i}",
                t + 0.1,
                "custom",
                {"custom_type": "attention_started", "details": {"turn": i}},
            )
        )
        for k in range(tools_per_turn):
            cid = f"c-{i}-{k}"
            tname = "send" if (with_cross_session and k == 0) else "bash"
            args = (
                {"to": "peer-x", "text": "hi"}
                if tname == "send"
                else {"op": "run", "cmd": f"cmd {k}"}
            )
            # Paintable mid-turn prose on a tool-calling assistant row stays
            # visible and splits tool groups around it in both modes.
            narr_content: list[dict[str, Any]] = (
                [{"type": "text", "text": f"Thinking {i}"}] if (with_narration and k == 1) else []
            )
            ac_id = f"narr-{i}" if (with_narration and k == 1) else f"ac-{i}-{k}"
            lines.append(
                _line(
                    ac_id,
                    t + 1.0 + k * 2.0,
                    "message",
                    {
                        "role": "assistant",
                        "content": narr_content,
                        "tool_calls": [{"id": cid, "name": tname, "arguments": args}],
                    },
                )
            )
            lines.append(
                _line(
                    f"tr-{i}-{k}",
                    t + 2.0 + k * 2.0,
                    "message",
                    {
                        "role": "tool",
                        "tool_call_id": cid,
                        "tool_name": tname,
                        "content": [{"type": "text", "text": f"result {i}-{k}"}],
                        "is_error": False,
                        "provider_payload": {"duration_s": 1.5},
                    },
                )
            )
        is_tail = i == turns - 1
        if not (unsettled_tail and is_tail):
            lines.append(
                _line(
                    f"ans-{i}",
                    t + 60.0,
                    "message",
                    {"role": "assistant", "content": [{"type": "text", "text": f"Answer {i}"}]},
                )
            )
            lines.append(
                _line(
                    f"att-e-{i}",
                    t + 60.5,
                    "custom",
                    {
                        "custom_type": "completion_attention",
                        "details": {"anchor": f"ans-{i}", "kind": "closed"},
                    },
                )
            )
    (sdir / TRANSCRIPT_FILENAME).write_bytes(b"".join(lines))
    return sdir


def _build_app(root: Path) -> tuple[FastAPI, DesktopSessions]:
    app = FastAPI()
    app.include_router(capabilities.router)
    app.include_router(desktop_sessions.router)
    pool = DesktopSessions(root)
    app.state.desktop_sessions = pool
    app.state.config_manager = ConfigManager(config_dir=root)
    return app, pool


def _index_session(root: Path, sid: str) -> None:
    idx = ti.refresh_index(root, sid)
    assert idx is not None
    assert index_read_model.publish(root, sid, idx)
    ti._reset_for_tests()


@pytest.mark.asyncio
async def test_capabilities_advertises_condensed_history_desktop_only(tmp_path: Path) -> None:
    """GET /v1/capabilities advertises condensed_history: 1 and marks it desktop-only."""
    app, _ = _build_app(tmp_path)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/v1/capabilities")
    assert resp.status_code == 200
    features = resp.json()["result"]["features"]
    assert features["condensed_history"] == 1
    assert feature_flags()["condensed_history"] == 1
    assert "condensed_history" in DESKTOP_ONLY_FEATURES


@pytest.mark.asyncio
async def test_legacy_condensed_zero_omits_all_condensed_keys(tmp_path: Path) -> None:
    """Negative control: condensed=0 (and omitted) returns zero condensed keys on the wire."""
    sid = "c0de00000001"
    _make_dense_journal(tmp_path, sid, turns=2, tools_per_turn=2)
    _index_session(tmp_path, sid)
    app, _ = _build_app(tmp_path)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        omitted = await client.get(f"/v1/desktop/sessions/{sid}/history", headers=AUTH)
        explicit_zero = await client.get(
            f"/v1/desktop/sessions/{sid}/history?condensed=0", headers=AUTH
        )
        snap = await client.get(f"/v1/desktop/sessions/{sid}", headers=AUTH)

    assert omitted.status_code == 200
    assert explicit_zero.status_code == 200
    assert snap.status_code == 200
    res_omitted = omitted.json()["result"]
    res_zero = explicit_zero.json()["result"]
    snap_hist = snap.json()["result"]["payload"]["history"]
    assert res_omitted == res_zero
    for key in ("condensed", "condensed_state", "collapsed_segments", "next_before_id"):
        assert key not in res_omitted
        assert key not in res_zero
        assert key not in snap_hist


@pytest.mark.asyncio
async def test_fork_boundary_is_page_metadata_for_this_fork_only(tmp_path: Path) -> None:
    sessions = tmp_path / "sessions"
    parent = Transcript(sessions / "c0def0000001")
    first, cut, omitted = await parent.append_messages(
        [Message.user("question"), Message.assistant("answer"), Message.user("other path")]
    )
    original = parent.path.read_bytes()
    child_id, _, _ = await parent.fork_snapshot(through_entry_id=cut.id)
    child = Transcript(sessions / child_id)
    write_session_title(child.directory, "Renamed", user_set=True, past_names=[])
    sent = await child.append_message(Message.user("new path"))
    nested_id, _, _ = await child.fork_snapshot()
    child_stamp = json.loads((child.directory / ORIGIN_NAME).read_bytes())["forked_at"]
    nested_stamp = json.loads((sessions / nested_id / ORIGIN_NAME).read_bytes())["forked_at"]
    assert cut.ts <= child_stamp <= sent.ts <= nested_stamp
    assert child_stamp != nested_stamp

    app, pool = _build_app(tmp_path)
    base = "/v1/desktop/sessions"
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test", headers=AUTH
        ) as client:

            async def read(path: str) -> dict[str, Any]:
                response = await client.get(f"{base}/{path}")
                assert response.status_code == 200, response.text
                return response.json()["result"]

            source = await read(f"{parent.directory.name}/history")
            assert "forked_at" not in source
            assert source["entries"][-1]["id"] == omitted.id
            raw = await read(f"{child_id}/history")
            assert [e["id"] for e in raw["entries"]] == [first.id, cut.id, sent.id]
            assert raw["forked_at"] == child_stamp
            assert parent.directory.name not in json.dumps(raw)
            older = await read(f"{child_id}/history?before_id={sent.id}&open_frame=1")
            assert older["forked_at"] == child_stamp
            assert older["entries"][-1]["id"] == cut.id
            condensed = await read(f"{child_id}/history?condensed=1&limit=1")
            assert condensed["condensed"] and condensed["forked_at"] == child_stamp
            snapshot = await read(f"{child_id}?open_frame=1&condensed=1&journal_order=1")
            assert snapshot["payload"]["history"]["forked_at"] == child_stamp
            # The next generation has no new turn yet; it still owns a new boundary.
            assert (await read(f"{nested_id}/history"))["forked_at"] == nested_stamp
            assert parent.path.read_bytes() == original
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_bad_or_legacy_origin_never_breaks_a_cached_history_page(tmp_path: Path) -> None:
    sid = "c0def0000002"
    marker = _make_dense_journal(tmp_path, sid, turns=1) / ORIGIN_NAME
    bridge = DesktopSessionBridge(tmp_path, sid, str(tmp_path))
    plain = await bridge.history()
    assert plain["entries"] and "forked_at" not in plain
    # Keep the same transcript and bridge: marker reads must not mutate cached rows.
    marker.write_text('{"origin":"fork","forked_at":1700000000.125}')
    assert await bridge.history() == {**plain, "forked_at": 1700000000.125}
    for body in [
        "{",
        '{"origin":"fork","parent":"legacy"}',
        '{"origin":"agent-config","forked_at":42}',
        *(
            json.dumps({"origin": "fork", "forked_at": value})
            for value in (True, "123", 0, -1, float("nan"), float("inf"), 10**400)
        ),
        "[" * 2000 + "]" * 2000,
    ]:
        marker.write_text(body)
        assert await bridge.history() == plain, body


@pytest.mark.asyncio
async def test_http_snapshot_history_and_span_round_trip(tmp_path: Path) -> None:
    """GET snapshot, /history, and /history/span work end-to-end with exact condensed contract."""
    sid = "c0de00000002"
    _make_dense_journal(tmp_path, sid, turns=5, tools_per_turn=3)
    _index_session(tmp_path, sid)
    app, _ = _build_app(tmp_path)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        snap_resp = await client.get(
            f"/v1/desktop/sessions/{sid}?condensed=1&journal_order=1", headers=AUTH
        )
        assert snap_resp.status_code == 200
        hist = snap_resp.json()["result"]["payload"]["history"]
        assert hist["condensed"] is True
        assert hist["condensed_state"] == "indexed"
        assert hist["journal_order_state"] == "ready"
        assert len(hist["collapsed_segments"]) == 5
        assert [e["id"] for e in hist["entries"]] == [
            item for i in range(5) for item in (f"u-{i}", f"ans-{i}", f"att-e-{i}")
        ]

        # Lazy expand the middle collapsed segment via GET .../history/span!
        seg2 = [s for s in hist["collapsed_segments"] if s["run_key"] == "ans-2"][0]
        assert seg2["span_start_id"] == "ac-2-0"
        assert seg2["span_end_id"] == "tr-2-2"
        span_resp = await client.get(
            f"/v1/desktop/sessions/{sid}/history/span",
            params={
                "from_id": seg2["span_start_id"],
                "to_id": seg2["span_end_id"],
                "journal_order": 1,
            },
            headers=AUTH,
        )
        assert span_resp.status_code == 200
        span = span_resp.json()["result"]
        assert span["has_more_in_span"] is False
        assert span["remaining_rows"] == 0
        assert span["journal_order_state"] == "ready"
        assert [e["id"] for e in span["entries"]] == [
            "ac-2-0",
            "tr-2-0",
            "ac-2-1",
            "tr-2-1",
            "ac-2-2",
            "tr-2-2",
        ]

        # Backward condensed paging via /history?condensed=1&limit=2
        p1 = await client.get(
            f"/v1/desktop/sessions/{sid}/history?condensed=1&limit=2&journal_order=1",
            headers=AUTH,
        )
        assert p1.status_code == 200
        r1 = p1.json()["result"]
        assert r1["has_more"] is True
        assert r1["next_before_id"] == "u-3"
        p2 = await client.get(
            f"/v1/desktop/sessions/{sid}/history",
            params={
                "condensed": 1,
                "limit": 2,
                "before_id": r1["next_before_id"],
                "journal_order": 1,
            },
            headers=AUTH,
        )
        assert p2.status_code == 200
        r2 = p2.json()["result"]
        assert [e["id"] for e in r2["entries"]] == [
            "u-1",
            "ans-1",
            "att-e-1",
            "u-2",
            "ans-2",
            "att-e-2",
        ]


@pytest.mark.asyncio
async def test_display_mode_by_turn_vs_by_response_and_hide_cross_session(tmp_path: Path) -> None:
    """Paintable narration stays visible in both modes; hide_cross_session drops send work."""
    sid = "c0de00000003"
    _make_dense_journal(
        tmp_path, sid, turns=2, tools_per_turn=3, with_narration=True, with_cross_session=True
    )
    _index_session(tmp_path, sid)
    app, _ = _build_app(tmp_path)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        by_turn = (
            await client.get(
                f"/v1/desktop/sessions/{sid}/history?condensed=1&display_mode=by-turn",
                headers=AUTH,
            )
        ).json()["result"]
        by_resp = (
            await client.get(
                f"/v1/desktop/sessions/{sid}/history?condensed=1&display_mode=by-response",
                headers=AUTH,
            )
        ).json()["result"]
        hidden = (
            await client.get(
                f"/v1/desktop/sessions/{sid}/history?condensed=1&hide_cross_session=1",
                headers=AUTH,
            )
        ).json()["result"]

    turn_ids = {e["id"] for e in by_turn["entries"]}
    resp_ids = {e["id"] for e in by_resp["entries"]}
    # Unified single-tier rules keep paintable between-call prose visible in both modes,
    # splitting tool groups around it instead of swallowing narration into a turn bar.
    assert "narr-0" in turn_ids and "narr-1" in turn_ids
    assert "narr-0" in resp_ids and "narr-1" in resp_ids
    assert not any(s["has_narration_rows"] for s in by_turn["collapsed_segments"])
    assert not any(s["has_narration_rows"] for s in by_resp["collapsed_segments"])

    # With hide_cross_session=0: ans-1 splits around narr-1 into 1 send segment + 2 bash segment.
    ans1_default = [s for s in by_turn["collapsed_segments"] if s["run_key"] == "ans-1"]
    assert len(ans1_default) == 2
    assert sum(s["action_count"] for s in ans1_default) == 3
    assert sum(s["cross_session_action_count"] for s in ans1_default) == 1
    assert ans1_default[0]["action_count"] == 1
    assert ans1_default[0]["cross_session_action_count"] == 1
    assert ans1_default[1]["action_count"] == 2
    assert ans1_default[1]["cross_session_action_count"] == 0

    # With hide_cross_session=1: the cross-session-only send segment drops, leaving 2 bash actions
    # and zero cross-session delta to avoid double-subtraction.
    ans1_hidden = [s for s in hidden["collapsed_segments"] if s["run_key"] == "ans-1"]
    assert len(ans1_hidden) == 1
    assert ans1_hidden[0]["action_count"] == 2
    assert ans1_hidden[0]["cross_session_action_count"] == 0
    assert all(b["name"] != "send" for b in ans1_hidden[0]["action_buckets"])


@pytest.mark.asyncio
async def test_unsettled_tail_stays_raw_while_older_turns_stay_collapsed(tmp_path: Path) -> None:
    """An unsettled tail run is never collapsed; settled runs above it stay collapsed."""
    sid = "c0de00000004"
    _make_dense_journal(tmp_path, sid, turns=3, tools_per_turn=3, unsettled_tail=True)
    _index_session(tmp_path, sid)
    app, _ = _build_app(tmp_path)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        res = (
            await client.get(
                f"/v1/desktop/sessions/{sid}/history?condensed=1&journal_order=1", headers=AUTH
            )
        ).json()["result"]

    entry_ids = [e["id"] for e in res["entries"]]
    # Tail run (turn 2) is unsettled -> all tool rows arrive verbatim in entries!
    assert "u-2" in entry_ids
    for k in range(3):
        assert f"ac-2-{k}" in entry_ids
        assert f"tr-2-{k}" in entry_ids
    # Settled runs 0 and 1 stay collapsed!
    seg_keys = {s["run_key"] for s in res["collapsed_segments"]}
    assert seg_keys == {"ans-0", "ans-1"}
    assert "tr-0-0" not in entry_ids
    assert "tr-1-0" not in entry_ids


@pytest.mark.asyncio
async def test_sse_events_condensed_snapshot_and_parallel_watermark_atomicity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SSE /events delivers condensed snapshot and preserves atomic watermark capture."""
    sid = "c0de00000005"
    _make_dense_journal(tmp_path, sid, turns=3, tools_per_turn=2)
    _index_session(tmp_path, sid)

    # 1. Verify SSE route delivers open + condensed snapshot over real ASGI transport.
    app, _ = _build_app(tmp_path)
    frames: list[dict[str, Any]] = []
    disconnected = asyncio.Event()

    async def _receive() -> dict[str, Any]:
        await disconnected.wait()
        return {"type": "http.disconnect"}

    async def _send(message: MutableMapping[str, Any]) -> None:
        if message["type"] == "http.response.start":
            assert message["status"] == 200
        elif message["type"] == "http.response.body":
            chunk = message.get("body", b"").decode("utf-8", errors="replace")
            for line in chunk.splitlines():
                if line.startswith("data: "):
                    frames.append(json.loads(line[6:]))
            if len(frames) >= 2:
                disconnected.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": f"/v1/desktop/sessions/{sid}/events",
        "raw_path": f"/v1/desktop/sessions/{sid}/events".encode("ascii"),
        "query_string": b"condensed=1&journal_order=1",
        "headers": [(b"authorization", f"Bearer {TOKEN}".encode("ascii"))],
        "client": ("127.0.0.1", 0),
        "server": ("test", 80),
    }
    sse_task = asyncio.create_task(app(scope, _receive, _send))
    await asyncio.wait_for(disconnected.wait(), timeout=10.0)
    try:
        await asyncio.wait_for(sse_task, timeout=2.0)
    except (TimeoutError, asyncio.CancelledError):
        sse_task.cancel()
        try:
            await sse_task
        except asyncio.CancelledError:
            pass
    assert frames[0]["type"] == "open"
    assert frames[1]["type"] == "snapshot"
    snap_hist = frames[1]["payload"]["history"]
    assert snap_hist["condensed"] is True
    assert snap_hist["condensed_state"] == "indexed"
    assert len(snap_hist["collapsed_segments"]) == 3

    # 2. Verify parallelized snapshot() preserves strict watermark atomicity:
    # frames published during parallel awaits (history / cold_asks / title) are
    # <= snapshot["seq"], and frames published after capture are strictly > seq.
    pool = DesktopSessions(tmp_path)
    async with pool.session(sid, read=True) as bridge:
        orig_history = bridge.history
        published_during: list[int] = []

        async def _slow_history(**kwargs: Any) -> dict[str, Any]:
            await asyncio.sleep(0.01)
            bridge.publish("event", {"during": "parallel_gather"})
            published_during.append(bridge.sequence)
            return await orig_history(**kwargs)

        monkeypatch.setattr(bridge, "history", _slow_history)
        sub = bridge.subscribe()
        stream = bridge.events(
            sub, epoch=bridge.epoch, after_seq=bridge.sequence, condensed=True, journal_order=True
        )
        opened = await anext(stream)
        snap = await anext(stream)
        assert opened["type"] == "open"
        assert snap["type"] == "snapshot"
        assert published_during and snap["seq"] >= published_during[-1]
        bridge.publish("event", {"after": "capture"})
        after_frame = await anext(stream)
        assert after_frame["seq"] > snap["seq"]
        assert after_frame["payload"] == {"after": "capture"}
        await stream.aclose()


@pytest.mark.asyncio
async def test_peer_condensed_fallback_restores_raw_limit_100_and_through_id_honored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-6: peer fallback uses raw default limit 100 (not 12), and through_id is never bypassed."""
    sid = "c0de00000006"
    directory = _make_dense_journal(tmp_path, sid, turns=5, tools_per_turn=2)
    # A same-id local copy is not authority for the peer's fork provenance.
    (directory / ORIGIN_NAME).write_text('{"origin":"fork","forked_at":1700000000.125}')
    _index_session(tmp_path, sid)
    peer_row = SessionRow(
        id=sid,
        mtime=1_700_000_000.0,
        name="peer chat",
        live_state="idle",
        locality="remote",
        owner_device="peer-1",
        owner_device_name="peer-1",
        reachable=True,
        unreachable_reason="",
    )

    pool = DesktopSessions(tmp_path)
    async with pool.session(sid, read=True) as bridge:
        # 1. Local condensed=True with through_id="ans-1": must NOT serve rows past "ans-1"!
        cut_page = await bridge.history(condensed=True, through_id="ans-1")
        assert cut_page["forked_at"] == 1700000000.125
        assert cut_page["condensed"] is False
        assert cut_page["condensed_state"] == "unsupported"
        cut_ids = [e["id"] for e in cut_page["entries"]]
        assert "ans-1" in cut_ids
        for later_turn in (2, 3, 4):
            assert f"u-{later_turn}" not in cut_ids
            assert f"ans-{later_turn}" not in cut_ids

        # 2. Peer session condensed=True with omitted limit: fallback must receive limit=100!
        captured_limits: list[int] = []

        async def _fake_remote_history(**kwargs: Any) -> dict[str, Any]:
            captured_limits.append(int(kwargs["limit"]))
            return {"entries": [], "has_more": False, "cursor_missing": False}

        monkeypatch.setattr(bridge, "remote_row", peer_row)
        monkeypatch.setattr(bridge, "_remote_history", _fake_remote_history)

        peer_page = await bridge.history(condensed=True)
        assert "forked_at" not in peer_page
        assert peer_page["condensed"] is False
        assert peer_page["condensed_state"] == "unsupported"
        assert captured_limits == [100]

    # 3. Also exercise the real HTTP route GET /history?condensed=1 on a peer session!
    app, host_pool = _build_app(tmp_path)
    route_limits: list[int] = []
    async with host_pool.session(sid, read=True) as route_bridge:

        async def _fake_route_remote(**kwargs: Any) -> dict[str, Any]:
            route_limits.append(int(kwargs["limit"]))
            return {"entries": [], "has_more": False, "cursor_missing": False}

        monkeypatch.setattr(route_bridge, "remote_row", peer_row)
        monkeypatch.setattr(route_bridge, "_remote_history", _fake_route_remote)
        # Warm-path admission re-verifies remote placement via ``_locate`` and
        # refuses with 409 PeerSessionOwnerChanged when a resident peer bridge
        # disagrees with current placement (e.g. a same-id local copy on disk).
        real_locate = host_pool._locate
        monkeypatch.setattr(
            host_pool,
            "_locate",
            lambda target_id: (
                _LocatedSession("", None, peer_row) if target_id == sid else real_locate(target_id)
            ),
        )

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get(f"/v1/desktop/sessions/{sid}/history?condensed=1", headers=AUTH)
            assert resp.status_code == 200
            body = resp.json()["result"]
            assert body["condensed"] is False
            assert body["condensed_state"] == "unsupported"
            assert "forked_at" not in body
            assert route_limits == [100]


@pytest.mark.asyncio
async def test_condensed_history_emits_normalized_intents_streaming_indexed_and_hide_cross(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real HTTP GET /history?condensed=1 emits normalized intents on CollapsedSegment."""
    sid = "c0de00000007"
    sdir = tmp_path / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    t = 1_700_020_000.0
    lines = [
        # Turn 0: tool calls with arguments["i"] (whitespace, trailing punct, case-insensitive dup)
        _line("u-0", t, "message", {"role": "user", "content": [{"type": "text", "text": "Fix"}]}),
        _line(
            "ac-0",
            t + 1.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [
                    {
                        "id": "call-0a",
                        "name": "send",
                        "arguments": {"to": "peer-1", "text": "ping", "i": "Messaging peer..."},
                    },
                    {
                        "id": "call-0b",
                        "name": "bash",
                        "arguments": {"cmd": "ls", "i": "  Checking   workspace files:  "},
                    },
                    {
                        "id": "call-0c",
                        "name": "bash",
                        "arguments": {"cmd": "pwd", "i": "checking workspace files…"},
                    },
                    {
                        "id": "call-0d",
                        "name": "bash",
                        "arguments": {"cmd": "pytest", "i": "Running test suite."},
                    },
                ],
            },
        ),
        _line(
            "tr-0a",
            t + 2.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "call-0a",
                "tool_name": "send",
                "content": [{"type": "text", "text": "sent"}],
                "provider_payload": {"duration_s": 0.6},
            },
        ),
        _line(
            "tr-0b",
            t + 3.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "call-0b",
                "tool_name": "bash",
                "content": [{"type": "text", "text": "ok"}],
                "provider_payload": {"duration_s": 0.5},
            },
        ),
        _line(
            "tr-0c",
            t + 4.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "call-0c",
                "tool_name": "bash",
                "content": [{"type": "text", "text": "ok"}],
                "provider_payload": {"duration_s": 0.5},
            },
        ),
        _line(
            "tr-0d",
            t + 5.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "call-0d",
                "tool_name": "bash",
                "content": [{"type": "text", "text": "ok"}],
                "provider_payload": {"duration_s": 1.1},
            },
        ),
        _line(
            "ans-0",
            t + 10.0,
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Fixed."}],
                "stop_reason": "stop",
            },
        ),
        # Turn 1: legacy tool call with no intent -> intents == []
        _line(
            "u-1",
            t + 20.0,
            "message",
            {"role": "user", "content": [{"type": "text", "text": "Old"}]},
        ),
        _line(
            "ac-1",
            t + 21.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "call-1a", "name": "bash", "arguments": {"cmd": "echo hi"}}],
            },
        ),
        _line(
            "tr-1a",
            t + 22.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "call-1a",
                "tool_name": "bash",
                "content": [{"type": "text", "text": "hi"}],
                "provider_payload": {"duration_s": 1.0},
            },
        ),
        _line(
            "ans-1",
            t + 25.0,
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Done."}],
                "stop_reason": "stop",
            },
        ),
    ]
    (sdir / TRANSCRIPT_FILENAME).write_bytes(b"".join(lines))

    # Prevent the first cold-streaming request from building the index in the background
    # before the second cold-streaming request runs.
    refresh_calls: list[str] = []
    monkeypatch.setattr(
        ti, "start_refresh", lambda _root, s, **_kw: refresh_calls.append(s) or False
    )

    app, _ = _build_app(tmp_path)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # 1. Cold-streaming (before index exists).
        stream_default = (
            await client.get(f"/v1/desktop/sessions/{sid}/history?condensed=1", headers=AUTH)
        ).json()["result"]
        stream_hidden = (
            await client.get(
                f"/v1/desktop/sessions/{sid}/history?condensed=1&hide_cross_session=1",
                headers=AUTH,
            )
        ).json()["result"]

    assert refresh_calls == [sid, sid]
    assert stream_default["condensed_state"] == "streaming"
    assert stream_hidden["condensed_state"] == "streaming"
    assert [s["intents"] for s in stream_default["collapsed_segments"]] == [
        ["Messaging peer", "Checking workspace files", "Running test suite"],
        [],
    ]
    assert [s["intents"] for s in stream_hidden["collapsed_segments"]] == [
        ["Checking workspace files", "Running test suite"],
        [],
    ]

    # 2. Indexed SQLite companion path.
    _index_session(tmp_path, sid)
    ti._reset_for_tests()
    index_read_model.reset_for_tests()
    app2, _ = _build_app(tmp_path)
    async with AsyncClient(transport=ASGITransport(app=app2), base_url="http://test") as client:
        indexed_default = (
            await client.get(f"/v1/desktop/sessions/{sid}/history?condensed=1", headers=AUTH)
        ).json()["result"]
        indexed_hidden = (
            await client.get(
                f"/v1/desktop/sessions/{sid}/history?condensed=1&hide_cross_session=1",
                headers=AUTH,
            )
        ).json()["result"]

    assert indexed_default["condensed_state"] == "indexed"
    assert indexed_hidden["condensed_state"] == "indexed"
    assert [s["intents"] for s in indexed_default["collapsed_segments"]] == [
        ["Messaging peer", "Checking workspace files", "Running test suite"],
        [],
    ]
    assert [s["intents"] for s in indexed_hidden["collapsed_segments"]] == [
        ["Checking workspace files", "Running test suite"],
        [],
    ]


@pytest.mark.asyncio
async def test_sse_snapshot_and_history_pagination_bound_giant_unsettled_session(
    tmp_path: Path,
) -> None:
    """Real SSE /events snapshot on a >8.5 MiB unsettled tail stays far below Electron's
    8 MiB IPC frame limit (<= 2.6 MiB) and paginates backward cleanly via /history."""
    from local_operator.session.condensed_reader import (
        CONDENSED_HISTORY_MAX_WIRE_BYTES,
        CONDENSED_SNAPSHOT_MAX_WIRE_BYTES,
    )
    from local_operator.session.row_clip import wire_size

    sid = "c0de00000008"
    sdir = tmp_path / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    t = 1_700_050_000.0
    lines: list[bytes] = []

    # One older settled turn followed by a giant unsettled turn (> 8.5 MiB on disk).
    lines.append(
        _line(
            "u-old", t, "message", {"role": "user", "content": [{"type": "text", "text": "Init"}]}
        )
    )
    lines.append(
        _line(
            "ac-old",
            t + 1.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "c-old", "name": "bash", "arguments": {"cmd": "echo init"}}],
            },
        )
    )
    lines.append(
        _line(
            "tr-old",
            t + 2.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-old",
                "tool_name": "bash",
                "content": [{"type": "text", "text": "init ok"}],
                "provider_payload": {"duration_s": 0.3},
            },
        )
    )
    lines.append(
        _line(
            "ans-old",
            t + 5.0,
            "message",
            {"role": "assistant", "content": [{"type": "text", "text": "Initialized."}]},
        )
    )
    lines.append(
        _line(
            "att-old-end",
            t + 5.5,
            "custom",
            {
                "custom_type": "completion_attention",
                "details": {"anchor": "ans-old", "kind": "closed"},
            },
        )
    )

    # Giant unsettled tail run: 1,100 tool pairs * ~8 KiB -> ~9.0 MiB raw.
    t_live = t + 100.0
    lines.append(
        _line(
            "u-live",
            t_live,
            "message",
            {"role": "user", "content": [{"type": "text", "text": "Coordinate release"}]},
        )
    )
    lines.append(
        _line(
            "att-live-start",
            t_live + 0.1,
            "custom",
            {"custom_type": "attention_started", "details": {"token": "tok-live"}},
        )
    )
    expected_live_ids = ["u-live"]
    pad = "R" * 7800
    for k in range(1100):
        cid = f"lc-{k}"
        ac_id = f"lac-{k}"
        tr_id = f"ltr-{k}"
        lines.append(
            _line(
                ac_id,
                t_live + 1.0 + k * 2.0,
                "message",
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": f"Working {k}"}],
                    "tool_calls": [{"id": cid, "name": "bash", "arguments": {"cmd": f"step {k}"}}],
                },
            )
        )
        lines.append(
            _line(
                tr_id,
                t_live + 2.0 + k * 2.0,
                "message",
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "tool_name": "bash",
                    "content": [{"type": "text", "text": f"res-{k}:{pad}"}],
                    "is_error": False,
                    "provider_payload": {"duration_s": 0.2},
                },
            )
        )
        expected_live_ids.extend([ac_id, tr_id])

    raw_bytes = sum(len(ln) for ln in lines)
    assert raw_bytes > 8_500_000
    (sdir / TRANSCRIPT_FILENAME).write_bytes(b"".join(lines))
    _index_session(tmp_path, sid)

    # 1. Open real ASGI SSE stream with the desktop's exact condensed snapshot query.
    app, _ = _build_app(tmp_path)
    raw_data_lines: list[bytes] = []
    frames: list[dict[str, Any]] = []
    disconnected = asyncio.Event()

    async def _receive() -> dict[str, Any]:
        await disconnected.wait()
        return {"type": "http.disconnect"}

    async def _send(message: MutableMapping[str, Any]) -> None:
        if message["type"] == "http.response.start":
            assert message["status"] == 200
        elif message["type"] == "http.response.body":
            raw_chunk = message.get("body", b"")
            for raw_line in raw_chunk.splitlines():
                if raw_line.startswith(b"data: "):
                    raw_data_lines.append(raw_line)
                    frames.append(json.loads(raw_line[6:].decode("utf-8")))
            if len(frames) >= 2:
                disconnected.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": f"/v1/desktop/sessions/{sid}/events",
        "raw_path": f"/v1/desktop/sessions/{sid}/events".encode("ascii"),
        "query_string": b"open_frame=1&condensed=1&display_mode=by-turn&journal_order=1",
        "headers": [(b"authorization", f"Bearer {TOKEN}".encode("ascii"))],
        "client": ("127.0.0.1", 0),
        "server": ("test", 80),
    }
    sse_task = asyncio.create_task(app(scope, _receive, _send))
    await asyncio.wait_for(disconnected.wait(), timeout=15.0)
    try:
        await asyncio.wait_for(sse_task, timeout=2.0)
    except (TimeoutError, asyncio.CancelledError):
        sse_task.cancel()
        try:
            await sse_task
        except asyncio.CancelledError:
            pass

    assert frames[0]["type"] == "open"
    assert frames[1]["type"] == "snapshot"
    snapshot_record_bytes = len(raw_data_lines[1])
    # Entire SSE `data:` frame (frontend + history + envelope) stays well under 8 MiB!
    assert snapshot_record_bytes <= 2_600_000, f"SSE snapshot too large: {snapshot_record_bytes} B"

    snap_hist = frames[1]["payload"]["history"]
    assert snap_hist["condensed"] is True
    assert snap_hist["condensed_state"] == "indexed"
    assert snap_hist["has_more"] is True
    assert snap_hist["entries"]
    assert snap_hist["entries"][-1]["id"] == expected_live_ids[-1]
    assert snap_hist["next_before_id"] == snap_hist["entries"][0]["id"]
    assert wire_size(snap_hist) <= CONDENSED_SNAPSHOT_MAX_WIRE_BYTES
    # journal_ordinals pruned strictly to surviving items
    assert set(snap_hist["journal_ordinals"]) == {e["id"] for e in snap_hist["entries"]}

    # 2. Walk backward via HTTP GET /history?condensed=1&before_id=... to BOF.
    collected_ids = [e["id"] for e in snap_hist["entries"]]
    collected_seg_keys: set[str] = {s["run_key"] for s in snap_hist["collapsed_segments"]}
    seq_by_id: dict[str, int] = dict(snap_hist["journal_ordinals"])
    cursor = snap_hist["next_before_id"]
    pages_fetched = 0

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        while cursor is not None:
            pages_fetched += 1
            assert pages_fetched <= 10, "backward /history pagination failed to terminate"
            resp = await client.get(
                f"/v1/desktop/sessions/{sid}/history",
                params={
                    "condensed": 1,
                    "before_id": cursor,
                    "display_mode": "by-turn",
                    "journal_order": 1,
                },
                headers=AUTH,
            )
            assert resp.status_code == 200
            page = resp.json()["result"]
            assert page["condensed"] is True
            assert page["condensed_state"] == "indexed"
            assert wire_size(page) <= CONDENSED_HISTORY_MAX_WIRE_BYTES

            cursor_seq = seq_by_id[cursor]
            for row in page["entries"]:
                assert row["journal_seq"] < cursor_seq
                seq_by_id[row["id"]] = row["journal_seq"]
            for seg in page["collapsed_segments"]:
                assert seg["last_seq"] < cursor_seq
                seq_by_id[seg["span_start_id"]] = seg["first_seq"]
                collected_seg_keys.add(seg["run_key"])

            collected_ids = [row["id"] for row in page["entries"]] + collected_ids
            if not page["has_more"]:
                break
            assert page["next_before_id"] is not None
            assert page["next_before_id"] != cursor
            cursor = page["next_before_id"]

    assert pages_fetched >= 2
    assert len(collected_ids) == len(set(collected_ids)), "duplicate rows across pages"
    live_recovered = [
        eid for eid in collected_ids if eid == "u-live" or eid.startswith(("lac-", "ltr-"))
    ]
    assert live_recovered == expected_live_ids
    assert "u-old" in collected_ids and "ans-old" in collected_ids
    assert collected_seg_keys == {"ans-old"}


@pytest.mark.asyncio
async def test_condensed_history_emits_receipt_sender_for_single_receipt_segments_only(
    tmp_path: Path,
) -> None:
    """Real HTTP GET /history?condensed=1 emits receipt_sender on single peer/hub/bridge
    segments and omits it on multi-receipt, tool-bearing, or non-named segments."""
    sid = "c0de00000009"
    sdir = tmp_path / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    t = 1_700_060_000.0
    lines = [
        _line("u-0", t, "message", {"role": "user", "content": [{"type": "text", "text": "Go"}]}),
        _line(
            "ans-0",
            t + 1.0,
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Ready."}],
                "stop_reason": "stop",
            },
        ),
        _line(
            "peer-0",
            t + 2.0,
            "message",
            {
                "kind": "custom",
                "custom_type": "peer_message",
                "details": {
                    "text": "Status?",
                    "sender": {"conversation_name": "Release Bot", "pid": "8801"},
                },
            },
        ),
        _line(
            "nr-0",
            t + 2.5,
            "message",
            {
                "role": "tool",
                "tool_call_id": "cnr-0",
                "tool_name": "no_reply",
                "content": [{"type": "text", "text": ""}],
            },
        ),
        _line(
            "u-1",
            t + 10.0,
            "message",
            {"role": "user", "content": [{"type": "text", "text": "Bridge"}]},
        ),
        _line(
            "ans-1",
            t + 11.0,
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Listening."}],
                "stop_reason": "stop",
            },
        ),
        _line(
            "bridge-1",
            t + 12.0,
            "message",
            {
                "kind": "custom",
                "custom_type": "team_bridge_message",
                "details": {
                    "text": "DM from teammate",
                    "bridge_receipt": {
                        "v": 1,
                        "sender": {"name": "Priya Shah", "kind": "human"},
                        "conversation": {"kind": "dm"},
                    },
                },
            },
        ),
        _line(
            "nr-1",
            t + 12.5,
            "message",
            {
                "role": "tool",
                "tool_call_id": "cnr-1",
                "tool_name": "no_reply",
                "content": [{"type": "text", "text": ""}],
            },
        ),
        _line(
            "u-2",
            t + 20.0,
            "message",
            {"role": "user", "content": [{"type": "text", "text": "Hub"}]},
        ),
        _line(
            "ans-2",
            t + 21.0,
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Standing by."}],
                "stop_reason": "stop",
            },
        ),
        _line(
            "hub-2",
            t + 22.0,
            "message",
            {
                "kind": "custom",
                "custom_type": "hub_message",
                "details": {
                    "body": "Check status",
                    "direction": "to_parent",
                    "label": "Worker 1",
                    "expects_reply": False,
                    "steer": False,
                },
            },
        ),
        _line(
            "nr-2",
            t + 22.5,
            "message",
            {
                "role": "tool",
                "tool_call_id": "cnr-2",
                "tool_name": "no_reply",
                "content": [{"type": "text", "text": ""}],
            },
        ),
        _line(
            "u-3",
            t + 30.0,
            "message",
            {"role": "user", "content": [{"type": "text", "text": "Work"}]},
        ),
        _line(
            "ac-3",
            t + 31.0,
            "message",
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [{"id": "c-3", "name": "bash", "arguments": {"cmd": "ls"}}],
            },
        ),
        _line(
            "tr-3",
            t + 32.0,
            "message",
            {
                "role": "tool",
                "tool_call_id": "c-3",
                "tool_name": "bash",
                "content": [{"type": "text", "text": "ok"}],
                "provider_payload": {"duration_s": 1.2},
            },
        ),
        _line(
            "ans-3",
            t + 33.0,
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Done."}],
                "stop_reason": "stop",
            },
        ),
    ]
    (sdir / TRANSCRIPT_FILENAME).write_bytes(b"".join(lines))
    _index_session(tmp_path, sid)

    app, _ = _build_app(tmp_path)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        default_res = (
            await client.get(f"/v1/desktop/sessions/{sid}/history?condensed=1", headers=AUTH)
        ).json()["result"]
        hidden_res = (
            await client.get(
                f"/v1/desktop/sessions/{sid}/history?condensed=1&hide_cross_session=1",
                headers=AUTH,
            )
        ).json()["result"]

    assert default_res["condensed_state"] == "indexed"
    by_first = {seg["first_id"]: seg for seg in default_res["collapsed_segments"]}
    assert by_first["peer-0"]["receipt_sender"] == "Release Bot"
    assert by_first["bridge-1"]["receipt_sender"] == "Priya Shah"
    assert by_first["hub-2"]["receipt_sender"] == "Worker 1"
    assert "receipt_sender" not in by_first["tool:c-3"]

    by_first_hidden = {seg["first_id"]: seg for seg in hidden_res["collapsed_segments"]}
    assert "peer-0" not in by_first_hidden
    assert by_first_hidden["bridge-1"]["receipt_sender"] == "Priya Shah"
    assert by_first_hidden["hub-2"]["receipt_sender"] == "Worker 1"


@pytest.mark.asyncio
async def test_cold_condensed_history_publishes_journal_order_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cold unindexed condensed /history?condensed=1&journal_order=1 schedules
    singleflight order correction and publishes exact journal_seq coordinates
    for served entries, collapsed segments' span_start_id, and requested
    order_ids without kicking off a redundant second start_refresh."""
    from local_operator.session.runtime.types import JOURNAL_ORDER_EVENT

    sid = "c0de00000010"
    _make_dense_journal(tmp_path, sid, turns=4, tools_per_turn=2)
    app, pool = _build_app(tmp_path)

    release = asyncio.Event()
    refresh_calls: list[str] = []
    original_refresh = ti.start_refresh
    gated_task: asyncio.Task[Any] | None = None

    def _gated_start_refresh(root: Path, session_id: str) -> tuple[asyncio.Task[Any], bool]:
        nonlocal gated_task
        refresh_calls.append(session_id)
        if gated_task is None:

            async def _run() -> Any:
                await release.wait()
                actual, _ = original_refresh(root, session_id)
                return await actual

            gated_task = asyncio.create_task(_run())
        return gated_task, False

    monkeypatch.setattr(ti, "start_refresh", _gated_start_refresh)

    async with pool.session(sid, read=True, allow_draft=True) as bridge:
        sub = bridge.subscribe(journal_order=True)
        legacy = bridge.subscribe(journal_order=False)
        try:
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as client:
                resp = await client.get(
                    f"/v1/desktop/sessions/{sid}/history",
                    params=[
                        ("condensed", "1"),
                        ("limit", "2"),
                        ("journal_order", "1"),
                        ("order_ids", "u-0"),
                    ],
                    headers=AUTH,
                )
            assert resp.status_code == 200
            page = resp.json()["result"]
            assert page["condensed"] is True
            assert page["condensed_state"] == "streaming"
            assert page["journal_order_state"] == "building"
            assert "journal_generation" not in page
            assert all("journal_seq" not in row for row in page["entries"])
            assert page["collapsed_segments"]
            assert all(seg["first_seq"] is None for seg in page["collapsed_segments"])
            assert "u-0" not in {row["id"] for row in page["entries"]}

            correction = bridge._order_correction
            assert correction is not None
            # Let the correction task reach start_refresh, then release it.
            await asyncio.sleep(0)
            assert refresh_calls == [sid], "expected single start_refresh via _order_correction"

            release.set()
            await asyncio.wait_for(asyncio.shield(correction), timeout=5.0)

            queued = await asyncio.wait_for(sub.queue.get(), timeout=2.0)
            assert queued is not None
            frame, _ = queued
            payload = frame["payload"]
            assert payload["type"] == JOURNAL_ORDER_EVENT
            assert payload["journal_generation"]
            assert payload.get("reconcile") is not True

            index = ti.fresh_resident(tmp_path, sid)
            assert index is not None
            assert payload["journal_generation"] == index.journal_generation

            by_id = {row["id"]: row["journal_seq"] for row in payload["rows"]}
            expected_ids = (
                {row["id"] for row in page["entries"]}
                | {seg["span_start_id"] for seg in page["collapsed_segments"]}
                | {"u-0"}
            )
            assert expected_ids <= set(by_id)
            for eid in expected_ids:
                assert by_id[eid] == index.journal_rows[eid]
            # Legacy subscriber without journal_order must never receive the event.
            assert legacy.queue.empty()
            assert sub.queue.empty()
        finally:
            release.set()
            if gated_task is not None and not gated_task.done():
                await gated_task
            bridge.subscribers.pop(sub.id, None)
            bridge.subscribers.pop(legacy.id, None)
    await pool.close()


@pytest.mark.asyncio
async def test_cold_forked_side_conversation_sse_condensed_snapshot_receives_order_correction(
    tmp_path: Path,
) -> None:
    """Real ASGI SSE open on a freshly forked /btw side conversation with
    condensed=1&journal_order=1 streams snapshot (building) followed by
    journal_order_ready placing every inherited entry and collapsed segment
    strictly below first_child_seq."""
    from local_operator.fork import first_child_seq, fork_session
    from local_operator.session.runtime.types import JOURNAL_ORDER_EVENT
    from local_operator.session.side_conversations import SideSnapshot

    parent_sid = "c0de00000011"
    sdir = _make_dense_journal(tmp_path, parent_sid, turns=2, tools_per_turn=2)
    # Mix empty and malformed lines into the parent journal to prove
    # inherited_rows parity with transcript_index ordinals on real forks.
    original_bytes = (sdir / TRANSCRIPT_FILENAME).read_bytes()
    (sdir / TRANSCRIPT_FILENAME).write_bytes(b"\n{not-json\n" + original_bytes)

    child_sid = fork_session(
        tmp_path,
        parent_sid,
        side=SideSnapshot(require_approval=False, cut_entry_id="ans-1"),
    )
    boundary = first_child_seq(tmp_path / "sessions" / child_sid)
    assert boundary is not None and boundary > 0

    app, pool = _build_app(tmp_path)
    frames: list[dict[str, Any]] = []
    got_order = asyncio.Event()
    disconnected = asyncio.Event()

    async def _receive() -> dict[str, Any]:
        await disconnected.wait()
        return {"type": "http.disconnect"}

    async def _send(message: MutableMapping[str, Any]) -> None:
        if message["type"] == "http.response.start":
            assert message["status"] == 200
        elif message["type"] == "http.response.body":
            for raw_line in message.get("body", b"").splitlines():
                if raw_line.startswith(b"data: "):
                    frame = json.loads(raw_line[6:].decode("utf-8"))
                    frames.append(frame)
                    if (
                        frame.get("type") == "event"
                        and frame.get("payload", {}).get("type") == JOURNAL_ORDER_EVENT
                    ):
                        got_order.set()
                        disconnected.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": f"/v1/desktop/sessions/{child_sid}/events",
        "raw_path": f"/v1/desktop/sessions/{child_sid}/events".encode("ascii"),
        "query_string": b"open_frame=1&condensed=1&display_mode=by-turn&journal_order=1",
        "headers": [(b"authorization", f"Bearer {TOKEN}".encode("ascii"))],
        "client": ("127.0.0.1", 0),
        "server": ("test", 80),
    }
    sse_task = asyncio.create_task(app(scope, _receive, _send))
    try:
        await asyncio.wait_for(got_order.wait(), timeout=10.0)
    finally:
        disconnected.set()
        try:
            await asyncio.wait_for(sse_task, timeout=2.0)
        except (TimeoutError, asyncio.CancelledError):
            sse_task.cancel()
            try:
                await sse_task
            except asyncio.CancelledError:
                pass
        await pool.close()

    snap_frames = [f for f in frames if f.get("type") == "snapshot"]
    assert len(snap_frames) == 1
    snap_hist = snap_frames[0]["payload"]["history"]
    assert snap_hist["condensed"] is True
    assert snap_hist["condensed_state"] == "streaming"
    assert snap_hist["journal_order_state"] == "building"
    assert snap_hist["entries"]
    assert snap_hist["collapsed_segments"]

    order_frames = [
        f["payload"]
        for f in frames
        if f.get("type") == "event" and f.get("payload", {}).get("type") == JOURNAL_ORDER_EVENT
    ]
    assert len(order_frames) == 1
    correction = order_frames[0]
    assert correction["journal_generation"]
    assert correction.get("reconcile") is not True

    index = ti.fresh_resident(tmp_path, child_sid)
    assert index is not None
    assert index.scan.rows == boundary

    by_id = {row["id"]: row["journal_seq"] for row in correction["rows"]}
    for entry in snap_hist["entries"]:
        assert by_id[entry["id"]] == index.journal_rows[entry["id"]]
        assert by_id[entry["id"]] < boundary
    for seg in snap_hist["collapsed_segments"]:
        start_id = seg["span_start_id"]
        assert by_id[start_id] == index.journal_rows[start_id]
        assert by_id[start_id] < boundary


@pytest.mark.asyncio
async def test_condensed_order_correction_edge_cases_and_no_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify overflow reconcile, source_signature=None fallback, absent draft,
    journal_order=False, already-ready/append-prefix hybrid, and _closing."""
    from local_operator.server.utils import desktop_sessions as ds_utils
    from local_operator.session.condensed_reader import CondensedPageResult
    from local_operator.session.runtime.types import JOURNAL_ORDER_EVENT

    # 1. journal_order=False: omits journal_order_state, no _order_correction,
    #    still warms index via start_refresh.
    sid_no_order = "c0de00000012"
    _make_dense_journal(tmp_path, sid_no_order, turns=2, tools_per_turn=2)
    refresh_calls: list[str] = []
    original_refresh = ti.start_refresh

    def _recording_refresh(root: Path, session_id: str) -> tuple[asyncio.Task[Any], bool]:
        refresh_calls.append(session_id)
        return original_refresh(root, session_id)

    monkeypatch.setattr(ti, "start_refresh", _recording_refresh)
    _, pool = _build_app(tmp_path)
    async with pool.session(sid_no_order, read=True, allow_draft=True) as bridge:
        res = await bridge.history(condensed=True, journal_order=False)
        assert "journal_order_state" not in res
        assert bridge._order_correction is None
        assert bridge._order_pending == {}
        assert refresh_calls == [sid_no_order]
        # Let background refresh finish cleanly before closing pool.
        task, _ = original_refresh(tmp_path, sid_no_order)
        await asyncio.wait_for(asyncio.shield(task), timeout=5.0)

    # 2. Already indexed (journal_order_state="ready"): no correction scheduled,
    #    no JOURNAL_ORDER_EVENT published.
    sid_ready = "c0de00000013"
    _make_dense_journal(tmp_path, sid_ready, turns=2, tools_per_turn=2)
    _index_session(tmp_path, sid_ready)
    refresh_calls.clear()
    async with pool.session(sid_ready, read=True, allow_draft=True) as bridge:
        sub = bridge.subscribe(journal_order=True)
        try:
            res = await bridge.history(condensed=True, journal_order=True)
            assert res["journal_order_state"] == "ready"
            assert res["journal_generation"]
            assert bridge._order_correction is None
            assert bridge._order_pending == {}
            assert refresh_calls == []
            assert sub.queue.empty()
        finally:
            bridge.subscribers.pop(sub.id, None)

    # 3. Append-prefix hybrid (journal_order_state="ready" + needs_index_refresh=True):
    #    keeps "ready" without scheduling _order_correction, still calls start_refresh.
    refresh_calls.clear()
    with (tmp_path / "sessions" / sid_ready / TRANSCRIPT_FILENAME).open("ab") as handle:
        handle.write(
            _line(
                "u-appended",
                1_700_005_000.0,
                "message",
                {"role": "user", "content": [{"type": "text", "text": "Appended"}]},
            )
        )
    async with pool.session(sid_ready, read=True, allow_draft=True) as bridge:
        res = await bridge.history(condensed=True, journal_order=True)
        assert res["condensed_state"] == "indexed"
        assert res["journal_order_state"] == "ready"
        assert bridge._order_correction is None
        assert refresh_calls == [sid_ready]
        task, _ = original_refresh(tmp_path, sid_ready)
        await asyncio.wait_for(asyncio.shield(task), timeout=5.0)

    # 4. _closing=True before _condensed_history finishes: no _order_pending,
    #    no _order_correction, no start_refresh, no published events.
    sid_closing = "c0de00000014"
    _make_dense_journal(tmp_path, sid_closing, turns=1, tools_per_turn=2)
    refresh_calls.clear()
    async with pool.session(sid_closing, read=True, allow_draft=True) as bridge:
        sub = bridge.subscribe(journal_order=True)
        try:
            bridge._closing = True
            res = await bridge.history(condensed=True, journal_order=True)
            assert res["journal_order_state"] == "building"
            assert bridge._order_correction is None
            assert bridge._order_pending == {}
            assert refresh_calls == []
            assert sub.queue.empty()
        finally:
            bridge._closing = False
            bridge.subscribers.pop(sub.id, None)

    # 4b. _closing flipped to True mid-flight while _order_correction awaits
    #     start_refresh: publishes zero JOURNAL_ORDER_EVENTs.
    sid_mid_close = "c0de00000018"
    _make_dense_journal(tmp_path, sid_mid_close, turns=1, tools_per_turn=1)
    gate = asyncio.Event()
    entered = asyncio.Event()

    async def _gated_mid_refresh() -> Any:
        entered.set()
        await gate.wait()
        actual, _ = original_refresh(tmp_path, sid_mid_close)
        return await actual

    mid_task = asyncio.create_task(_gated_mid_refresh())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ti, "start_refresh", lambda _r, _s: (mid_task, False))
        async with pool.session(sid_mid_close, read=True, allow_draft=True) as bridge:
            sub = bridge.subscribe(journal_order=True)
            try:
                res = await bridge.history(condensed=True, journal_order=True)
                assert res["journal_order_state"] == "building"
                correction = bridge._order_correction
                assert correction is not None
                await asyncio.wait_for(entered.wait(), timeout=2.0)
                bridge._closing = True
                gate.set()
                await asyncio.wait_for(asyncio.shield(correction), timeout=5.0)
                assert sub.queue.empty()
            finally:
                gate.set()
                if not mid_task.done():
                    await mid_task
                bridge._closing = False
                bridge.subscribers.pop(sub.id, None)

    # 5. Absent draft session (source_absent=True, source_signature=None):
    #    answers "unavailable" and does not arm _order_correction or reconcile loop.
    from local_operator.session.retention import DESKTOP_MARKER_NAME

    sid_absent = "c0de00000015"
    absent_dir = tmp_path / "sessions" / sid_absent
    absent_dir.mkdir(parents=True, exist_ok=True)
    (absent_dir / DESKTOP_MARKER_NAME).write_text(
        json.dumps({"cwd": str(tmp_path)}), encoding="utf-8"
    )
    refresh_calls.clear()
    async with pool.session(sid_absent, read=True, allow_draft=True) as bridge:
        sub = bridge.subscribe(journal_order=True)
        try:
            res = await bridge.history(condensed=True, journal_order=True)
            assert res["journal_order_state"] == "unavailable"
            assert bridge._order_correction is None
            assert bridge._order_pending == {}
            assert refresh_calls == []
            assert sub.queue.empty()
        finally:
            bridge.subscribers.pop(sub.id, None)

    # 6. Raced streaming read (source_signature=None, source_absent=False):
    #    answers "unavailable" (never "building") and publishes reconcile: True.
    sid_raced = "c0de00000016"
    _make_dense_journal(tmp_path, sid_raced, turns=1, tools_per_turn=1)
    raced_result = CondensedPageResult(
        entries=[{"id": "u-0", "ts": 1.0, "type": "message", "payload": {"role": "user"}}],
        collapsed_segments=[{"span_start_id": "ac-0-0", "first_seq": None}],
        has_more=False,
        cursor_missing=False,
        has_newer=None,
        next_before_id="u-0",
        condensed_state="streaming",
        journal_order_state="building",
        needs_index_refresh=True,
        source_signature=None,
        source_is_plain=True,
        source_absent=False,
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ds_utils, "read_condensed_page", lambda *_a, **_kw: raced_result)
        async with pool.session(sid_raced, read=True, allow_draft=True) as bridge:
            sub = bridge.subscribe(journal_order=True)
            try:
                res = await bridge.history(condensed=True, journal_order=True)
                assert res["journal_order_state"] == "unavailable"
                correction = bridge._order_correction
                assert correction is not None
                await asyncio.wait_for(asyncio.shield(correction), timeout=5.0)
                queued = await asyncio.wait_for(sub.queue.get(), timeout=2.0)
                assert queued is not None
                frame, _ = queued
                assert frame["payload"] == {"type": JOURNAL_ORDER_EVENT, "reconcile": True}
            finally:
                bridge.subscribers.pop(sub.id, None)

    # 7. Overflow (> 4096 pending items): clears _order_pending, publishes
    #    reconcile: True, and still warms the index via start_refresh.
    sid_overflow = "c0de00000017"
    _make_dense_journal(tmp_path, sid_overflow, turns=1, tools_per_turn=1)
    refresh_calls.clear()
    async with pool.session(sid_overflow, read=True, allow_draft=True) as bridge:
        sub = bridge.subscribe(journal_order=True)
        try:
            for idx in range(4096):
                bridge._order_pending[f"pre-{idx}"] = ({"id": f"pre-{idx}"}, (1, 1, 1.0))
            res = await bridge.history(condensed=True, journal_order=True)
            assert res["journal_order_state"] == "building"
            assert bridge._order_pending == {}
            assert bridge._order_correction is None
            assert refresh_calls == [sid_overflow]
            queued = await asyncio.wait_for(sub.queue.get(), timeout=2.0)
            assert queued is not None
            frame, _ = queued
            assert frame["payload"] == {"type": JOURNAL_ORDER_EVENT, "reconcile": True}
            task, _ = original_refresh(tmp_path, sid_overflow)
            await asyncio.wait_for(asyncio.shield(task), timeout=5.0)
        finally:
            bridge.subscribers.pop(sub.id, None)

    await pool.close()


@pytest.mark.asyncio
async def test_archived_condensed_and_forked_side_session_skip_correction_and_reconcile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Archived (compressed) sessions and freshly forked /btw children of
    archived parents have no plain transcript.jsonl on disk: condensed reads
    with journal_order=1 must answer unavailable with zero _order_correction
    tasks, zero reconcile: True events, and zero start_refresh calls."""
    from local_operator.fork import fork_session
    from local_operator.session import compression
    from local_operator.session.runtime.types import JOURNAL_ORDER_EVENT
    from local_operator.session.side_conversations import SideSnapshot

    arch_sid = "c0de00000019"
    arch_dir = _make_dense_journal(tmp_path, arch_sid, turns=2, tools_per_turn=2)
    outcome = compression.compress_session(arch_dir)
    assert outcome.status == "compressed", outcome
    assert not (arch_dir / TRANSCRIPT_FILENAME).exists()

    # Fork a /btw side conversation directly from the archived parent (no
    # exclude_entry_ids -> fork_session copies the compressed archive verbatim).
    child_sid = fork_session(
        tmp_path,
        arch_sid,
        side=SideSnapshot(require_approval=False, cut_entry_id="ans-1"),
    )
    child_dir = tmp_path / "sessions" / child_sid
    assert not (child_dir / TRANSCRIPT_FILENAME).exists()

    refresh_calls: list[str] = []
    original_refresh = ti.start_refresh

    def _recording_refresh(root: Path, session_id: str) -> tuple[asyncio.Task[Any], bool]:
        refresh_calls.append(session_id)
        return original_refresh(root, session_id)

    monkeypatch.setattr(ti, "start_refresh", _recording_refresh)

    app, pool = _build_app(tmp_path)

    # 1. Real ASGI SSE open on the archived session followed by repeated
    #    /history?condensed=1&journal_order=1 reads (simulating client polling).
    frames: list[dict[str, Any]] = []
    got_snapshot = asyncio.Event()
    disconnected = asyncio.Event()

    async def _receive() -> dict[str, Any]:
        await disconnected.wait()
        return {"type": "http.disconnect"}

    async def _send(message: MutableMapping[str, Any]) -> None:
        if message["type"] == "http.response.start":
            assert message["status"] == 200
        elif message["type"] == "http.response.body":
            for raw_line in message.get("body", b"").splitlines():
                if raw_line.startswith(b"data: "):
                    frame = json.loads(raw_line[6:].decode("utf-8"))
                    frames.append(frame)
                    if frame.get("type") == "snapshot":
                        got_snapshot.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": f"/v1/desktop/sessions/{arch_sid}/events",
        "raw_path": f"/v1/desktop/sessions/{arch_sid}/events".encode("ascii"),
        "query_string": b"open_frame=1&condensed=1&display_mode=by-turn&journal_order=1",
        "headers": [(b"authorization", f"Bearer {TOKEN}".encode("ascii"))],
        "client": ("127.0.0.1", 0),
        "server": ("test", 80),
    }
    sse_task = asyncio.create_task(app(scope, _receive, _send))
    try:
        await asyncio.wait_for(got_snapshot.wait(), timeout=10.0)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            for _ in range(2):
                follow = await client.get(
                    f"/v1/desktop/sessions/{arch_sid}/history",
                    params={"condensed": 1, "journal_order": 1},
                    headers=AUTH,
                )
                assert follow.status_code == 200
                body = follow.json()["result"]
                assert body["condensed_state"] == "streaming"
                assert body["journal_order_state"] == "unavailable"
                assert body["entries"]
                assert body["collapsed_segments"]
            no_order = await client.get(
                f"/v1/desktop/sessions/{arch_sid}/history",
                params={"condensed": 1, "journal_order": 0},
                headers=AUTH,
            )
            assert no_order.status_code == 200
            assert "journal_order_state" not in no_order.json()["result"]
        await asyncio.sleep(0.05)
        arch_bridge = pool.bridges.get(arch_sid)
        assert arch_bridge is not None
        assert arch_bridge._order_correction is None
        assert arch_bridge._order_pending == {}
    finally:
        disconnected.set()
        try:
            await asyncio.wait_for(sse_task, timeout=2.0)
        except (TimeoutError, asyncio.CancelledError):
            sse_task.cancel()
            try:
                await sse_task
            except asyncio.CancelledError:
                pass

    snap_frames = [f for f in frames if f.get("type") == "snapshot"]
    assert len(snap_frames) == 1
    snap_hist = snap_frames[0]["payload"]["history"]
    assert snap_hist["condensed_state"] == "streaming"
    assert snap_hist["journal_order_state"] == "unavailable"
    assert snap_hist["entries"]
    assert snap_hist["collapsed_segments"]
    order_events = [
        f
        for f in frames
        if f.get("type") == "event" and f.get("payload", {}).get("type") == JOURNAL_ORDER_EVENT
    ]
    assert order_events == []

    # 2. Freshly forked /btw side conversation of the archived parent:
    #    identical unavailable contract, zero correction / reconcile / refresh.
    async with pool.session(child_sid, read=True, allow_draft=True) as child_bridge:
        sub = child_bridge.subscribe(journal_order=True)
        try:
            for _ in range(2):
                res = await child_bridge.history(condensed=True, journal_order=True)
                assert res["condensed_state"] == "streaming"
                assert res["journal_order_state"] == "unavailable"
                assert res["entries"]
                assert res["collapsed_segments"]
            await asyncio.sleep(0.05)
            assert child_bridge._order_correction is None
            assert child_bridge._order_pending == {}
            assert sub.queue.empty()
        finally:
            child_bridge.subscribers.pop(sub.id, None)

    assert refresh_calls == []
    await pool.close()


@pytest.mark.asyncio
async def test_condensed_fire_and_forget_refresh_retrieves_task_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fire-and-forget index warming uses arm_refresh so a failed refresh task
    does not log 'Task exception was never retrieved' at GC."""
    import gc

    sid = "c0de0000001a"
    _make_dense_journal(tmp_path, sid, turns=1, tools_per_turn=1)

    loop = asyncio.get_running_loop()
    unhandled: list[dict[str, Any]] = []
    previous_handler = loop.get_exception_handler()

    def _capture_exception(_loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        unhandled.append(context)

    def _failing_start_refresh(_root: Path, _session_id: str) -> tuple[asyncio.Task[Any], bool]:
        async def _boom() -> None:
            raise RuntimeError("synthetic condensed refresh failure")

        return asyncio.create_task(_boom()), True

    monkeypatch.setattr(ti, "start_refresh", _failing_start_refresh)
    loop.set_exception_handler(_capture_exception)
    _, pool = _build_app(tmp_path)
    try:
        async with pool.session(sid, read=True, allow_draft=True) as bridge:
            res = await bridge.history(condensed=True, journal_order=False)
            assert res["condensed_state"] == "streaming"
        await asyncio.sleep(0.05)
        gc.collect()
        assert unhandled == []
    finally:
        loop.set_exception_handler(previous_handler)
        await pool.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_custom_type", [["peer_message"], {"t": "peer_message"}])
async def test_malformed_custom_type_replay_hole_serves_200_via_fallback(
    tmp_path: Path, bad_custom_type: Any
) -> None:
    """Review round 1 (#5268): an adjacent same-id replay whose ``custom_type`` is an
    unhashable list/object leaves a ``nodes`` hole the replay witness must REJECT
    without raising, so ``/history`` keeps answering 200 via the cold fallback
    (it returned 500 when the frozenset membership test raised ``TypeError``)."""
    sid = "c0de0000ad05"
    sdir = _make_dense_journal(tmp_path, sid, turns=3, tools_per_turn=3, unsettled_tail=True)
    journal = sdir / TRANSCRIPT_FILENAME
    lines = journal.read_bytes().splitlines(keepends=True)
    prev_ts = float(json.loads(lines[-2])["ts"])
    card = {
        "id": "peer-bad-ct",
        "ts": prev_ts + 0.25,
        "type": "message",
        "payload": {"kind": "custom", "custom_type": bad_custom_type, "details": {"body": "x"}},
    }
    twin = {**card, "ts": prev_ts + 0.75}
    raw = [(json.dumps(o) + "\n").encode("utf-8") for o in (card, twin)]
    journal.write_bytes(b"".join(lines[:-1] + raw + lines[-1:]))
    _index_session(tmp_path, sid)
    app, pool = _build_app(tmp_path)
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get(
                f"/v1/desktop/sessions/{sid}/history?condensed=1&journal_order=1", headers=AUTH
            )
        assert resp.status_code == 200
        res = resp.json()["result"]
        assert res["condensed_state"] == "streaming"
        assert "peer-bad-ct" in [e["id"] for e in res["entries"]]
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_history_binds_the_bridges_snapshot_lane_for_its_page_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``/history``'s condensed read must not fall to ``open_io``'s unbound lane.

    ``DesktopSessions.session`` lends the snapshot lane to ``acquire`` only, so
    the route body used to reach ``open_io.offload(read_condensed_page, ...)``
    with no worker bound: the asyncio default executor, one journal
    ``json.loads`` per concurrent open sharing the GIL with the event loop.
    """
    from local_operator.server.utils import desktop_sessions as module
    from local_operator.session import open_io

    sid = "c0de00000077"
    _make_dense_journal(tmp_path, sid, turns=2)
    bridge = DesktopSessionBridge(tmp_path, sid, str(tmp_path))
    bound: list[object] = []
    real = module.read_condensed_page

    def spy(*args: Any, **kwargs: Any) -> Any:
        bound.append(open_io._worker.get())
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "read_condensed_page", spy)
    page = await bridge.history(condensed=True, limit=1)
    assert page["condensed"] is True
    assert bound and bound[0] is bridge._open_worker


@pytest.mark.asyncio
async def test_condensed_page_cache_serves_quiet_reopen_and_invalidates_on_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A quiet re-open costs a dict lookup; an append misses the source witness."""
    from local_operator.server.utils import desktop_sessions as module

    sid = "c0de00000078"
    _make_dense_journal(tmp_path, sid, turns=4, tools_per_turn=2)
    _index_session(tmp_path, sid)
    calls = 0
    real = module.read_condensed_page

    def spy(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "read_condensed_page", spy)
    bridge = DesktopSessionBridge(tmp_path, sid, str(tmp_path))
    first = await bridge.history(condensed=True, limit=2)
    second = await bridge.history(condensed=True, limit=2)
    assert first["condensed_state"] == "indexed"
    assert first["entries"] == second["entries"]
    assert calls == 1, "quiet re-open is served from the assembled-page cache"

    with (tmp_path / "sessions" / sid / TRANSCRIPT_FILENAME).open("ab") as fh:
        fh.write(
            _line(
                "late-reopen",
                1_700_000_900.0,
                "message",
                {"role": "assistant", "content": [{"type": "text", "text": "late"}]},
            )
        )
    await bridge.history(condensed=True, limit=2)
    assert calls == 2, "an appended journal row changes the witness and misses"


def _dense_turn_lines(turn_no: int, *, tools_per_turn: int = 2) -> list[bytes]:
    """One journal turn matching ``_make_dense_journal``'s shape (without trailing newline join)."""
    t = 1_700_000_000.0 + turn_no * 100.0
    lines: list[bytes] = [
        _line(
            f"u-{turn_no}",
            t,
            "message",
            {"role": "user", "content": [{"type": "text", "text": f"Prompt {turn_no}"}]},
        ),
        _line(
            f"att-s-{turn_no}",
            t + 0.1,
            "custom",
            {"custom_type": "attention_started", "details": {"turn": turn_no}},
        ),
    ]
    for k in range(tools_per_turn):
        cid = f"c-{turn_no}-{k}"
        lines.append(
            _line(
                f"ac-{turn_no}-{k}",
                t + 1.0 + k * 2.0,
                "message",
                {
                    "role": "assistant",
                    "content": [],
                    "tool_calls": [
                        {"id": cid, "name": "bash", "arguments": {"op": "run", "cmd": f"cmd {k}"}}
                    ],
                },
            )
        )
        lines.append(
            _line(
                f"tr-{turn_no}-{k}",
                t + 2.0 + k * 2.0,
                "message",
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "tool_name": "bash",
                    "content": [{"type": "text", "text": f"result {turn_no}-{k}"}],
                    "is_error": False,
                    "provider_payload": {"duration_s": 1.5},
                },
            )
        )
    lines.append(
        _line(
            f"ans-{turn_no}",
            t + 60.0,
            "message",
            {"role": "assistant", "content": [{"type": "text", "text": f"Answer {turn_no}"}]},
        )
    )
    lines.append(
        _line(
            f"att-e-{turn_no}",
            t + 60.5,
            "custom",
            {
                "custom_type": "completion_attention",
                "details": {"anchor": f"ans-{turn_no}", "kind": "closed"},
            },
        )
    )
    return lines


def _append_dense_turn(root: Path, sid: str, turn_no: int, *, tools_per_turn: int = 2) -> int:
    lines = _dense_turn_lines(turn_no, tools_per_turn=tools_per_turn)
    with (root / "sessions" / sid / TRANSCRIPT_FILENAME).open("ab") as fh:
        fh.write(b"".join(lines))
    return len(lines)


def _entry_texts(page: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for row in page["entries"]:
        payload = row.get("payload")
        content = payload.get("content") if isinstance(payload, dict) else None
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    out.append(part["text"])
    return out


@pytest.mark.asyncio
async def test_append_incremental_reuses_cached_older_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An append-only move reuses the cached page's older runs and rebuilds only the newest."""
    from local_operator.session import condensed_page_cache as condensed_cache
    from local_operator.session import condensed_reader

    condensed_cache.reset_condensed_page_cache()
    sid = "c0de0000c001"
    _make_dense_journal(tmp_path, sid, turns=4, tools_per_turn=2)
    _index_session(tmp_path, sid)
    bridge = DesktopSessionBridge(tmp_path, sid, str(tmp_path))
    first = await bridge.history(condensed=True, limit=12, journal_order=True)
    assert first["condensed_state"] == "indexed"
    assert "ans-3" in [row["id"] for row in first["entries"]]

    appended_rows = _append_dense_turn(tmp_path, sid, 9, tools_per_turn=2)
    calls: list[int] = []
    real_partition = condensed_reader._partition_entries_into_runs

    def spy_partition(entries: Any, **kwargs: Any) -> Any:
        calls.append(len(entries))
        return real_partition(entries, **kwargs)

    monkeypatch.setattr(condensed_reader, "_partition_entries_into_runs", spy_partition)
    second = await bridge.history(condensed=True, limit=12, journal_order=True)
    # Only the appended newest run(s) were partitioned -- never the cached older runs.
    assert calls == [appended_rows], calls
    ids = [row["id"] for row in second["entries"]]
    assert "ans-9" in ids and "ans-3" in ids

    # Byte-identical to a full rebuild at the same witness.
    ti._reset_for_tests()
    index_read_model.reset_for_tests()
    fresh = condensed_reader.read_condensed_page(
        tmp_path / "sessions" / sid,
        limit_turns=12,
        live=False,
        session_id=sid,
        journal_order=True,
    )
    assert second["entries"] == fresh.entries
    assert second["collapsed_segments"] == fresh.collapsed_segments
    assert second["has_more"] == fresh.has_more
    assert second["next_before_id"] == fresh.next_before_id
    assert second["condensed_state"] == fresh.condensed_state
    assert second["journal_ordinals"] == fresh.journal_ordinals

    # A repeated stale open serves the cached extension with no partition work.
    calls.clear()
    third = await bridge.history(condensed=True, limit=12, journal_order=True)
    assert calls == []
    assert third["entries"] == second["entries"]
    assert third["collapsed_segments"] == second["collapsed_segments"]
    assert third["next_before_id"] == second["next_before_id"]


@pytest.mark.asyncio
async def test_non_append_moves_rebuild_and_never_serve_stale_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Edit, rewind/truncate and branch (new inode) all fail the append witness and rebuild."""
    from local_operator.session import condensed_page_cache as condensed_cache
    from local_operator.session import condensed_reader

    condensed_cache.reset_condensed_page_cache()
    sid = "c0de0000c002"
    sdir = _make_dense_journal(tmp_path, sid, turns=4, tools_per_turn=2)
    _index_session(tmp_path, sid)
    journal = sdir / TRANSCRIPT_FILENAME
    bridge = DesktopSessionBridge(tmp_path, sid, str(tmp_path))
    first = await bridge.history(condensed=True, limit=12, journal_order=True)
    original = journal.read_bytes()
    assert "Answer 2" in _entry_texts(first)

    calls: list[int] = []
    real_partition = condensed_reader._partition_entries_into_runs

    def spy_partition(entries: Any, **kwargs: Any) -> Any:
        calls.append(len(entries))
        return real_partition(entries, **kwargs)

    monkeypatch.setattr(condensed_reader, "_partition_entries_into_runs", spy_partition)

    # 1. EDIT an older row in place (same inode, same length) + append: the anchor
    # digest fails, so the full rebuild serves the edited text, never the cached rows.
    edited = original.replace(b"Answer 2", b"Edited 2")
    assert edited != original and len(edited) == len(original)
    journal.write_bytes(edited)
    appended_rows = _append_dense_turn(tmp_path, sid, 9, tools_per_turn=2)
    second = await bridge.history(condensed=True, limit=12, journal_order=True)
    assert calls and max(calls) > appended_rows, "an edit must trigger the full rebuild"
    texts = _entry_texts(second)
    assert "Edited 2" in texts and "Answer 2" not in texts
    assert "ans-9" in [row["id"] for row in second["entries"]]

    # 2. REWIND: truncate back before the appended turn. The stale page must not
    # be served; the reader rebuilds from what is on disk.
    journal.write_bytes(edited)
    third = await bridge.history(condensed=True, limit=12, journal_order=True)
    ids = [row["id"] for row in third["entries"]]
    assert "ans-9" not in ids
    assert "Edited 2" in _entry_texts(third)

    # 3. BRANCH/compaction: replace the journal with a new inode carrying a new
    # turn. The anchor's inode witness fails and the new content is served.
    replaced = original + b"".join(_dense_turn_lines(10, tools_per_turn=1))
    tmp_journal = sdir / "transcript.jsonl.branch"
    tmp_journal.write_bytes(replaced)
    os.replace(tmp_journal, journal)
    fourth = await bridge.history(condensed=True, limit=12, journal_order=True)
    texts = _entry_texts(fourth)
    assert "Answer 10" in texts
    assert "Answer 2" in texts and "Edited 2" not in texts


@pytest.mark.asyncio
async def test_append_anchor_witness_mismatch_never_serves_stale_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A same-size rewrite with restored mtime still fails the anchor digest and rebuilds."""
    from local_operator.session import condensed_page_cache as condensed_cache
    from local_operator.session import condensed_reader

    condensed_cache.reset_condensed_page_cache()
    sid = "c0de0000c003"
    sdir = _make_dense_journal(tmp_path, sid, turns=4, tools_per_turn=2)
    _index_session(tmp_path, sid)
    journal = sdir / TRANSCRIPT_FILENAME
    bridge = DesktopSessionBridge(tmp_path, sid, str(tmp_path))
    await bridge.history(condensed=True, limit=12, journal_order=True)
    _append_dense_turn(tmp_path, sid, 9, tools_per_turn=2)
    second = await bridge.history(condensed=True, limit=12, journal_order=True)
    assert "ans-9" in [row["id"] for row in second["entries"]]

    # Tamper an EARLIER row inside the cached page's anchored suffix, keeping the
    # exact size and restoring mtime so the file signature looks unchanged. Only
    # the anchor digest can catch this; the tail-row witness alone would not.
    before_stat = journal.stat()
    data = journal.read_bytes()
    tampered = data.replace(b"Answer 2", b"Edited 2")
    assert tampered != data and len(tampered) == len(data)
    journal.write_bytes(tampered)
    os.utime(journal, ns=(before_stat.st_atime_ns, before_stat.st_mtime_ns))

    calls: list[int] = []
    real_partition = condensed_reader._partition_entries_into_runs

    def spy_partition(entries: Any, **kwargs: Any) -> Any:
        calls.append(len(entries))
        return real_partition(entries, **kwargs)

    monkeypatch.setattr(condensed_reader, "_partition_entries_into_runs", spy_partition)
    third = await bridge.history(condensed=True, limit=12, journal_order=True)
    # The full rebuild ran (not the cached unchanged page / incremental path).
    assert calls, "a tampered witness must rebuild, not reuse the cached page"
    texts = _entry_texts(third)
    assert "Edited 2" in texts and "Answer 2" not in texts


@pytest.mark.asyncio
async def test_append_base_locate_is_bounded_on_large_journals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tail-page cache miss never does an unbounded byte pass to find its anchor.

    ``_append_base_for_page`` only accepts a suffix within
    ``_TAIL_ANCHOR_MAX_SUFFIX_BYTES`` of EOF; when the oldest window run lies
    beyond that bound it must answer ``None`` after one bounded locate, not
    fall back to scanning the whole journal on every miss.
    """
    from local_operator.session import condensed_page_cache as condensed_cache
    from local_operator.session import condensed_reader

    condensed_cache.reset_condensed_page_cache()
    sid = "c0de0000d001"
    _make_dense_journal(tmp_path, sid, turns=6, tools_per_turn=2)
    _index_session(tmp_path, sid)

    bound = 1024
    monkeypatch.setattr(condensed_reader, "_TAIL_ANCHOR_MAX_SUFFIX_BYTES", bound)
    windows: list[int | None] = []
    real_locate = condensed_reader._locate_cursor_row_in_bytes

    def spy_locate(
        handle: Any,
        end_of_file: int,
        cursor_id: str,
        window: int | None,
        *,
        want_start: bool = False,
    ) -> int | None:
        windows.append(window)
        return real_locate(handle, end_of_file, cursor_id, window, want_start=want_start)

    monkeypatch.setattr(condensed_reader, "_locate_cursor_row_in_bytes", spy_locate)
    bridge = DesktopSessionBridge(tmp_path, sid, str(tmp_path))
    page = await bridge.history(condensed=True, limit=12, journal_order=True)
    assert page["condensed_state"] == "indexed"
    # The journal is much larger than the 1024-byte bound, so the oldest run's
    # first row is outside it: exactly one bounded locate, and no unbounded one.
    assert windows == [bound], windows
    assert (tmp_path / "sessions" / sid / TRANSCRIPT_FILENAME).stat().st_size > bound


@pytest.mark.asyncio
async def test_streaming_history_cached_by_witness_and_emits_read_size_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A streaming first-paint page is cached by journal witness and times read vs sizing."""
    import time

    from local_operator.server.utils import desktop_sessions as module
    from local_operator.session import condensed_page_cache
    from local_operator.session.attached import AttachedSession
    from local_operator.session.frontend_state import FrontendSessionState

    sid = "a1b2c3d4e5f6"
    sdir = _make_dense_journal(tmp_path, sid, turns=5, tools_per_turn=4, unsettled_tail=True)
    condensed_page_cache.reset_condensed_page_cache()
    bridge = DesktopSessionBridge(tmp_path, sid, str(tmp_path))
    remote = AttachedSession(
        config_dir=tmp_path,
        session_id=sid,
        takeover_factory=module._no_takeover,
        surface="desktop",
    )
    remote._install_frontend(
        FrontendSessionState(session_id=sid, epoch="e-stream", cwd=str(tmp_path), streaming=True)
    )
    bridge.remote = remote
    monkeypatch.setattr(bridge, "_is_tail_live", lambda: True)
    monkeypatch.setattr(bridge, "_schedule_order_correction", lambda *a, **k: False)
    monkeypatch.setattr(ti, "arm_refresh", lambda *a, **k: None)
    marker = sdir / ".session.pid"
    marker.write_text(str(os.getpid()))

    read_kwargs: dict[str, Any] = dict(
        limit=None,
        entry_times=False,
        open_frame=True,
        condensed=True,
        display_mode="by-turn",
        hide_cross_session=False,
        snapshot_budget=True,
        journal_order=True,
        supplements=False,
        diff_bindings=False,
    )
    timing = module.OpenFrameTiming(time.monotonic())
    first = await bridge.history(**read_kwargs, open_timing=timing)
    assert first["condensed_state"] == "streaming"
    assert timing.history_worker_s is not None and timing.history_worker_s >= 0
    assert timing.history_read_s is not None and timing.history_size_s is not None
    assert timing.history_read_s >= 0 and timing.history_size_s >= 0
    assert timing.history_read_s + timing.history_size_s <= timing.history_worker_s + 1e-6
    # The slow-open diagnostics name the state that answered and the read's
    # phase split (streaming page: the time is in the stream phase).
    assert timing.condensed_state == "streaming"
    assert timing.history_select_s is not None and timing.history_assemble_s is not None
    assert timing.history_assemble_cpu_s is not None and timing.history_assemble_cpu_s >= 0
    assert timing.history_stream_s is not None and timing.history_stream_s >= 0
    assert (
        timing.history_select_s + timing.history_assemble_s + timing.history_stream_s
        <= timing.history_read_s + 1e-3
    )

    second_timing = module.OpenFrameTiming(time.monotonic())
    second = await bridge.history(**read_kwargs, open_timing=second_timing)
    assert second["entries"] == first["entries"]
    assert second["next_before_id"] == first["next_before_id"]
    # Same journal witness: cache hit, the worker never ran this time.
    assert second_timing.history_worker_s is None

    with (sdir / TRANSCRIPT_FILENAME).open("ab") as handle:
        handle.write(
            _line(
                "ac-new-tail",
                1_800_000_000.0,
                "message",
                {
                    "role": "assistant",
                    "content": [],
                    "tool_calls": [{"id": "call-new", "name": "bash", "arguments": {"op": "run"}}],
                },
            )
        )
    third_timing = module.OpenFrameTiming(time.monotonic())
    third = await bridge.history(**read_kwargs, open_timing=third_timing)
    assert third_timing.history_worker_s is not None  # append moved the witness
    assert any(row["id"] == "ac-new-tail" for row in third["entries"])


def _condensed_flight_waiters() -> int:
    """How many callers currently await a coalesced condensed read on this loop."""
    from local_operator.session import open_io

    with open_io._flights_lock:
        table = open_io._flights.get(asyncio.get_running_loop())
        return sum(flight.waiters for flight in table.values()) if table else 0


async def _wait_until(predicate: Any, what: str) -> None:
    deadline = time.monotonic() + 10.0
    while not predicate():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        await asyncio.sleep(0.002)


@pytest.mark.asyncio
async def test_concurrent_identical_condensed_opens_share_one_worker_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two opens of the same condensed page at once share ONE worker read.

    Incident 2026-12-30: an aborted switch's retry queued a second identical
    page read behind the first on the bounded lane (30.3 s queue wait). The
    same session + same request key is one read: every concurrent opener gets
    the shared result and the worker runs once; a later quiet re-open is still
    the cache hit with worker-only timing fields None.
    """
    from local_operator.server.utils import desktop_sessions as module
    from local_operator.session import condensed_page_cache, open_io

    condensed_page_cache.reset_condensed_page_cache()
    sid = "c0de0000c0a1"
    _make_dense_journal(tmp_path, sid, turns=4, tools_per_turn=2)
    _index_session(tmp_path, sid)
    entered = threading.Event()
    release = threading.Event()
    calls: list[str] = []
    real = module.read_condensed_page

    def spy(*args: Any, **kwargs: Any) -> Any:
        calls.append("read")
        entered.set()
        assert release.wait(10.0), "test barrier did not release"
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "read_condensed_page", spy)
    bridge = DesktopSessionBridge(tmp_path, sid, str(tmp_path))
    first_timing = module.OpenFrameTiming(time.monotonic())
    first = asyncio.create_task(bridge.history(condensed=True, limit=2, open_timing=first_timing))
    second: asyncio.Task[Any] | None = None
    try:
        await _wait_until(entered.is_set, "the shared read to start")
        second_timing = module.OpenFrameTiming(time.monotonic())
        second = asyncio.create_task(
            bridge.history(condensed=True, limit=2, open_timing=second_timing)
        )
        await _wait_until(lambda: _condensed_flight_waiters() == 2, "the second open to join")
        release.set()
        left, right = await asyncio.gather(first, second)
        assert left["entries"] == right["entries"]
        assert left["condensed_state"] == right["condensed_state"] == "indexed"
        assert calls == ["read"], "concurrent identical opens share one worker read"
        assert _condensed_flight_waiters() == 0, "a finished flight is dropped"
        # Both opens report the shared worker read (the joiner against its own
        # submission: queue wait is clamped at 0 when the worker was already up).
        for timing in (first_timing, second_timing):
            assert timing.history_worker_s is not None and timing.history_worker_s >= 0
            assert timing.history_read_s is not None and timing.history_size_s is not None
            assert timing.offload_queue_s is not None and timing.offload_queue_s >= 0
            assert timing.condensed_state == "indexed"
            assert timing.history_select_s is not None and timing.history_assemble_s is not None
            assert timing.history_assemble_cpu_s is not None and timing.history_assemble_cpu_s >= 0
            assert timing.history_stream_s is not None and timing.history_stream_s >= 0
        assert open_io._flights.get(asyncio.get_running_loop()) in (None, {})
        # A quiet re-open after the flight is a cache hit: no worker, no timings.
        third_timing = module.OpenFrameTiming(time.monotonic())
        third = await bridge.history(condensed=True, limit=2, open_timing=third_timing)
        assert third["entries"] == left["entries"]
        assert third_timing.history_worker_s is None
        assert third_timing.offload_queue_s is None
        assert third_timing.condensed_state == "indexed"
        assert third_timing.history_select_s is None
        assert calls == ["read"]
    finally:
        release.set()
        pending = [task for task in (first, second) if task is not None and not task.done()]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)


@pytest.mark.asyncio
async def test_cancelled_condensed_opens_never_run_a_queued_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retried-then-aborted open must not leave a read waiting on the lane."""
    from local_operator.server.utils import desktop_sessions as module
    from local_operator.server.utils.executors import ServerExecutors
    from local_operator.session import condensed_page_cache, open_io

    condensed_page_cache.reset_condensed_page_cache()
    sid = "c0de0000c0a2"
    _make_dense_journal(tmp_path, sid, turns=4, tools_per_turn=2)
    _index_session(tmp_path, sid)
    executors = ServerExecutors(snapshot_workers=1)
    bridge = DesktopSessionBridge(tmp_path, sid, str(tmp_path), executors=executors)
    real_worker = bridge._open_worker
    submitted: list[int] = []

    async def counting_worker(fn: Any, /, *args: Any, **kwargs: Any) -> Any:
        submitted.append(1)
        return await real_worker(fn, *args, **kwargs)

    setattr(bridge, "_open_worker", counting_worker)
    reads: list[str] = []
    real = module.read_condensed_page

    def spy(*args: Any, **kwargs: Any) -> Any:
        reads.append("read")
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "read_condensed_page", spy)
    busy = threading.Event()
    release = threading.Event()
    first: asyncio.Task[Any] | None = None
    second: asyncio.Task[Any] | None = None
    try:

        def blocker() -> str:
            busy.set()
            assert release.wait(10.0), "test barrier did not release"
            return "blocker"

        with open_io.use_worker(bridge._open_worker):
            gate = asyncio.create_task(open_io.offload(blocker))
            await _wait_until(busy.is_set, "the single snapshot worker to be occupied")
            first = asyncio.create_task(bridge.history(condensed=True, limit=2))
            second = asyncio.create_task(bridge.history(condensed=True, limit=2))
            await _wait_until(
                lambda: len(submitted) >= 2 and _condensed_flight_waiters() == 2,
                "the shared read to be queued behind the busy worker",
            )
            first.cancel()
            second.cancel()
            for task in (first, second):
                with pytest.raises(asyncio.CancelledError):
                    await task
            assert _condensed_flight_waiters() == 0, "no cancelled opener keeps the read alive"
            # Let the flight's cancellation reach the pool queue, then free the
            # lane: a read that was still queued would run right now.
            for _ in range(10):
                await asyncio.sleep(0)
            release.set()
            assert await gate == "blocker"
        await asyncio.sleep(0.1)
        assert reads == [], "cancelled opens must not consume the snapshot lane"
        # The lane still serves a live open afterwards.
        assert (await bridge.history(condensed=True, limit=2))["condensed"] is True
        assert reads == ["read"]
    finally:
        release.set()
        pending = [task for task in (first, second) if task is not None and not task.done()]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        executors.shutdown()


@pytest.mark.asyncio
async def test_archive_only_condensed_flight_key_carries_its_source_witness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An archive-only session coalesces on the ARCHIVE witness, not request args alone.

    There is no plain transcript.jsonl, so the streaming witness is absent; the
    raw flight key must still carry the resolved source's stat so two concurrent
    identical opens cannot merge across an archive replacement.
    """
    from local_operator.session import compression, condensed_page_cache, open_io

    condensed_page_cache.reset_condensed_page_cache()
    sid = "c0de0000c0a3"
    sdir = _make_dense_journal(tmp_path, sid, turns=2, tools_per_turn=2)
    outcome = compression.compress_session(sdir)
    assert outcome.status == "compressed", outcome
    assert not (sdir / TRANSCRIPT_FILENAME).exists()
    archive = compression.archive_path(sdir)
    assert archive is not None

    keys: list[tuple[Any, ...]] = []
    real_coalesced = open_io.offload_coalesced

    async def recording(key: Any, fn: Any, /, *args: Any, **kwargs: Any) -> Any:
        keys.append(key)
        return await real_coalesced(key, fn, *args, **kwargs)

    monkeypatch.setattr(open_io, "offload_coalesced", recording)
    bridge = DesktopSessionBridge(tmp_path, sid, str(tmp_path))
    first = await bridge.history(condensed=True, limit=2)
    second = await bridge.history(condensed=True, limit=2)
    assert first["entries"] == second["entries"]
    assert len(keys) == 2
    assert keys[0][0] == keys[1][0] == "condensed-raw"
    witness = keys[0][2]
    assert isinstance(witness, tuple) and witness[0] == archive.name
    stat = archive.stat()
    assert witness[1:4] == (stat.st_ino, stat.st_size, stat.st_mtime_ns)
    assert keys[1] == keys[0], "same archive witness -> same flight key"

    # Replace the archive (new mtime): the raw flight key must move with it.
    bumped = stat.st_mtime_ns + 1_000_000
    os.utime(archive, ns=(stat.st_atime_ns, bumped))
    assert (await bridge.history(condensed=True, limit=2))["entries"] == first["entries"]
    assert len(keys) == 3
    assert keys[2][0] == "condensed-raw"
    assert keys[2][2] is not None and keys[2][2][3] == bumped
    assert keys[2] != keys[0], "a replaced archive witness must not coalesce with the old one"


@pytest.mark.asyncio
async def test_stale_publication_read_reuses_the_cached_page_as_its_append_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A moved journal finds the page built for its stale publication as an append base.

    ``header(..., prefix_ok=True)`` states the stale publication; the miss asks
    ``append_candidate`` for the cached page and the reader reuses its older
    runs behind the anchor witness -- only the appended run is re-decoded, and
    the stale page is never counted as a hit or served as the answer.
    """
    from local_operator.session import condensed_page_cache as condensed_cache
    from local_operator.session import condensed_reader

    condensed_cache.reset_condensed_page_cache()
    sid = "c0de0000e001"
    _make_dense_journal(tmp_path, sid, turns=4, tools_per_turn=2)
    _index_session(tmp_path, sid)
    bridge = DesktopSessionBridge(tmp_path, sid, str(tmp_path))
    first = await bridge.history(condensed=True, limit=12, journal_order=True)
    assert first["condensed_state"] == "indexed"
    assert "ans-9" not in [row["id"] for row in first["entries"]]

    appended_rows = _append_dense_turn(tmp_path, sid, 9, tools_per_turn=2)
    assert index_read_model.header(tmp_path, sid, prefix_ok=True).state == "stale"
    calls: list[int] = []
    real_partition = condensed_reader._partition_entries_into_runs

    def spy_partition(entries: Any, **kwargs: Any) -> Any:
        calls.append(len(entries))
        return real_partition(entries, **kwargs)

    monkeypatch.setattr(condensed_reader, "_partition_entries_into_runs", spy_partition)
    second = await bridge.history(condensed=True, limit=12, journal_order=True)
    assert calls == [appended_rows], calls  # only the appended run was partitioned
    ids = [row["id"] for row in second["entries"]]
    assert "ans-9" in ids and "ans-3" in ids
    # The stale publication's page was a base, never a cache hit answer.
    assert condensed_cache.condensed_page_cache().hits == 0


@pytest.mark.asyncio
async def test_a_ready_miss_consults_append_candidate_and_never_serves_the_page_directly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ready-head miss: append_candidate is asked, and the cached page is only a base.

    Republishing the same companion for an unchanged journal moves the cache
    witness (the companion file identity) while ``head.state`` stays "ready".
    The miss consults ``append_candidate`` (was stale-only) but a ready head
    never returns the cached page directly (review n2): its journal-order facts
    can predate the companion, so the reader gets only the anchor base and the
    ready companion answers the frame.
    """
    import dataclasses

    from local_operator.server.utils import desktop_sessions as module
    from local_operator.session import condensed_page_cache as condensed_cache

    condensed_cache.reset_condensed_page_cache()
    sid = "c0de0000e002"
    _make_dense_journal(tmp_path, sid, turns=4, tools_per_turn=2)
    _index_session(tmp_path, sid)
    bridge = DesktopSessionBridge(tmp_path, sid, str(tmp_path))
    first = await bridge.history(condensed=True, limit=12, journal_order=True)
    assert first["condensed_state"] == "indexed"
    assert index_read_model.header(tmp_path, sid).state == "ready"

    # White-box: make the cached page carry a stale journal-order fact (the
    # "building" state a page can latch before the companion published).
    cache = condensed_cache.condensed_page_cache()
    key = next(iter(cache._entries))
    value, size = cache._entries[key]
    cache._entries[key] = (
        dataclasses.replace(value, journal_order_state="building", needs_index_refresh=True),
        size,
    )

    companion = index_read_model.header(tmp_path, sid).value
    assert companion is not None
    companion_path = companion.path
    st = companion_path.stat()
    # Bump the companion's mtime only: contents, head and journal unchanged, so
    # the head stays "ready" but the companion-identity witness key changes.
    os.utime(companion_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert index_read_model.header(tmp_path, sid).state == "ready"

    candidates: list[Any] = []
    real_candidate = type(cache).append_candidate

    def spy_candidate(self: Any, request_key: Any) -> Any:
        found = real_candidate(self, request_key)
        candidates.append(found)
        return found

    monkeypatch.setattr(type(cache), "append_candidate", spy_candidate)
    reader_kwargs: list[dict[str, Any]] = []
    real_read = module.read_condensed_page

    def spy_read(*args: Any, **kwargs: Any) -> Any:
        reader_kwargs.append(kwargs)
        return real_read(*args, **kwargs)

    monkeypatch.setattr(module, "read_condensed_page", spy_read)
    second = await bridge.history(condensed=True, limit=12, journal_order=True)
    assert candidates and candidates[0] is not None, "append_candidate was not consulted"
    assert len(reader_kwargs) == 1
    assert reader_kwargs[0].get("append_base") is not None, "the cached anchor was not offered"
    assert (
        reader_kwargs[0].get("append_previous") is None
    ), "a ready head returned the cached page directly (stale journal-order facts)"
    assert second["journal_order_state"] == "ready"
    assert second["entries"] == first["entries"]
    assert second["condensed_state"] == "indexed"
    assert condensed_cache.condensed_page_cache().hits == 0


@pytest.mark.asyncio
async def test_stale_publication_never_serves_the_moved_journals_old_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cached page of a stale publication is never served for a moved journal."""
    from local_operator.session import condensed_page_cache as condensed_cache

    condensed_cache.reset_condensed_page_cache()
    sid = "c0de0000e003"
    _make_dense_journal(tmp_path, sid, turns=4, tools_per_turn=2)
    _index_session(tmp_path, sid)
    bridge = DesktopSessionBridge(tmp_path, sid, str(tmp_path))
    first = await bridge.history(condensed=True, limit=12, journal_order=True)
    assert "ans-3" in [row["id"] for row in first["entries"]]

    _append_dense_turn(tmp_path, sid, 9, tools_per_turn=2)
    second = await bridge.history(condensed=True, limit=12, journal_order=True)
    ids = [row["id"] for row in second["entries"]]
    assert "ans-9" in ids, "the stale publication's cached page was served without the append"
    assert condensed_cache.condensed_page_cache().hits == 0

    # A repeat open of the same stale witness stays correct too (append slot).
    third = await bridge.history(condensed=True, limit=12, journal_order=True)
    assert "ans-9" in [row["id"] for row in third["entries"]]
    assert third["entries"] == second["entries"]


@pytest.mark.asyncio
async def test_condensed_page_sizing_uses_the_wire_bound_without_a_retained_walk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The open path never walks the page's object graph to size the cache entry."""
    from local_operator.server.utils import desktop_sessions as module
    from local_operator.session import condensed_page_cache, page_cache

    sid = "c0de0000e0f1"
    _make_dense_journal(tmp_path, sid, turns=4, tools_per_turn=2)
    _index_session(tmp_path, sid)

    def no_walk(*_args: Any, **_kwargs: Any) -> int:
        raise AssertionError("retained_bytes walked on the open path")

    monkeypatch.setattr(page_cache, "retained_bytes", no_walk)
    bridge = DesktopSessionBridge(tmp_path, sid, str(tmp_path))
    timing = module.OpenFrameTiming(time.monotonic())
    first = await bridge.history(condensed=True, limit=2, open_timing=timing)
    assert first["condensed_state"] == "indexed"
    assert timing.history_size_s is not None and timing.history_size_s >= 0
    assert timing.history_assemble_cpu_s is not None and timing.history_assemble_cpu_s >= 0
    second = await bridge.history(condensed=True, limit=2)
    assert second["entries"] == first["entries"]
    assert condensed_page_cache.condensed_page_cache().hits >= 1


@pytest.mark.asyncio
async def test_switch_mount_snapshot_bounds_condensed_history_to_mount_window(
    tmp_path: Path,
) -> None:
    """The switch-mount snapshot serves the ~80-item mount window with an honest
    ``has_more``/``next_before_id``; the first ``/history`` backfill continues
    immediately above it with no gap and no duplicate."""
    from local_operator.session.condensed_reader import CONDENSED_SNAPSHOT_MAX_ITEMS

    sid = "c0de00000080"
    _make_dense_journal(tmp_path, sid, turns=3, tools_per_turn=60, unsettled_tail=True)
    _index_session(tmp_path, sid)
    app, _ = _build_app(tmp_path)
    base = f"/v1/desktop/sessions/{sid}"
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test", headers=AUTH
    ) as client:
        snap_resp = await client.get(
            f"{base}?open_frame=1&condensed=1&diff_bindings=1&journal_order=1"
        )
        assert snap_resp.status_code == 200, snap_resp.text
        hist = snap_resp.json()["result"]["payload"]["history"]
        entries = hist["entries"]
        segments = hist["collapsed_segments"]
        assert hist["condensed"] is True
        # The snapshot page is the mount window, not the 256 KiB byte budget.
        assert len(entries) + len(segments) == CONDENSED_SNAPSHOT_MAX_ITEMS
        assert hist["has_more"] is True
        # All 80 survivors come from the newest (raw) turn; the two older turns
        # collapsed into segments are left for the backfill.
        expected_tail = ["u-2"] + [item for k in range(60) for item in (f"ac-2-{k}", f"tr-2-{k}")]
        assert [row["id"] for row in entries] == expected_tail[-CONDENSED_SNAPSHOT_MAX_ITEMS:]
        assert hist["next_before_id"] == expected_tail[-CONDENSED_SNAPSHOT_MAX_ITEMS]

        # First backfill (exactly what the client's requestOlder sends) resumes
        # right before the earliest surviving row: no gap, no duplicate.
        pages = []
        cursor = hist["next_before_id"]
        for _ in range(8):
            resp = await client.get(
                base + "/history",
                params={
                    "condensed": 1,
                    "open_frame": 1,
                    "diff_bindings": 1,
                    "display_mode": "by-turn",
                    "limit": 12,
                    "before_id": cursor,
                },
            )
            assert resp.status_code == 200, resp.text
            page = resp.json()["result"]
            pages.append(page)
            if not page["has_more"]:
                break
            cursor = page["next_before_id"]
            assert cursor
        assert pages and pages[0]["entries"], "the backfill returned no older rows"
        seen = {row["id"] for row in entries}
        first_newest = pages[0]["entries"][-1]["id"]
        assert first_newest == expected_tail[-CONDENSED_SNAPSHOT_MAX_ITEMS - 1]
        for page in pages:
            for row in page["entries"]:
                assert row["id"] not in seen, f"duplicate backfill row {row['id']}"
                seen.add(row["id"])
            for seg in page["collapsed_segments"]:
                assert seg["span_start_id"] not in seen
                seen.add(seg["span_start_id"])
        assert pages[-1]["has_more"] is False
        assert any(row["id"] == "u-0" for page in pages for row in page["entries"]) or any(
            seg["span_start_id"] == "u-0" for page in pages for seg in page["collapsed_segments"]
        )


@pytest.mark.asyncio
async def test_switch_mount_snapshot_raw_open_frame_bounds_to_mount_window(
    tmp_path: Path,
) -> None:
    """A raw ``open_frame=1`` snapshot (no condensed negotiation) is cut to the
    same mount window with an honest head_cut, and paging resumes without gaps."""
    from local_operator.session.open_frame import OPEN_FRAME_SNAPSHOT_MAX_ROWS

    sid = "c0de00000081"
    _make_dense_journal(tmp_path, sid, turns=10, tools_per_turn=6)
    _index_session(tmp_path, sid)
    app, _ = _build_app(tmp_path)
    base = f"/v1/desktop/sessions/{sid}"
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test", headers=AUTH
    ) as client:
        snap_resp = await client.get(f"{base}?open_frame=1")
        assert snap_resp.status_code == 200, snap_resp.text
        hist = snap_resp.json()["result"]["payload"]["history"]
        entries = hist["entries"]
        assert len(entries) == OPEN_FRAME_SNAPSHOT_MAX_ROWS
        assert hist["has_more"] is True
        assert hist["head_cut"] is True
        oldest = entries[0]["id"]
        older = await client.get(
            f"{base}/history",
            params={"open_frame": 1, "limit": OPEN_FRAME_SNAPSHOT_MAX_ROWS, "before_id": oldest},
        )
        assert older.status_code == 200, older.text
        page = older.json()["result"]
        assert page["entries"], "the raw backfill returned no older rows"
        snap_ids = {row["id"] for row in entries}
        older_ids = [row["id"] for row in page["entries"]]
        assert not snap_ids & set(older_ids), "first raw backfill duplicates snapshot rows"
        # The backfill's newest row is the entry immediately older than the cut.
        journal_ids: list[str] = []
        nxt = None
        for _ in range(10):
            params = {"open_frame": 1, "limit": 200}
            if nxt:
                params["before_id"] = nxt
            r = await client.get(f"{base}/history", params=params)
            p = r.json()["result"]
            journal_ids = [row["id"] for row in p["entries"]] + journal_ids
            if not p["has_more"]:
                break
            nxt = p["entries"][0]["id"]
        cut = journal_ids.index(oldest)
        assert older_ids == journal_ids[max(0, cut - len(older_ids)) : cut]
