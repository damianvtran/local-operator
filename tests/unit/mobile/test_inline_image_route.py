"""Relay `/inline-image` byte route and per-phone `image_grid` opt-in filtering."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import shutil
import sys
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from starlette.testclient import TestClient

from local_operator.harness.types import (
    AbortSignal,
    ChatRequest,
    Message,
    StreamAttemptReceipt,
    StreamEndEvent,
    StreamEvent,
    StreamTextDelta,
)
from local_operator.mobile.auth import COOKIE_NAME, sign_cookie
from local_operator.mobile.daemon import (
    MobileDaemon,
    SessionEntry,
    _dial,
    _inline_ui_frame,
    build_app,
)
from local_operator.mobile.projection import durable_inline_ui, read_live_inline_ui
from local_operator.mobile.types import (
    SessionProjection,
    SessionRecord,
    TranscriptEntry,
)
from local_operator.session.inline_ui_text import (
    INLINE_UI_IMAGE_GRID_V1,
    INLINE_UI_V1,
    project_inline_ui,
)
from local_operator.session.retention import DESKTOP_MARKER_NAME
from local_operator.session.runtime.server import RuntimeServer
from local_operator.session.runtime.serving import ServingSessionHandle
from local_operator.session.transcript import Transcript
from local_operator.tools.search_guard import SCRATCHPAD_ENV
from tests.e2e.harness import build_session, text_turn
from tests.unit.mobile.test_inline_ui_relay import _next_projection, _sse_view

PNG = b"\x89PNG\r\n\x1a\n" + b"\x01\x02\x03\x04" * 8


def _utf16_slice(text: str, start: int, end: int) -> str:
    raw = text.encode("utf-16-le")
    return raw[start * 2 : end * 2].decode("utf-16-le")


def _fence(payload: dict[str, Any]) -> str:
    return f"```lop-ui\n{json.dumps(payload, ensure_ascii=False)}\n```"


def _grid_payload() -> dict[str, Any]:
    return {
        "type": "image_grid",
        "title": "Before & after",
        "columns": 2,
        "images": [
            {"src": "/tmp/before shot.png", "label": "Before"},
            {"src": "/tmp/after & ü.png"},
        ],
    }


def _make_record(session_id: str, cwd: str, pid: int = 54321) -> SessionRecord:
    now = time.time()
    return SessionRecord(
        pid=pid,
        kind="daemon",
        session_id=session_id,
        conversation_name="grid test",
        cwd=cwd,
        model_label="test/model",
        control_port=0,
        control_key="k" * 64,
        started_at=now,
        heartbeat_at=now,
        capabilities=[INLINE_UI_V1, INLINE_UI_IMAGE_GRID_V1],
    )


@pytest.fixture
def cfg_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "config"
    root.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv(SCRATCHPAD_ENV, raising=False)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: root)
    # Clear the module-level identity memo so a prior test's directory never leaks.
    from local_operator.mobile.daemon import _IDENTITY_MEMO

    _IDENTITY_MEMO.clear()
    return root


def _write_durable_session(
    cfg_root: Path, session_id: str, *, cwd: str | None = None, source: str | None = None
) -> tuple[Path, str]:
    directory = cfg_root / "sessions" / session_id
    journal = Transcript(directory)
    msg = None
    rows = [Message.user("Show")]
    if source is not None:
        msg = Message.assistant(source, id="ans-grid")
        msg._inline_ui_source_version = 1
        rows.append(msg)
    asyncio.run(journal.append_messages(rows))
    journal.flush()
    if cwd is not None:
        (directory / DESKTOP_MARKER_NAME).write_text(json.dumps({"cwd": cwd}), encoding="utf-8")
    return directory, msg.id if msg is not None else ""


def _client(app: Any) -> TestClient:
    client = TestClient(app)
    client.post("/login", data={"password": "pw123"})
    return client


@contextlib.contextmanager
def _outside_dir():
    base = Path("/Users/Shared") if sys.platform == "darwin" else Path("/dev/shm")
    directory = base / f"lop-inline-outside-{uuid.uuid4().hex}"
    directory.mkdir()
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def test_inline_image_bytes_headers_etag_304_and_overwrite(cfg_root: Path) -> None:
    work = cfg_root.parent / "work"
    work.mkdir()
    pic = work / "shot one & ü.png"
    pic.write_bytes(PNG)
    sid = uuid.uuid4().hex[:12]
    _write_durable_session(cfg_root, sid, cwd=str(work))

    daemon = MobileDaemon(port=0, password="pw123", dial_registrants=False)
    app = build_app(daemon)
    url = f"/api/sessions/{sid}/inline-image"

    with _client(app) as client:
        resp = client.get(url, params={"path": str(pic)})
        assert resp.status_code == 200, resp.text
        assert resp.content == PNG
        assert resp.headers["content-type"] == "image/png"
        assert resp.headers["cache-control"] == "private, no-cache"
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert resp.headers["content-security-policy"] == "default-src 'none'; sandbox"
        etag = f'"{hashlib.sha256(PNG).hexdigest()}"'
        assert resp.headers["etag"] == etag

        not_modified = client.get(url, params={"path": str(pic)}, headers={"If-None-Match": etag})
        assert not_modified.status_code == 304
        assert not_modified.content == b""
        assert not_modified.headers["etag"] == etag
        assert not_modified.headers["cache-control"] == "private, no-cache"
        assert not_modified.headers["content-security-policy"] == "default-src 'none'; sandbox"

        # Agent overwrites the same path: a subsequent conditional request with the
        # OLD ETag must get the NEW bytes (200), never a stale 304 or stale 200 body.
        new_bytes = PNG + b"-version-2"
        pic.write_bytes(new_bytes)
        stale_revalidate = client.get(
            url, params={"path": str(pic)}, headers={"If-None-Match": etag}
        )
        assert stale_revalidate.status_code == 200
        assert stale_revalidate.content == new_bytes
        assert stale_revalidate.headers["etag"] != etag

        # Content-Type comes from suffix allowlist, not magic sniffing.
        jpg = work / "photo.jpg"
        jpg.write_bytes(PNG)
        jresp = client.get(url, params={"path": str(jpg)})
        assert jresp.status_code == 200 and jresp.headers["content-type"] == "image/jpeg"


def test_inline_image_decodes_percent_encoding_exactly_once(cfg_root: Path) -> None:
    work = cfg_root.parent / "work"
    work.mkdir()
    literal = work / "literal%20name.png"
    literal.write_bytes(b"percent-literal")
    decoded = work / "literal name.png"
    decoded.write_bytes(b"real-space")
    sid = uuid.uuid4().hex[:12]
    _write_durable_session(cfg_root, sid, cwd=str(work))

    app = build_app(MobileDaemon(port=0, password="pw123", dial_registrants=False))
    with _client(app) as client:
        r1 = client.get(f"/api/sessions/{sid}/inline-image", params={"path": str(literal)})
        assert r1.status_code == 200 and r1.content == b"percent-literal"
        # Raw query with `%2520` decodes once to `%20` (literal filename), while
        # `%20` decodes once to space (the space filename).
        r2 = client.get(f"/api/sessions/{sid}/inline-image?path={str(work)}/literal%2520name.png")
        assert r2.status_code == 200 and r2.content == b"percent-literal"
        r3 = client.get(f"/api/sessions/{sid}/inline-image?path={str(work)}/literal%20name.png")
        assert r3.status_code == 200 and r3.content == b"real-space"


def test_inline_image_auth_missing_and_refusal_statuses(
    cfg_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = cfg_root.parent / "work"
    work.mkdir()
    svg = work / "vector.svg"
    svg.write_bytes(b"<svg></svg>")
    token = work / "api-token.png"
    token.write_bytes(PNG)
    oversized = work / "huge.png"
    with oversized.open("wb") as handle:
        handle.truncate(20 * 1024 * 1024 + 1)

    sid = uuid.uuid4().hex[:12]
    _write_durable_session(cfg_root, sid, cwd=str(work))
    daemon = MobileDaemon(port=0, password="pw123", dial_registrants=False)
    app = build_app(daemon)
    url = f"/api/sessions/{sid}/inline-image"

    with TestClient(app) as anon:
        unauth = anon.get(url, params={"path": str(work / "a.png")})
        assert unauth.status_code == 401
        assert unauth.json() == {"error": "authentication required"}

    with _outside_dir() as out_dir:
        outside = out_dir / "outside.png"
        outside.write_bytes(PNG)
        with _client(app) as client:
            assert client.get(url).status_code == 400
            assert client.get(url).json() == {"error": "path required"}
            assert client.get(url, params={"path": ""}).status_code == 400

            unknown = client.get(
                f"/api/sessions/{uuid.uuid4().hex[:12]}/inline-image",
                params={"path": str(work / "a.png")},
            )
            assert unknown.status_code == 404 and unknown.json() == {"error": "image not found"}

            for bad in (
                "../outside.png",
                str(outside),
                str(svg),
                str(token),
                str(work / "absent.png"),
                str(work),
                "~/../../etc/hosts",
            ):
                r = client.get(url, params={"path": bad})
                assert r.status_code == 404, (bad, r.status_code, r.text)
                assert r.json() == {"error": "image not found"}

            too_big = client.get(url, params={"path": str(oversized)})
            assert too_big.status_code == 413 and too_big.json() == {"error": "image too large"}

    # Peer-hosted mesh session (remote_row non-None) -> clean local 404, never proxied.
    # build_app imports `resolve_owner` from remote_sessions into a local name, so
    # patch the defining module and build a fresh app afterwards.
    monkeypatch.setattr(
        "local_operator.mobile.remote_sessions.resolve_owner",
        lambda *_args, **_kwargs: SimpleNamespace(session_id="peer-remote"),
    )
    with _client(build_app(daemon)) as client:
        remote = client.get(
            "/api/sessions/peer-remote-session/inline-image", params={"path": "/tmp/a.png"}
        )
        assert remote.status_code == 404 and remote.json() == {"error": "image not found"}


def test_inline_image_live_cwd_preferred_over_durable(cfg_root: Path) -> None:
    live_work = cfg_root.parent / "live-work"
    live_work.mkdir()
    sid = uuid.uuid4().hex[:12]
    with _outside_dir() as durable_work:
        pic_live = live_work / "a.png"
        pic_live.write_bytes(b"live-bytes")
        pic_durable = durable_work / "a.png"
        pic_durable.write_bytes(b"durable-bytes")
        _write_durable_session(cfg_root, sid, cwd=str(durable_work))

        daemon = MobileDaemon(port=0, password="pw123", dial_registrants=False)
        record = _make_record(sid, str(live_work), pid=61122)
        entry = SessionEntry(record)
        daemon.table.entries[record.pid] = entry
        app = build_app(daemon)
        url = f"/api/sessions/{sid}/inline-image"

        with _client(app) as client:
            r_live = client.get(url, params={"path": str(pic_live)})
            assert r_live.status_code == 200 and r_live.content == b"live-bytes"
            # Live cwd is a root; a file outside live cwd/home/tmp is NOT served.
            assert client.get(url, params={"path": str(pic_durable)}).status_code == 404

        # Ended session (no live entry): durable identity cwd stands in.
        daemon.table.entries.clear()
        from local_operator.mobile.daemon import _IDENTITY_MEMO

        _IDENTITY_MEMO.clear()
        with _client(app) as client:
            r_durable = client.get(url, params={"path": str(pic_durable)})
            assert r_durable.status_code == 200 and r_durable.content == b"durable-bytes"


def test_per_phone_projection_helpers_shapes_and_spans() -> None:
    grid = _grid_payload()
    bar = {"type": "bar", "title": "Counts", "data": [["A", 1]]}
    src = f"Lead 🚀.\n\n{_fence(grid)}\n\nMid\n\n{_fence(bar)}\n\nTail."
    proj = project_inline_ui(
        src,
        streaming=False,
        source_version=1,
        capabilities=frozenset({INLINE_UI_V1, INLINE_UI_IMAGE_GRID_V1}),
    )
    text = proj["text"]
    assert isinstance(text, str) and "![Before](/tmp/before%20shot.png)" in text

    rows = [TranscriptEntry(id="m1", kind="assistant", _inline_ui_source=src)]
    full = durable_inline_ui(rows, image_grid=True)
    plain = durable_inline_ui(rows, image_grid=False)
    assert set(full) == {"inline_ui"} and set(plain) == {"inline_ui"}
    full_row = full["inline_ui"]["messages"]["m1"]
    plain_row = plain["inline_ui"]["messages"]["m1"]
    assert full_row["text"] == plain_row["text"] == text
    grid_items = [w for w in full_row["widgets"] if w["payload"]["type"] == "image_grid"]
    assert len(grid_items) == 1 and "span" in grid_items[0]
    w = grid_items[0]
    assert _utf16_slice(text, w["offset"], w["offset"] + w["span"]).startswith(
        "**Before & after**"
    ) or "**Before & after**" in _utf16_slice(text, w["offset"], w["offset"] + w["span"])
    f_span_text = _utf16_slice(text, w["offset"], w["offset"] + w["span"])
    assert "![after & ü.png](/tmp/after%20%26%20%C3%BC.png)" in f_span_text
    assert "Mid" not in f_span_text and "Lead" not in f_span_text
    assert all(item["payload"]["type"] != "image_grid" for item in plain_row["widgets"])
    full_bar = [x for x in full_row["widgets"] if x["payload"]["type"] == "bar"][0]
    plain_bar = [x for x in plain_row["widgets"] if x["payload"]["type"] == "bar"][0]
    assert full_bar == plain_bar  # sibling offset untouched

    # Live `_inline_ui_frame` per-phone filtering over a cached superset overlay.
    projection = SessionProjection(
        session_id="s-live",
        pid=123,
        kind="daemon",
        conversation_name="t",
        cwd="/tmp",
        model_label="m",
        transcript=[
            TranscriptEntry(
                id="m1",
                kind="assistant",
                text=text,
                tool_call_id="",
                tool_name="",
                tool_state="interrupted",
                summary="",
                intent="",
                diff_added=0,
                diff_removed=0,
                elapsed_s=0,
                error="",
                details={},
                final=True,
            )
        ],
    )
    real_entry = SessionEntry(_make_record("s-live", "/tmp", pid=123))
    real_entry._projection = projection
    real_entry.remember_inline_ui(
        read_live_inline_ui({"version": 1, "messages": full["inline_ui"]["messages"]})
    )
    frame = {
        "transcript": [{"id": "m1", "kind": "assistant", "text": text}],
    }
    live_capable = _inline_ui_frame(frame, real_entry, image_grid=True)
    live_plain = _inline_ui_frame(frame, real_entry, image_grid=False)
    assert [
        w["payload"]["type"] for w in live_capable["inline_ui"]["messages"]["m1"]["widgets"]
    ] == [
        "image_grid",
        "bar",
    ]
    assert live_plain["inline_ui"]["messages"]["m1"]["widgets"] == [full_bar]
    assert live_capable["transcript"] == live_plain["transcript"] == frame["transcript"]

    # A grid-only row is omitted for a non-opted phone and present for an opted one.
    only_src = f"Only:\n\n{_fence(grid)}"
    only_proj = project_inline_ui(
        only_src,
        streaming=False,
        source_version=1,
        capabilities=frozenset({INLINE_UI_V1, INLINE_UI_IMAGE_GRID_V1}),
    )
    only_text = only_proj["text"]
    only_row = TranscriptEntry(id="m2", kind="assistant", _inline_ui_source=only_src)
    only_full = durable_inline_ui([only_row], image_grid=True)["inline_ui"]
    only_plain = durable_inline_ui([only_row], image_grid=False)["inline_ui"]
    assert only_full["messages"]["m2"] is not None
    assert only_plain["messages"]["m2"] is None  # filter_image_grid tombstone; row.text keeps F
    assert "**Before & after**" in only_full["messages"]["m2"]["text"]

    only_live_proj = SessionProjection(
        session_id="s-live",
        pid=123,
        kind="daemon",
        conversation_name="t",
        cwd="/tmp",
        model_label="m",
        transcript=[
            TranscriptEntry(
                id="m2",
                kind="assistant",
                text=only_text,
                tool_call_id="",
                tool_name="",
                tool_state="interrupted",
                summary="",
                intent="",
                diff_added=0,
                diff_removed=0,
                elapsed_s=0,
                error="",
                details={},
                final=True,
            )
        ],
    )
    only_live_entry = SessionEntry(_make_record("s-live", "/tmp", pid=123))
    only_live_entry._projection = only_live_proj
    only_live_entry.remember_inline_ui(
        read_live_inline_ui({"version": 1, "messages": only_full["messages"]})
    )
    only_frame = {"transcript": [{"id": "m2", "kind": "assistant", "text": only_text}]}
    assert "inline_ui" not in _inline_ui_frame(only_frame, only_live_entry, image_grid=False)
    assert (
        only_live_entry
        and _inline_ui_frame(only_frame, only_live_entry, image_grid=True)["inline_ui"]["messages"][
            "m2"
        ]["widgets"][0]["payload"]["type"]
        == "image_grid"
    )


@pytest.mark.asyncio
async def test_end_to_end_grid_stream_reaches_capable_phone_and_falls_back_for_v1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "config"
    cfg.mkdir()
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    from local_operator.mobile.daemon import _IDENTITY_MEMO

    _IDENTITY_MEMO.clear()

    grid = _grid_payload()
    bar = {"type": "bar", "title": "Counts", "data": [["June", 42]]}
    lead = "Chart 🚀 lead.\n\n"
    between = "\n\nBetween grids.\n\n"
    tail = "\n\nTail prose."
    source = f"{lead}{_fence(grid)}{between}{_fence(bar)}{tail}"

    requests: list[ChatRequest] = []

    async def stream(
        request: ChatRequest, _signal: AbortSignal | None = None
    ) -> AsyncIterator[StreamEvent]:
        if request.purpose != "turn":
            for event in text_turn("ok"):
                yield event
            return
        requests.append(request)
        yield StreamAttemptReceipt(inline_ui_source_version=1 if request.inline_ui_hint else None)
        yield StreamTextDelta(delta=source)
        yield StreamEndEvent(stop_reason="stop")

    session_dir = cfg / "sessions" / f"grid-{uuid.uuid4().hex[:10]}"
    work = tmp_path / "work"
    work.mkdir()
    session = build_session(session_dir, stream, cwd=work)
    from local_operator.analytics import recorder

    analytics = recorder.AnalyticsRecorder()
    monkeypatch.setattr(recorder, "_recorder", analytics)
    serving = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(work))
    server = RuntimeServer(serving, kind="daemon")
    await server.start_in_process()
    daemon = MobileDaemon(port=0, password="pw", dial_registrants=False)
    record = server.record
    assert INLINE_UI_IMAGE_GRID_V1 in record.capabilities
    entry = SessionEntry(record)
    daemon.table.entries[record.pid] = entry
    dial = asyncio.create_task(_dial(daemon, entry))
    app = build_app(daemon)
    url = f"/api/sessions/{record.session_id}/history"

    try:
        async with asyncio.timeout(20):
            await entry.ready.wait()
            transport = httpx.ASGITransport(app=app)
            async with (
                _sse_view(app, record.session_id) as legacy_sse,
                _sse_view(app, record.session_id, b"inline_ui=1") as v1_sse,
                _sse_view(
                    app, record.session_id, b"inline_ui=1&inline_ui_image_grid=1"
                ) as grid_sse,
                httpx.AsyncClient(
                    transport=transport,
                    base_url="http://fixture",
                    cookies={COOKIE_NAME: sign_cookie("pw")},
                ) as client,
            ):
                await _next_projection(legacy_sse)
                await _next_projection(v1_sse)
                await _next_projection(grid_sse)
                reply = await client.post(
                    f"/api/sessions/{record.session_id}/command",
                    json={
                        "op": "prompt",
                        "text": "Compare before and after.",
                        "command_id": str(uuid.uuid4()),
                        "inline_ui": True,
                    },
                )
                assert reply.status_code == 200, reply.text

                # Drain each stream to its quiet final repaint; v1 and legacy
                # streams must NEVER see an image_grid placement on ANY frame.
                async def drain_to_quiet(
                    view: Any, *, forbid_grid: bool, forbid_all: bool
                ) -> dict[str, Any]:
                    last: dict[str, Any] = {}
                    deadline = asyncio.get_running_loop().time() + 8.0
                    while True:
                        budget = max(0.05, min(0.4, deadline - asyncio.get_running_loop().time()))
                        try:
                            raw, fr = await asyncio.wait_for(_next_projection(view), timeout=budget)
                        except TimeoutError:
                            if last and not fr_get_streaming(last):
                                return last
                            if asyncio.get_running_loop().time() >= deadline:
                                assert last, "SSE stream produced no frame before deadline"
                                return last
                            continue
                        if forbid_all:
                            assert (
                                "inline_ui" not in fr
                            ), f"legacy phone received inline_ui: {raw[:200]}"
                        elif forbid_grid and fr.get("inline_ui"):
                            for row_env in fr["inline_ui"]["messages"].values():
                                if row_env:
                                    assert all(
                                        w["payload"]["type"] != "image_grid"
                                        for w in row_env["widgets"]
                                    ), "v1 phone received image_grid placement"
                        last = fr
                        if asyncio.get_running_loop().time() >= deadline:
                            return last

                def fr_get_streaming(fr: dict[str, Any]) -> bool:
                    return bool(fr.get("streaming"))

                grid_final, v1_final, plain_final = await asyncio.gather(
                    drain_to_quiet(grid_sse, forbid_grid=False, forbid_all=False),
                    drain_to_quiet(v1_sse, forbid_grid=True, forbid_all=False),
                    drain_to_quiet(legacy_sse, forbid_grid=False, forbid_all=True),
                )

                assert grid_final["streaming"] is False and v1_final["streaming"] is False
                assert (
                    grid_final["transcript"] == v1_final["transcript"] == plain_final["transcript"]
                )
                assert "inline_ui" not in plain_final

                grid_rows = [r for r in grid_final["transcript"] if r["kind"] == "assistant"]
                assert grid_rows, grid_final
                row = next(
                    r
                    for r in grid_rows
                    if r["id"] in grid_final.get("inline_ui", {}).get("messages", {})
                )
                rid = row["id"]
                assert "![Before](/tmp/before%20shot.png)" in row["text"]  # F in row.text

                g_overlay = grid_final["inline_ui"]["messages"][rid]
                assert (
                    g_overlay["text"] == row["text"]
                    or g_overlay["text"].strip() == row["text"].strip()
                )
                g_types = [w["payload"]["type"] for w in g_overlay["widgets"]]
                assert g_types == ["image_grid", "bar"], g_overlay["widgets"]
                g_widget = next(
                    w for w in g_overlay["widgets"] if w["payload"]["type"] == "image_grid"
                )
                assert "span" in g_widget and g_widget["span"] > 0
                f_slice = _utf16_slice(
                    g_overlay["text"], g_widget["offset"], g_widget["offset"] + g_widget["span"]
                )
                assert (
                    "**Before & after**" in f_slice
                    and "![Before]" in f_slice
                    and "Lead" not in f_slice
                )

                v_overlay = v1_final["inline_ui"]["messages"][rid]
                assert [w["payload"]["type"] for w in v_overlay["widgets"]] == ["bar"]
                assert v_overlay["widgets"][0] == next(
                    w for w in g_overlay["widgets"] if w["payload"]["type"] == "bar"
                )
                assert v_overlay["text"] == g_overlay["text"]

                # Durable history HTTP: three query combinations.
                hist_grid = (
                    await client.get(url, params={"inline_ui": "1", "inline_ui_image_grid": "1"})
                ).json()
                hist_v1 = (await client.get(url, params={"inline_ui": "1"})).json()
                hist_plain = (await client.get(url)).json()
                hist_grid_only_flag = (
                    await client.get(url, params={"inline_ui_image_grid": "1"})
                ).json()
                assert "inline_ui" not in hist_plain and "inline_ui" not in hist_grid_only_flag

                hg = hist_grid.pop("inline_ui")["messages"]
                hv = hist_v1.pop("inline_ui")["messages"]
                assert hist_grid == hist_v1 == hist_plain
                entries_by_id = {e["id"]: e for e in hist_plain["entries"]}
                entry_text = entries_by_id[rid]["text"]
                assert "![Before](/tmp/before%20shot.png)" in entry_text
                assert hg[rid]["text"] == hv[rid]["text"] == entry_text
                assert [w["payload"]["type"] for w in hg[rid]["widgets"]] == ["image_grid", "bar"]
                assert [w["payload"]["type"] for w in hv[rid]["widgets"]] == ["bar"]

                # Fresh relay overlay cache: `seed_inline_ui` recovers the grid superset
                # from disk so a rejoining capable phone still gets grids while a v1
                # phone on the SAME cache still gets only `bar`.
                entry._live_inline_ui.clear()
                entry._inline_ui_seeded = False
                async with (
                    _sse_view(app, record.session_id, b"inline_ui=1") as v1_rejoin,
                    _sse_view(
                        app, record.session_id, b"inline_ui=1&inline_ui_image_grid=1"
                    ) as grid_rejoin,
                ):
                    v1_seed = (await _next_projection(v1_rejoin))[1]
                    grid_seed = (await _next_projection(grid_rejoin))[1]
                    assert grid_seed["transcript"] == v1_seed["transcript"]
                    g_msg = grid_seed["inline_ui"]["messages"][rid]
                    v_msg = v1_seed["inline_ui"]["messages"][rid]
                    assert [w["payload"]["type"] for w in g_msg["widgets"]] == ["image_grid", "bar"]
                    assert [w["payload"]["type"] for w in v_msg["widgets"]] == ["bar"]
    finally:
        dial.cancel()
        with suppress(asyncio.CancelledError):
            await dial
        await server.aclose()
        await serving.dispose()
        await session.dispose()
        analytics.close()
