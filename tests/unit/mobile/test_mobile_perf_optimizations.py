"""Regression tests for the mobile server & relay latency/bandwidth optimizations.

Covers every wire contract and invariant in the mobile cross-stack performance spec:
- Gateway Accept-Encoding passthrough (identity fallback vs gzip) + Vary + no-store;
- Pure ASGI _GzipMiddleware (SSE strictly exempt, HEAD/q=0/small/binary untouched);
- Weak ETag + 304 Not Modified on JSON read routes (and never on 409 history reset);
- Capabilities advertisement (projection_delta, lazy_tool_details, list_delta);
- projection_delta incremental SSE (append_text, upsert, trim_head pinned/unpinned,
  remove_meta, reorder/shrink fallback, 75% fallback, digest parity, unchanged seed);
- Compact ?tail=<N> clamping and inline_ui pruning;
- ?details=lazy eligibility/preserved fields/details_lazy stamp, remote bypass, and
  GET /api/sessions/{id}/entries/{entry_id}/details (200/304/404/401 + tc- alias);
- sessions_delta incremental list SSE (upsert/remove/order/fields/75% fallback);
- Dual-socket suppress_projections=True on RuntimeServer + AttachClient;
- SessionProjection.to_json() / TranscriptEntry.to_json() parity vs legacy asdict;
- invalidate_merged_summaries() keeping durable scan warm + notify_list_changed()
  gating + lazy child todo_snapshot + stat-cached push_handles/agent_avatar;
- RequestLog off-loop persistence with zero ring attribute and immediate visibility;
- Yamux 32 KiB cooperative write chunking preserving MAX_DATA_FRAME export.
"""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import os
import time
import uuid
from collections.abc import MutableMapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm
from starlette.routing import Route
from starlette.testclient import TestClient

import local_operator.agent_avatar as agent_avatar
import local_operator.mobile.daemon as daemon_module
import local_operator.mobile.push_handles as push_handles
from local_operator.harness.types import Message, TextContent, ToolCall, ToolResult
from local_operator.mobile.attach_client import AttachClient
from local_operator.mobile.daemon import (
    MobileDaemon,
    SessionEntry,
    SessionTable,
    _durable_fold_cache,
    _durable_projection,
    _frame_digest,
    _projection_delta_or_live_event,
    build_app,
)
from local_operator.mobile.projection import (
    build_projection_delta,
    build_sessions_delta,
    lazy_tool_details_frame,
    parse_tail_param,
    tail_slice_frame,
)
from local_operator.mobile.types import (
    AskOptionWire,
    PendingAskWire,
    PendingRequest,
    SessionProjection,
    SessionRecord,
    SubagentRow,
    TodoItem,
    TodoPhase,
    TranscriptEntry,
)
from local_operator.session.transcript import Transcript
from local_operator.tunnels import config as tunnel_config
from local_operator.tunnels import gateway as gateway_module
from local_operator.tunnels.gateway import PROOF_HEADER, Gateway
from local_operator.tunnels.relay import yamux
from local_operator.tunnels.request_log import RequestLog

HOST = "abc123-lop.radienthq.com"


def _make_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _make_connection(signing_key: rsa.RSAPrivateKey) -> dict[str, Any]:
    public = json.loads(RSAAlgorithm.to_jwk(signing_key.public_key()))
    public.update(kid="origin-1", alg="RS256")
    return {
        "gateway_port": 4099,
        "cloudflared_token": "test-token",
        "tunnel": {
            "id": "tunnel-perf",
            "version": 2,
            "enabled": True,
            "status": "active",
            "gateway_port": 4099,
            "harnesses": [
                {"id": "local-operator", "enabled": True, "port": 4098, "hostname": HOST}
            ],
        },
        "origin_auth": {
            "issuer": tunnel_config.ORIGIN_ISSUER,
            "owner_account_id": "owner-1",
            "tunnel_id": "tunnel-perf",
            "version": 2,
            "jwks": {"keys": [public]},
        },
    }


def _proof(
    signing_key: rsa.RSAPrivateKey,
    *,
    method: str = "GET",
    target: str = "/api/sessions",
    body: bytes = b"",
) -> str:
    now = int(time.time())
    claims = {
        "iss": tunnel_config.ORIGIN_ISSUER,
        "aud": HOST,
        "sub": "owner-1",
        "tunnel_id": "tunnel-perf",
        "harness_id": "local-operator",
        "version": 2,
        "method": method,
        "target": target,
        "body_sha256": hashlib.sha256(body).hexdigest(),
        "iat": now,
        "exp": now + 25,
        "jti": str(uuid.uuid4()),
    }
    return jwt.encode(claims, signing_key, algorithm="RS256", headers={"kid": "origin-1"})


def _apply_projection_delta(base: dict[str, Any], delta: dict[str, Any]) -> dict[str, Any]:
    """Reference client-side delta applier matching mobile spec §2.2."""
    assert base["session_id"] == delta["session_id"]
    assert base["version"] == delta["base_version"]
    out = dict(base)
    for k, v in (delta.get("meta") or {}).items():
        out[k] = v
    for k in delta.get("remove_meta") or []:
        out.pop(k, None)
    out["version"] = delta["version"]
    if "digest" in delta:
        out["digest"] = delta["digest"]
    rows = list(out.get("transcript") or [])
    for op in delta.get("transcript_ops") or []:
        kind = op["op"]
        if kind == "trim_head":
            count = op["count"]
            if op.get("keep_pinned_first"):
                rows = [rows[0], *rows[1 + count :]]
            else:
                rows = rows[count:]
        elif kind == "append_text":
            idx = next(i for i, r in enumerate(rows) if r["id"] == op["id"])
            updated = dict(rows[idx])
            updated["text"] = updated["text"] + op["delta"]
            for field_k in ("final", "text_complete", "elapsed_s"):
                if field_k in op:
                    updated[field_k] = op[field_k]
            rows[idx] = updated
        elif kind == "upsert":
            row = op["row"]
            idx = next((i for i, r in enumerate(rows) if r["id"] == row["id"]), None)
            if idx is None:
                rows.append(row)
            else:
                rows[idx] = row
        else:
            raise AssertionError(f"unknown op: {kind}")
    out["transcript"] = rows
    return out


def _apply_sessions_delta(
    base_frame: dict[str, Any], base_digest: str, delta: dict[str, Any]
) -> dict[str, Any]:
    """Reference client-side list delta applier matching mobile spec §2.4B."""
    assert delta["base_digest"] == base_digest
    out = dict(base_frame)
    for k, v in (delta.get("fields") or {}).items():
        out[k] = v
    for k in delta.get("remove_fields") or []:
        out.pop(k, None)
    by_id = {row["session_id"]: row for row in out.get("sessions") or []}
    order = [row["session_id"] for row in out.get("sessions") or []]
    for sid in delta.get("remove") or []:
        by_id.pop(sid, None)
        if sid in order:
            order.remove(sid)
    for row in delta.get("upsert") or []:
        sid = row["session_id"]
        by_id[sid] = row
        if sid not in order:
            order.append(sid)
    if "order" in delta:
        order = list(delta["order"])
    out["sessions"] = [by_id[sid] for sid in order if sid in by_id]
    out["digest"] = delta["digest"]
    return out


# ---------------------------------------------------------------------------
# 1. Gateway Accept-Encoding passthrough, Vary, no-store, and _GzipMiddleware
# ---------------------------------------------------------------------------


def test_gateway_allowlist_security_invariants() -> None:
    assert "accept-encoding" in gateway_module._REQUEST_HEADERS
    assert "vary" in gateway_module._RESPONSE_HEADERS
    assert all(h == h.lower() for h in gateway_module._REQUEST_HEADERS)
    forbidden = {
        "x-lop-operator-key",
        "x-lop-device",
        "x-lop-device-key",
        "x-lop-radient-assertion",
        "authorization",
        "cookie",
    }
    assert not (forbidden & gateway_module._REQUEST_HEADERS)


@pytest.mark.asyncio
async def test_gateway_pins_identity_when_client_omits_accept_encoding_and_forwards_gzip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "cfg"
    (cfg / "sessions").mkdir(parents=True)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)

    # Create enough sessions so /api/sessions exceeds 1024 B and qualifies for gzip.
    for i in range(12):
        sdir = cfg / "sessions" / f"{i + 1:012x}"
        sdir.mkdir(parents=True)
        await Transcript(sdir).append_message(Message.user(f"hello session {i}", id=f"u-{i}"))

    daemon = MobileDaemon(port=0, password="pw", dial_registrants=False)
    relay_app = build_app(daemon)

    seen_accept_encoding: list[str | None] = []
    relay_transport = httpx.ASGITransport(app=relay_app)

    class _SpyTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            seen_accept_encoding.append(request.headers.get("accept-encoding"))
            return await relay_transport.handle_async_request(request)

    signing_key = _make_key()
    conn = _make_connection(signing_key)
    async with httpx.AsyncClient(transport=_SpyTransport()) as upstream:
        gateway = Gateway(conn, upstream, mobile_password="pw")
        gw_transport = httpx.ASGITransport(app=gateway.app())
        async with httpx.AsyncClient(transport=gw_transport, base_url="https://" + HOST) as client:
            # 1) Client omits Accept-Encoding -> Gateway pins `identity` upstream.
            # Send a raw request via ASGI scope without httpx auto-adding accept-encoding.
            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "GET",
                "scheme": "https",
                "path": "/api/sessions",
                "raw_path": b"/api/sessions",
                "query_string": b"",
                "headers": [
                    (b"host", HOST.encode("ascii")),
                    (PROOF_HEADER.encode("ascii"), _proof(signing_key).encode("ascii")),
                ],
            }
            sent_messages: list[MutableMapping[str, Any]] = []
            req_consumed = False
            park = asyncio.Event()

            async def receive() -> dict[str, Any]:
                nonlocal req_consumed
                if not req_consumed:
                    req_consumed = True
                    return {"type": "http.request", "body": b"", "more_body": False}
                await park.wait()
                return {"type": "http.disconnect"}

            async def send(msg: MutableMapping[str, Any]) -> None:
                sent_messages.append(msg)
                if msg.get("type") == "http.response.body" and not msg.get("more_body", False):
                    park.set()

            await gateway.app()(scope, receive, send)
            start = next(m for m in sent_messages if m["type"] == "http.response.start")
            resp_headers = {k.decode().lower(): v.decode() for k, v in start["headers"]}
            body = b"".join(
                m.get("body", b"") for m in sent_messages if m["type"] == "http.response.body"
            )
            assert start["status"] == 200
            assert seen_accept_encoding[-1] == "identity"
            assert "content-encoding" not in resp_headers
            assert resp_headers["cache-control"] == "no-store"
            assert "accept-encoding" in resp_headers.get("vary", "").lower()
            raw_json_len = len(body)
            assert raw_json_len > 1024
            parsed_identity = json.loads(body)

            # 2) Client sends Accept-Encoding: gzip -> gzip + Vary + Cache-Control: no-store.
            raw_chunks: list[bytes] = []
            async with client.stream(
                "GET",
                "/api/sessions",
                headers={
                    PROOF_HEADER: _proof(signing_key),
                    "accept-encoding": "gzip",
                },
            ) as resp:
                assert resp.status_code == 200
                assert resp.headers.get("content-encoding") == "gzip"
                assert "accept-encoding" in resp.headers.get("vary", "").lower()
                assert resp.headers.get("cache-control") == "no-store"
                async for chunk in resp.aiter_raw():
                    raw_chunks.append(chunk)
            wire = b"".join(raw_chunks)
            assert len(wire) < raw_json_len
            assert json.loads(gzip.decompress(wire)) == parsed_identity

            # 3) SSE stream with Accept-Encoding: gzip -> ZERO content-encoding, immediate chunk
            # (proves _GzipMiddleware never buffers text/event-stream for gzip clients).
            from local_operator.mobile.auth import COOKIE_NAME, sign_cookie

            sse_scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "GET",
                "scheme": "http",
                "path": "/api/sessions/events",
                "raw_path": b"/api/sessions/events",
                "query_string": b"",
                "headers": [
                    (b"host", b"127.0.0.1"),
                    (b"accept", b"text/event-stream"),
                    (b"accept-encoding", b"gzip"),
                    (b"cookie", f"{COOKIE_NAME}={sign_cookie('pw')}".encode("ascii")),
                ],
            }
            sse_start: dict[str, Any] = {}
            first_body = asyncio.Event()
            first_bytes: list[bytes] = []

            async def sse_receive() -> dict[str, Any]:
                await first_body.wait()
                return {"type": "http.disconnect"}

            async def sse_send(msg: MutableMapping[str, Any]) -> None:
                if msg["type"] == "http.response.start":
                    sse_start.update(msg)
                elif msg["type"] == "http.response.body" and msg.get("body"):
                    first_bytes.append(bytes(msg["body"]))
                    first_body.set()

            sse_task = asyncio.create_task(relay_app(sse_scope, sse_receive, sse_send))
            try:
                await asyncio.wait_for(first_body.wait(), timeout=5.0)
            finally:
                sse_task.cancel()
                try:
                    await sse_task
                except asyncio.CancelledError:
                    pass
            sse_hdrs = {k.decode().lower(): v.decode() for k, v in sse_start["headers"]}
            assert sse_start["status"] == 200
            assert "content-encoding" not in sse_hdrs
            assert sse_hdrs.get("content-type", "").startswith("text/event-stream")
            assert b"event: sessions" in b"".join(first_bytes)


# ---------------------------------------------------------------------------
# 2. Weak ETag + 304 Not Modified & Capabilities Advertisement
# ---------------------------------------------------------------------------


def test_weak_etag_304_and_capabilities_on_relay_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "cfg"
    sid = "a1b2c3d4e5f6"
    sdir = cfg / "sessions" / sid
    sdir.mkdir(parents=True)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    tr = Transcript(sdir)
    asyncio.run(tr.append_message(Message.user("ping", id="u-1")))
    asyncio.run(
        tr.append_message(
            Message.assistant(
                "running bash",
                id="a-1",
                tool_calls=[ToolCall(id="call1", name="bash", arguments={"command": "echo hi"})],
            )
        )
    )
    asyncio.run(
        tr.append_message(
            Message.tool_result(
                ToolResult(
                    tool_call_id="call1",
                    tool_name="bash",
                    content=[TextContent(text="hi\n" * 200)],
                )
            )
        )
    )

    daemon = MobileDaemon(port=0, password="pw", dial_registrants=False)
    with TestClient(build_app(daemon)) as client:
        client.post("/login", data={"password": "pw"})

        # Capabilities advertisement
        r_sess = client.get("/api/sessions", headers={"Accept-Encoding": "identity"})
        assert r_sess.status_code == 200
        caps = r_sess.json()["capabilities"]
        assert caps["projection_delta"] == {"available": True, "version": 1}
        assert caps["lazy_tool_details"] == {"available": True, "version": 1}
        assert caps["list_delta"] == {"available": True, "version": 1}
        etag = r_sess.headers["etag"]
        assert etag.startswith('W/"') and etag.endswith('"')

        # Weak ETag matching: exact weak, strong equivalent, list, and wildcard
        for inm in (etag, etag[2:], f'W/"other", {etag}', "*"):
            r_304 = client.get("/api/sessions", headers={"If-None-Match": inm})
            assert r_304.status_code == 304
            assert r_304.content == b""
            assert r_304.headers["etag"] == etag
            assert "accept-encoding" in r_304.headers.get("vary", "").lower()

        # Mismatched ETag -> 200
        r_miss = client.get(
            "/api/sessions", headers={"If-None-Match": 'W/"000000000000000000000000"'}
        )
        assert r_miss.status_code == 200

        # Spot-check remaining ETag endpoints
        for url in (
            "/api/commands",
            "/api/directories",
            "/api/tags",
            f"/api/skills?session_id={sid}",
            f"/api/sessions/{sid}/checkpoints",
            f"/api/sessions/{sid}/history?limit=80",
            f"/api/sessions/{sid}/entries/tc-call1/details",
            "/api/projects",
            "/api/schedules",
            "/api/asks",
            "/api/start-targets",
        ):
            r1 = client.get(url)
            assert r1.status_code == 200, f"{url} -> {r1.status_code}: {r1.text}"
            et = r1.headers.get("etag", "")
            assert et.startswith('W/"'), f"{url} missing weak ETag: {r1.headers}"
            r2 = client.get(url, headers={"If-None-Match": et})
            assert r2.status_code == 304, f"{url} did not return 304"

        # 409 history cursor reset MUST NOT carry ETag / 304
        r_409 = client.get(f"/api/sessions/{sid}/history?after=nonexistent-id")
        assert r_409.status_code == 409
        assert "etag" not in r_409.headers


# ---------------------------------------------------------------------------
# 3. projection_delta: append_text, upsert, trim_head, remove_meta, fallbacks
# ---------------------------------------------------------------------------


def test_projection_delta_append_upsert_trim_remove_meta_and_digest_parity() -> None:
    def _frame(version: int, rows: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
        base = {
            "session_id": "s1",
            "pid": 1,
            "version": version,
            "streaming": True,
            "activity_started_s": float(version),
            "transcript": rows,
        }
        base.update(extra)
        return base

    r0 = {"id": "u-0", "kind": "user", "text": "open", "details": {}}
    r1 = {
        "id": "a-1",
        "kind": "assistant",
        "text": "Hello",
        "final": False,
        "text_complete": False,
        "details": {},
    }
    f1 = _frame(
        1,
        [r0, r1],
        pending={"request_id": "p1", "kind": "approval"},
        transcript_head_pinned=True,
    )

    # Pure text append + final flip + pending removed
    r1_v2 = {**r1, "text": "Hello world", "final": True, "text_complete": True}
    f2 = _frame(2, [r0, r1_v2], transcript_head_pinned=True)
    d2 = _frame_digest(f2, ("version", "activity_started_s"))
    delta = build_projection_delta(f1, f2, digest=d2)
    assert delta is not None
    assert delta["base_version"] == 1
    assert delta["version"] == 2
    assert delta["digest"] == d2
    assert delta["remove_meta"] == ["pending"]
    assert delta["transcript_ops"] == [
        {"op": "append_text", "id": "a-1", "delta": " world", "final": True, "text_complete": True}
    ]
    reconstructed = _apply_projection_delta(f1, delta)
    assert reconstructed == {**f2, "digest": d2}
    assert _frame_digest(reconstructed, ("version", "activity_started_s")) == d2

    # Pinned head trim + appended row
    r2 = {"id": "u-2", "kind": "user", "text": "next", "details": {}}
    r3 = {
        "id": "a-3",
        "kind": "assistant",
        "text": "reply",
        "final": True,
        "text_complete": True,
        "details": {},
    }
    f3 = _frame(3, [r0, r1_v2, r2], transcript_head_pinned=True)
    f4 = _frame(4, [r0, r2, r3], transcript_head_pinned=True)
    delta_trim = build_projection_delta(f3, f4)
    assert delta_trim is not None
    assert delta_trim["transcript_ops"][0] == {
        "op": "trim_head",
        "count": 1,
        "keep_pinned_first": True,
    }
    assert delta_trim["transcript_ops"][1] == {"op": "upsert", "row": r3}
    assert _apply_projection_delta(f3, delta_trim) == f4

    # Unpinned head trim
    f5 = _frame(5, [r0, r1_v2, r2])
    f6 = _frame(6, [r1_v2, r2, r3])
    delta_unpinned = build_projection_delta(f5, f6)
    assert delta_unpinned is not None
    assert delta_unpinned["transcript_ops"][0] == {
        "op": "trim_head",
        "count": 1,
        "keep_pinned_first": False,
    }
    assert _apply_projection_delta(f5, delta_unpinned) == f6

    # Reorder -> None (full fallback)
    f_reordered = _frame(7, [r2, r1_v2, r3])
    assert build_projection_delta(f6, f_reordered) is None

    # Unexpected shrink -> None (full fallback)
    f_shrunk = _frame(8, [r1_v2])
    assert build_projection_delta(f6, f_shrunk) is None

    # 75% fallback guard: replacing nearly the whole small frame emits full `event: projection`
    small_prev = _frame(10, [{"id": "a-1", "kind": "assistant", "text": "short", "details": {}}])
    small_curr = _frame(
        11,
        [
            {
                "id": "a-1",
                "kind": "assistant",
                "text": "replaced completely " + ("z" * 200),
                "details": {},
            }
        ],
    )
    wire_ev = _projection_delta_or_live_event(small_prev, small_curr, have="", delta=True)
    assert wire_ev.startswith("event: projection\n")


@pytest.mark.asyncio
@pytest.mark.parametrize("marker", ["session_mcp_unavailable", "session_model_switch"])
async def test_projection_delta_preserves_last_sent_across_unchanged_seed(marker: str) -> None:
    """Connecting with ?have=<digest>&delta=1 gets `unchanged` then `projection_delta`."""
    daemon = MobileDaemon(port=0, password="pw", dial_registrants=False)
    sid = "d317a0000001"
    rec = SessionRecord(
        pid=50001,
        kind="tui",
        session_id=sid,
        conversation_name="Delta stream",
        cwd="/tmp",
        model_label="claude-sonnet-4-5",
        control_port=0,
        control_key="k",
    )
    entry = SessionEntry(rec)
    base_rows = (
        [
            TranscriptEntry(id="old-mcp", kind="notice", text="MCP offline", custom_type=marker),
            TranscriptEntry(
                id="incident", kind="notice", text="MCP offline", custom_type="session_incident"
            ),
        ]
        + [
            TranscriptEntry(id=f"u-{i}", kind="user", text=f"prompt {i} " + ("a" * 200))
            for i in range(15)
        ]
        + [
            TranscriptEntry(
                id="a-live", kind="assistant", text="Start", final=False, text_complete=False
            )
        ]
    )
    entry.projection = SessionProjection(
        session_id=sid, pid=50001, version=1, streaming=True, transcript=base_rows
    )
    daemon.table.entries[50001] = entry
    app = build_app(daemon)
    endpoint = next(
        r.endpoint
        for r in app.routes
        if isinstance(r, Route) and r.path == "/api/sessions/{session_id:str}/events"
    )

    from starlette.requests import Request

    from local_operator.mobile.auth import COOKIE_NAME, sign_cookie

    def _req(qs: str) -> Request:
        scope = {
            "type": "http",
            "method": "GET",
            "path": f"/api/sessions/{sid}/events",
            "path_params": {"session_id": sid},
            "query_string": qs.encode("ascii"),
            "headers": [(b"cookie", f"{COOKIE_NAME}={sign_cookie('pw')}".encode("ascii"))],
        }
        return Request(scope)

    # First open to grab seed digest
    resp1 = await endpoint(_req("delta=1&have="))
    seed_raw = await anext(resp1.body_iterator)
    await resp1.body_iterator.aclose()
    assert seed_raw.startswith("event: projection\n")
    seed_payload = json.loads(seed_raw.split("data: ", 1)[1].strip())
    assert [row["id"] for row in seed_payload["transcript"]] == [row.id for row in base_rows[1:]]
    assert entry.projection.transcript[0].id == "old-mcp"
    seed_digest = seed_payload["digest"]

    # Reconnect with ?have=<digest>&delta=1 -> unchanged seed, then live append -> delta
    resp2 = await endpoint(_req(f"delta=1&have={seed_digest}"))
    ev_seed = await anext(resp2.body_iterator)
    assert ev_seed.startswith("event: unchanged\n")

    # Push version 2 with appended text
    next_rows = list(base_rows[:-1]) + [
        TranscriptEntry(
            id="a-live", kind="assistant", text="Start + tokens", final=False, text_complete=False
        ),
        TranscriptEntry(
            id="legacy-live-mcp", kind="notice", text="MCP offline", details={"custom_kind": marker}
        ),
    ]
    entry.projection = SessionProjection(
        session_id=sid, pid=50001, version=2, streaming=True, transcript=next_rows
    )
    daemon_module._fan_out(entry, daemon)
    ev_delta = await asyncio.wait_for(anext(resp2.body_iterator), timeout=2.0)
    await resp2.body_iterator.aclose()
    assert ev_delta.startswith("event: projection_delta\n")
    delta_obj = json.loads(ev_delta.split("data: ", 1)[1].strip())
    assert delta_obj["base_version"] == 1
    assert delta_obj["version"] == 2
    assert delta_obj["transcript_ops"] == [
        {"op": "append_text", "id": "a-live", "delta": " + tokens"}
    ]


# ---------------------------------------------------------------------------
# 4. ?tail=<N>, ?details=lazy, and GET /api/sessions/{id}/entries/{id}/details
# ---------------------------------------------------------------------------


def test_tail_param_clamping_and_inline_ui_pruning() -> None:
    assert parse_tail_param(None) is None
    assert parse_tail_param("") is None
    assert parse_tail_param("abc") is None
    assert parse_tail_param("5") == 20
    assert parse_tail_param("40") == 40
    assert parse_tail_param("999") == 80

    rows = [{"id": f"r-{i}", "kind": "assistant", "text": f"t-{i}"} for i in range(60)]
    frame = {
        "session_id": "s1",
        "transcript": rows,
        "transcript_head_pinned": True,
        "inline_ui": {
            "version": 1,
            "messages": {
                "r-5": {"text": "old", "widgets": []},
                "r-55": {"text": "kept", "widgets": []},
            },
        },
    }
    sliced = tail_slice_frame(frame, tail=20)
    assert len(sliced["transcript"]) == 20
    assert sliced["transcript"][0]["id"] == "r-40"
    assert sliced["transcript_has_older"] is True
    assert "transcript_head_pinned" not in sliced
    assert set(sliced["inline_ui"]["messages"].keys()) == {"r-55"}
    # Original untouched
    assert len(frame["transcript"]) == 60
    assert "r-5" in frame["inline_ui"]["messages"]


def test_lazy_tool_details_eligibility_and_preserved_fields() -> None:
    big_args = {"command": "pytest " + ("x" * 400)}
    small_args = {"path": "foo.py"}
    frame = {
        "session_id": "s1",
        "transcript": [
            # 1. Eligible settled tool with bulky args/output/diff + preserved metadata
            {
                "id": "m1:c1",
                "kind": "tool",
                "tool_name": "bash",
                "tool_state": "done",
                "summary": "pytest suite",
                "details": {
                    "args": big_args,
                    "output": "O" * 5000,
                    "diff": "+a\n-b",
                    "partial": "p",
                    "delivery": {"state": "sent"},
                    "bridge_row": {"channel": "eng"},
                    "bridge_copy": "sent to #eng",
                },
            },
            # 2. Eligible settled tool with SMALL args <= 256 B (args preserved, output stripped)
            {
                "id": "m1:c2",
                "kind": "tool",
                "tool_name": "read",
                "tool_state": "done",
                "summary": "foo.py",
                "details": {"args": small_args, "output": "file contents"},
            },
            # 3. Eligible settled jobs/bridge tools with bulky args -> retain args.op only
            {
                "id": "m1:c3",
                "kind": "tool",
                "tool_name": "jobs",
                "tool_state": "done",
                "summary": "cancel job",
                "details": {"args": {"op": "cancel", "job_id": "x" * 300}, "output": "ok"},
            },
            # 3b. A todo row is rendered live by the inline todo card (its phases
            # replay from details.args), so the whole row is never stripped.
            {
                "id": "m1:c3b",
                "kind": "tool",
                "tool_name": "todo",
                "tool_state": "done",
                "summary": "update todos",
                "details": {"args": {"op": "write", "items": ["x" * 300]}, "output": "ok"},
            },
            # 3c. A bridge row keeps args.op: the condensed noun says "team message"
            # for a post and a generic team action otherwise.
            {
                "id": "m1:c3c",
                "kind": "tool",
                "tool_name": "bridge",
                "tool_state": "done",
                "summary": "sent",
                "details": {"args": {"op": "channel_post", "text": "x" * 300}, "output": "ok"},
            },
            # 4. Bare/repr summary keeps args intact
            {
                "id": "m1:c4",
                "kind": "tool",
                "tool_name": "bash",
                "tool_state": "done",
                "summary": "command='echo hi'",
                "details": {"args": big_args, "output": "hi"},
            },
            # 5. Running tool NEVER stripped
            {
                "id": "tc-running",
                "kind": "tool",
                "tool_name": "bash",
                "tool_state": "running",
                "summary": "long cmd",
                "details": {"args": big_args, "partial": "streaming..."},
            },
            # 6. Bang-mode user_run=True NEVER stripped
            {
                "id": "m1:c5",
                "kind": "tool",
                "tool_name": "bash",
                "tool_state": "done",
                "summary": "! ls",
                "details": {"user_run": True, "output": "file1\nfile2"},
            },
            # 7. Exempt media/ask tools NEVER stripped
            {
                "id": "m1:c6",
                "kind": "tool",
                "tool_name": "generate_image",
                "tool_state": "done",
                "summary": "cat",
                "details": {"args": big_args, "output": "img"},
            },
            {
                "id": "m1:c7",
                "kind": "tool",
                "tool_name": "ask",
                "tool_state": "done",
                "summary": "question",
                "details": {"args": big_args, "output": "yes"},
            },
            # 8. Non-tool row NEVER stripped
            {"id": "n1", "kind": "notice", "text": "info", "details": {"output": "keep"}},
        ],
    }

    stripped = lazy_tool_details_frame(frame, enabled=True)
    by_id = {r["id"]: r for r in stripped["transcript"]}

    # 1. Bulky settled bash: output/diff/partial/args stripped; delivery/bridge kept
    r1 = by_id["m1:c1"]
    assert r1["details_lazy"] is True
    assert set(r1["details"].keys()) == {"delivery", "bridge_row", "bridge_copy"}

    # 2. Small args preserved, output stripped
    r2 = by_id["m1:c2"]
    assert r2["details_lazy"] is True
    assert r2["details"] == {"args": small_args}

    # 3. jobs retains args.op (the condense noun splits on it)
    r3 = by_id["m1:c3"]
    assert r3["details_lazy"] is True
    assert r3["details"] == {"args": {"op": "cancel"}}

    # 3b. todo untouched: the inline todo cards replay from its args
    assert "details_lazy" not in by_id["m1:c3b"]
    orig_todo = next(r for r in frame["transcript"] if r["id"] == "m1:c3b")
    assert by_id["m1:c3b"] == orig_todo

    # 3c. bridge keeps args.op, sheds the payload
    r3c = by_id["m1:c3c"]
    assert r3c["details_lazy"] is True
    assert r3c["details"] == {"args": {"op": "channel_post"}}

    # 4. Repr summary keeps args, strips output
    r4 = by_id["m1:c4"]
    assert r4["details_lazy"] is True
    assert r4["details"] == {"args": big_args}

    # 5-8. Ineligible rows untouched (no details_lazy)
    for untouched_id in ("tc-running", "m1:c5", "m1:c6", "m1:c7", "n1"):
        assert "details_lazy" not in by_id[untouched_id]
        orig = next(r for r in frame["transcript"] if r["id"] == untouched_id)
        assert by_id[untouched_id] == orig


def test_entry_details_route_auth_404_live_and_durable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "cfg"
    sid = "deadbeef0001"
    sdir = cfg / "sessions" / sid
    sdir.mkdir(parents=True)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)

    tr = Transcript(sdir)
    asyncio.run(tr.append_message(Message.user("run tool", id="u-1")))
    asyncio.run(
        tr.append_message(
            Message.assistant(
                "calling",
                id="a-1",
                tool_calls=[ToolCall(id="call_xyz", name="bash", arguments={"command": "ls -la"})],
            )
        )
    )
    asyncio.run(
        tr.append_message(
            Message.tool_result(
                ToolResult(
                    tool_call_id="call_xyz",
                    tool_name="bash",
                    content=[TextContent(text="total 42\n")],
                )
            )
        )
    )

    daemon = MobileDaemon(port=0, password="pw", dial_registrants=False)
    with TestClient(build_app(daemon)) as client:
        # Unauthenticated -> 401
        assert client.get(f"/api/sessions/{sid}/entries/a-1:call_xyz/details").status_code == 401
        client.post("/login", data={"password": "pw"})

        # Exact durable row id (`a-1:call_xyz`) and live alias (`tc-call_xyz`) both resolve
        for eid in ("a-1:call_xyz", "tc-call_xyz"):
            resp = client.get(f"/api/sessions/{sid}/entries/{eid}/details")
            assert resp.status_code == 200
            body = resp.json()
            assert body["entry_id"] == eid
            assert "total 42" in body["details"]["output"]
            assert body["details"]["args"] == {"command": "ls -la"}

        # Missing entry -> 404 {"error": "entry not found"}
        r_miss = client.get(f"/api/sessions/{sid}/entries/tc-nope/details")
        assert r_miss.status_code == 404
        assert r_miss.json() == {"error": "entry not found"}

        # Unknown session -> 404
        assert client.get("/api/sessions/000000000000/entries/tc-x/details").status_code == 404

        # Live projection fast-path + ETag 304 + gzip on bulky details
        live_sid = "livebeef0002"
        live_rec = SessionRecord(
            pid=55123,
            kind="tui",
            session_id=live_sid,
            conversation_name="Live details",
            cwd="/tmp",
            model_label="claude-sonnet-4-5",
            control_port=0,
            control_key="",
        )
        live_entry = SessionEntry(live_rec)
        live_entry.projection = SessionProjection(
            session_id=live_sid,
            pid=55123,
            version=2,
            transcript=[
                TranscriptEntry(
                    id="tc-live1",
                    kind="tool",
                    tool_name="bash",
                    tool_state="done",
                    tool_call_id="live1",
                    summary="echo big",
                    details={"args": {"command": "echo big"}, "output": "x" * 4096},
                )
            ],
        )
        daemon.table.entries[55123] = live_entry
        r_live = client.get(
            f"/api/sessions/{live_sid}/entries/tc-live1/details",
            headers={"Accept-Encoding": "gzip"},
        )
        assert r_live.status_code == 200
        assert r_live.headers.get("content-encoding") == "gzip"
        assert r_live.headers.get("etag", "").startswith('W/"')
        assert r_live.json()["details"]["output"] == "x" * 4096
        r_live_304 = client.get(
            f"/api/sessions/{live_sid}/entries/tc-live1/details",
            headers={"If-None-Match": r_live.headers["etag"]},
        )
        assert r_live_304.status_code == 304
        assert r_live_304.content == b""


def test_history_details_lazy_strips_pages_and_expands_including_journal_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`GET /history?details=lazy` reuses the stream's lazy reducer, and every
    stripped row expands through the details route — including rows a cursor
    page below a compaction serves from the journal, which neither the live
    tail nor the durable fold's replay window holds."""
    cfg = tmp_path / "cfg"
    cfg.mkdir(parents=True)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    sid = "histlazy0001"
    sdir = cfg / "sessions" / sid
    sdir.mkdir(parents=True)
    tr = Transcript(sdir)
    big = "O" * 4000
    secret = "SECRET-OUTPUT-" + ("S" * 2000)

    async def _write() -> None:
        # Early tool-heavy turns behind a compaction: only a journal
        # `/history?before=` page reaches them.
        for t in range(2):
            await tr.append_message(Message.user(f"early {t}", id=f"eu{t}"))
            await tr.append_message(
                Message(
                    role="assistant",
                    content=[TextContent(text=f"early answer {t}")],
                    tool_calls=[
                        ToolCall(
                            id=f"ecall-{t}",
                            name="bash",
                            arguments={"command": "pytest " + "x" * 300},
                        ),
                        ToolCall(
                            id=f"todocall-{t}",
                            name="todo",
                            arguments={"phases": [{"items": [{"text": "step"}]}]},
                        ),
                    ],
                    stop_reason="toolUse",
                    id=f"ea{t}",
                )
            )
            await tr.append_message(
                Message(
                    role="tool",
                    content=[TextContent(text=secret if t == 0 else big)],
                    tool_call_id=f"ecall-{t}",
                    tool_name="bash",
                    id=f"eres-{t}",
                )
            )
            await tr.append_message(
                Message(
                    role="tool",
                    content=[TextContent(text="todo ok")],
                    tool_call_id=f"todocall-{t}",
                    tool_name="todo",
                    id=f"toderes-{t}",
                )
            )
        await tr.append_prune("eres-0", "[pruned: superseded]")
        await tr.append_compaction("summary of the early turns", "ku0", 1000)
        await tr.append_message(Message.user("kept question", id="ku0"))
        await tr.append_message(
            Message(
                role="assistant",
                content=[TextContent(text="kept answer")],
                tool_calls=[
                    ToolCall(id="kcall-0", name="bash", arguments={"command": "echo kept"})
                ],
                stop_reason="toolUse",
                id="ka0",
            )
        )
        await tr.append_message(
            Message(
                role="tool",
                content=[TextContent(text="kept output")],
                tool_call_id="kcall-0",
                tool_name="bash",
                id="kres-0",
            )
        )

    asyncio.run(_write())
    tr.close()

    daemon = MobileDaemon(port=0, password="pw", dial_registrants=False)
    with TestClient(build_app(daemon)) as client:
        client.post("/login", data={"password": "pw"})
        page1_full = client.get(f"/api/sessions/{sid}/history?limit=120&inline_ui=1")
        page1_lazy = client.get(f"/api/sessions/{sid}/history?limit=120&inline_ui=1&details=lazy")
        assert page1_full.status_code == 200 and page1_lazy.status_code == 200
        marker_id = page1_full.json()["entries"][0]["id"]
        page2_full = client.get(
            f"/api/sessions/{sid}/history?limit=120&before={marker_id}&inline_ui=1"
        )
        page2_lazy = client.get(
            f"/api/sessions/{sid}/history" f"?limit=120&before={marker_id}&inline_ui=1&details=lazy"
        )
        assert page2_full.status_code == 200 and page2_lazy.status_code == 200

        full_rows = page2_full.json()["entries"]
        lazy_rows = page2_lazy.json()["entries"]
        # Same rows, same order; a non-lazy client sees today's body exactly.
        assert [r["id"] for r in lazy_rows] == [r["id"] for r in full_rows]
        assert b"details_lazy" not in page2_full.content
        for row in full_rows:
            assert "details_lazy" not in row
        assert any(row["tool_name"] == "bash" and row["details"].get("output") for row in full_rows)

        # The journal page is far smaller ordered lazy.
        assert len(page2_lazy.content) < len(page2_full.content) // 2
        assert len(page1_lazy.content) < len(page1_full.content)

        # Bash tool rows shed output and bulky args and carry `details_lazy`.
        full_by_id = {row["id"]: row for row in full_rows}
        lazy_by_id = {row["id"]: row for row in lazy_rows}
        bash_lazy = [
            row for row in lazy_rows if row.get("details_lazy") and row["tool_name"] == "bash"
        ]
        assert len(bash_lazy) == 2
        for row in bash_lazy:
            assert "output" not in row["details"]
            assert "args" not in row["details"]
        # Non-tool rows are byte-identical.
        for full_row in full_rows:
            if full_row["kind"] != "tool":
                assert lazy_by_id[full_row["id"]] == full_row

        # The `todo` exemption holds on history pages too: its row is untouched.
        todo_id = next(row["id"] for row in full_rows if row["tool_name"] == "todo")
        assert "details_lazy" not in lazy_by_id[todo_id]
        assert lazy_by_id[todo_id] == full_by_id[todo_id]
        assert lazy_by_id[todo_id]["details"]["args"]["phases"]

        # Every lazy row expands through the details route to the non-lazy
        # payload: in the fold's window (page 1) and below the compaction
        # (page 2 journal rows), with the prune applied.
        p1_full_by_id = {row["id"]: row for row in page1_full.json()["entries"]}
        checked = 0
        for full_row, lazy_row in zip(
            [*page1_full.json()["entries"], *full_rows],
            [*page1_lazy.json()["entries"], *lazy_rows],
        ):
            if not lazy_row.get("details_lazy"):
                continue
            resp = client.get(f"/api/sessions/{sid}/entries/{lazy_row['id']}/details")
            assert resp.status_code == 200, (lazy_row["id"], resp.status_code)
            assert resp.json()["details"] == full_row["details"]
            assert full_row["details"]  # non-empty, so the equality is load-bearing
            checked += 1
        assert checked >= 3
        # The journal-page row below the compaction: pruned output stays
        # redacted through the expand route, never the pre-prune secret.
        pruned_expand = client.get(f"/api/sessions/{sid}/entries/ea0:ecall-0/details").json()[
            "details"
        ]
        assert "SECRET-OUTPUT" not in json.dumps(pruned_expand)
        assert p1_full_by_id  # page 1 ids were read for the zip above

        # Unknown ids stay 404 on a compacted session.
        assert client.get(f"/api/sessions/{sid}/entries/nope:nope/details").status_code == 404


def test_journal_details_lookup_is_anchored_on_the_message_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lazy journal-page tool row id (`<msg>:<call>`) resolves its details
    through an ANCHORED read of its message — the message prefix is tried
    first and every candidate probe is locate-only — instead of paying the
    decoding walk from EOF after a missed byte needle; a missing id on a
    compact journal stays on the bounded path too."""
    cfg = tmp_path / "cfg"
    cfg.mkdir(parents=True)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    sid = "anchored0001"
    sdir = cfg / "sessions" / sid
    sdir.mkdir(parents=True)
    tr = Transcript(sdir)

    async def _write() -> None:
        await tr.append_message(Message.user("early", id="eu0"))
        await tr.append_message(
            Message(
                role="assistant",
                content=[TextContent(text="early answer")],
                tool_calls=[
                    ToolCall(
                        id="ecall-0",
                        name="bash",
                        arguments={"command": "pytest " + "x" * 300},
                    )
                ],
                stop_reason="toolUse",
                id="ea0",
            )
        )
        await tr.append_message(
            Message(
                role="tool",
                content=[TextContent(text="O" * 4000)],
                tool_call_id="ecall-0",
                tool_name="bash",
                id="eres-0",
            )
        )
        await tr.append_compaction("summary", "ku0", 1000)
        await tr.append_message(Message.user("kept", id="ku0"))
        await tr.append_message(Message.assistant("done", id="ka0"))

    asyncio.run(_write())
    tr.close()

    import local_operator.mobile.durable as durable_mod

    real_read = durable_mod.read_transcript_page
    calls: list[dict[str, Any]] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        calls.append(
            {
                "around_id": kwargs.get("around_id"),
                "require_located_anchor": kwargs.get("require_located_anchor"),
            }
        )
        return real_read(*args, **kwargs)

    monkeypatch.setattr(durable_mod, "read_transcript_page", spy)

    daemon = MobileDaemon(port=0, password="pw", dial_registrants=False)
    with TestClient(build_app(daemon)) as client:
        client.post("/login", data={"password": "pw"})
        resp = client.get(f"/api/sessions/{sid}/entries/ea0:ecall-0/details")
        assert resp.status_code == 200
        assert resp.json()["details"]["output"] == "O" * 4000
        anchored = [c for c in calls if c["around_id"] is not None]
        # The message prefix answers first; the full row id is never tried.
        assert anchored[0]["around_id"] == "ea0"
        assert "ea0:ecall-0" not in [c["around_id"] for c in anchored]
        assert all(c["require_located_anchor"] is True for c in anchored)
        # A missing id on a compact journal costs no non-located (walking) read.
        calls.clear()
        miss = client.get(f"/api/sessions/{sid}/entries/nope:nope/details")
        assert miss.status_code == 404
        assert all(c["require_located_anchor"] is not False for c in calls)


def test_remote_session_history_bypasses_details_lazy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "cfg"
    cfg.mkdir(parents=True)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    remote_sid = "remotehistory1"
    full_entry = {
        "id": "m1:c1",
        "kind": "tool",
        "tool_name": "bash",
        "tool_state": "done",
        "summary": "ls",
        "details": {"args": {"command": "ls"}, "output": "z" * 4000},
    }
    import local_operator.mobile.remote_sessions as remote_mod

    monkeypatch.setattr(
        remote_mod,
        "resolve_owner",
        lambda _root, sid: (
            {"session_id": sid, "owner_device_id": "peer-1"} if sid == remote_sid else None
        ),
    )

    async def _fake_history(_root: Any, _row: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"entries": [full_entry], "has_more": False}

    monkeypatch.setattr(remote_mod, "visible_mesh_history", _fake_history)

    daemon = MobileDaemon(port=0, password="pw", dial_registrants=False)
    with TestClient(build_app(daemon)) as client:
        client.post("/login", data={"password": "pw"})
        resp = client.get(f"/api/sessions/{remote_sid}/history?limit=80&details=lazy")
        assert resp.status_code == 200
        entry = resp.json()["entries"][0]
        # Remote mesh history never strips and never stamps details_lazy.
        assert "details_lazy" not in entry
        assert entry["details"]["output"] == "z" * 4000


def _relay_switch_wire(
    app: Any, sid: str, auth: str
) -> tuple[dict[str, Any], int, dict[str, Any], int, dict[str, Any], int]:
    """One conversation switch's daemon reads, in one event loop: the compact
    seed, the legacy full frame (for comparison), and the `/history` page a
    scroll-up would ask for behind the seed."""

    async def call(path: str, query: str, *, first_event: bool) -> bytes:
        buf = bytearray()
        done = asyncio.Event()
        sent_req = False

        async def receive() -> dict[str, Any]:
            nonlocal sent_req
            if not sent_req:
                sent_req = True
                return {"type": "http.request", "body": b"", "more_body": False}
            await done.wait()
            return {"type": "http.disconnect"}

        async def send(msg: MutableMapping[str, Any]) -> None:
            if msg["type"] == "http.response.start":
                assert msg["status"] == 200
            elif msg["type"] == "http.response.body":
                buf.extend(msg.get("body", b""))
                if first_event:
                    if b"\n\n" in bytes(buf):
                        done.set()
                elif not msg.get("more_body", False):
                    done.set()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": query.encode("ascii"),
            "headers": [
                (b"host", b"test"),
                (b"cookie", auth.encode("latin-1")),
                (b"accept", b"text/event-stream" if first_event else b"application/json"),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 80),
        }
        await asyncio.wait_for(app(scope, receive, send), timeout=10.0)
        return bytes(buf)

    def first_payload(raw: bytes) -> tuple[str, int]:
        frame = raw.split(b"\n\n", 1)[0].decode("utf-8")
        payload = "".join(
            line[5:].strip() for line in frame.splitlines() if line.startswith("data:")
        )
        assert payload, f"no seed frame in {raw[:200]!r}"
        return payload, len(payload.encode("utf-8"))

    async def _run() -> tuple[dict[str, Any], int, dict[str, Any], int, dict[str, Any], int]:
        seed_raw = await call(
            f"/api/sessions/{sid}/events",
            "steer_journal_order=1&inline_ui=1&inline_ui_image_grid=1&tail=20&details=lazy&have=",
            first_event=True,
        )
        full_raw = await call(
            f"/api/sessions/{sid}/events",
            "steer_journal_order=1&inline_ui=1&inline_ui_image_grid=1&have=",
            first_event=True,
        )
        seed_payload, seed_bytes = first_payload(seed_raw)
        full_payload, full_bytes = first_payload(full_raw)
        seed = json.loads(seed_payload)
        full = json.loads(full_payload)
        oldest_seed = seed["transcript"][0]["id"]
        page_raw = await call(
            f"/api/sessions/{sid}/history",
            f"limit=120&before={oldest_seed}&inline_ui=1&inline_ui_image_grid=1",
            first_event=False,
        )
        return seed, seed_bytes, full, full_bytes, json.loads(page_raw), len(page_raw)

    return asyncio.run(_run())


def test_tail_seed_is_contiguous_so_a_relay_web_switch_is_one_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The compact seed (PR #6304) is the newest rows of ONE continuous
    transcript, so the relay web needs no second request to open a conversation:
    the wire says `transcript_has_older` with NO `transcript_head_pinned` (no pin
    = no hole for a mount fetch or head-completion auto-fill to fill), the seed's
    rows are the journal's own newest rows, and the rows behind them are one
    `/history` page away — what a scroll-up or the top slot asks for."""
    cfg = tmp_path / "cfg"
    cfg.mkdir(parents=True)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    sid = "tailseed0001"
    sdir = cfg / "sessions" / sid
    sdir.mkdir(parents=True)
    tr = Transcript(sdir)
    # Two turns of 12 tool calls: the newest 20 rows sit inside a turn's tool run,
    # so the seed is head-cut — the exact shape that used to wake the transcript's
    # eager mount fetch and then its head-completion auto-fill.
    for t in range(2):
        asyncio.run(tr.append_message(Message.user(f"task {t}", id=f"u-{t}")))
        for k in range(12):
            asyncio.run(
                tr.append_message(
                    Message.assistant(
                        "",
                        id=f"a-{t}-{k}",
                        tool_calls=[
                            ToolCall(
                                id=f"call{t}_{k}",
                                name="bash",
                                arguments={"command": f"echo {t}-{k}"},
                            )
                        ],
                    )
                )
            )
            asyncio.run(
                tr.append_message(
                    Message.tool_result(
                        ToolResult(
                            tool_call_id=f"call{t}_{k}",
                            tool_name="bash",
                            content=[TextContent(text="line of output\n" * 20)],
                        )
                    )
                )
            )
        asyncio.run(tr.append_message(Message.assistant(f"done {t}", id=f"f-{t}")))

    daemon = MobileDaemon(port=0, password="pw", dial_registrants=False)
    app = build_app(daemon)
    with TestClient(app) as client:
        login = client.post("/login", data={"password": "pw"}, follow_redirects=False)
        assert login.status_code in (200, 302, 303)
        auth = "; ".join(f"{k}={v}" for k, v in client.cookies.items())
    seed, seed_bytes, full, full_bytes, body, page_bytes = _relay_switch_wire(app, sid, auth)

    rows = seed["transcript"]
    assert len(rows) == 20
    # Contiguous tail: older rows exist, and no pin (a pin is the only hole).
    assert seed["transcript_has_older"] is True
    assert "transcript_head_pinned" not in seed
    # Head cut mid-turn: the seed starts inside a tool run, not at a user row.
    assert rows[0]["kind"] == "tool"
    # The seed is the journal's own newest rows — the same rows the reader saw
    # at the bottom of a full frame — and far smaller (lazy tool details).
    assert [r["id"] for r in rows] == [r["id"] for r in full["transcript"]][-20:]
    assert len(full["transcript"]) > 20
    assert seed_bytes < full_bytes // 2
    # History behind the seed is ONE `/history` page away: the read a scroll-up
    # or the top slot issues stays truthful and complete.
    assert body["has_more"] is False
    older_ids = [r["id"] for r in full["transcript"]][: -len(rows)]
    assert [r["id"] for r in body["entries"]] == older_ids
    print(
        f"tail seed: {len(rows)} rows {seed_bytes} B (full {len(full['transcript'])} rows "
        f"{full_bytes} B); one /history page {len(body['entries'])} rows {page_bytes} B"
    )


def test_remote_session_sse_bypasses_details_lazy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "cfg"
    cfg.mkdir(parents=True)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)

    remote_sid = "remote0001"
    fake_frame = {
        "session_id": remote_sid,
        "pid": 42,
        "version": 1,
        "transcript": [
            {
                "id": "m1:c1",
                "kind": "tool",
                "tool_name": "bash",
                "tool_state": "done",
                "summary": "ls",
                "details": {"args": {"command": "ls"}, "output": "z" * 4000},
            }
        ],
    }

    class _FakeRemoteView:
        def __init__(self) -> None:
            self.frame = fake_frame

        async def connect(self) -> None:
            return None

    class _FakeRemoteViews:
        async def acquire(self, _root: Any, _owner_row: Any) -> tuple[Any, asyncio.Queue[Any]]:
            return _FakeRemoteView(), asyncio.Queue()

        def release(self, _view: Any, _q: Any) -> None:
            return None

    import local_operator.mobile.remote_sessions as remote_mod

    monkeypatch.setattr(
        remote_mod,
        "resolve_owner",
        lambda _root, sid: (
            {"session_id": sid, "owner_device_id": "peer-1"} if sid == remote_sid else None
        ),
    )
    monkeypatch.setattr(remote_mod, "RemoteViews", lambda: _FakeRemoteViews())

    daemon = MobileDaemon(port=0, password="pw", dial_registrants=False)
    app = build_app(daemon)
    with TestClient(app) as client:
        login = client.post("/login", data={"password": "pw"}, follow_redirects=False)
        assert login.status_code in (200, 302, 303)
        cookie_hdr = "; ".join(f"{k}={v}" for k, v in client.cookies.items())

    async def _run() -> dict[str, Any]:
        got_seed: dict[str, Any] = {}
        disconnect = asyncio.Event()
        sent_req = False

        async def receive() -> dict[str, Any]:
            nonlocal sent_req
            if not sent_req:
                sent_req = True
                return {"type": "http.request", "body": b"", "more_body": False}
            await disconnect.wait()
            return {"type": "http.disconnect"}

        buf = b""

        async def send(msg: MutableMapping[str, Any]) -> None:
            nonlocal buf
            if msg["type"] == "http.response.start":
                assert msg["status"] == 200
            elif msg["type"] == "http.response.body":
                buf += msg.get("body", b"")
                if b"\n\n" in buf and not got_seed:
                    raw_frame = buf.split(b"\n\n", 1)[0].decode("utf-8")
                    for line in raw_frame.splitlines():
                        if line.startswith("data:"):
                            got_seed.update(json.loads(line[5:].strip()))
                    disconnect.set()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": f"/api/sessions/{remote_sid}/events",
            "raw_path": f"/api/sessions/{remote_sid}/events".encode("ascii"),
            "query_string": b"details=lazy&tail=40&have=",
            "headers": [
                (b"host", b"test"),
                (b"cookie", cookie_hdr.encode("latin-1")),
                (b"accept", b"text/event-stream"),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 80),
        }
        await asyncio.wait_for(app(scope, receive, send), timeout=5.0)
        assert got_seed
        return got_seed

    seed = asyncio.run(_run())
    row = seed["transcript"][0]
    # Remote sessions MUST keep full details and NEVER stamp details_lazy=True
    assert "details_lazy" not in row
    assert row["details"]["output"] == "z" * 4000


# ---------------------------------------------------------------------------
# 5. sessions_delta incremental list SSE
# ---------------------------------------------------------------------------


def test_sessions_delta_upsert_remove_order_and_omits_unchanged_capabilities() -> None:
    caps = {"projection_delta": {"available": True, "version": 1}, "huge": "x" * 4000}
    s1 = {"session_id": "s1", "conversation_name": "One", "streaming": False}
    s2 = {"session_id": "s2", "conversation_name": "Two", "streaming": False}
    f1 = {"sessions": [s1, s2], "degraded": [], "unread": {"count": 0}, "capabilities": caps}
    d1 = _frame_digest(f1)

    # Single-session title update, same order -> omits capabilities and order
    s2_updated = {**s2, "conversation_name": "Two (renamed)", "streaming": True}
    f2 = {
        "sessions": [s1, s2_updated],
        "degraded": [],
        "unread": {"count": 1},
        "capabilities": caps,
    }
    d2 = _frame_digest(f2)
    delta = build_sessions_delta(f1, d1, f2, d2)
    assert delta["base_digest"] == d1
    assert delta["digest"] == d2
    assert delta["upsert"] == [s2_updated]
    assert "remove" not in delta
    assert "order" not in delta
    assert delta["fields"] == {"unread": {"count": 1}}
    assert "capabilities" not in delta["fields"]
    assert _apply_sessions_delta(f1, d1, delta) == {**f2, "digest": d2}

    # Reorder + remove s1
    f3 = {"sessions": [s2_updated], "degraded": [], "unread": {"count": 1}, "capabilities": caps}
    d3 = _frame_digest(f3)
    delta_rm = build_sessions_delta(f2, d2, f3, d3)
    assert delta_rm["remove"] == ["s1"]
    assert delta_rm["order"] == ["s2"]
    assert "upsert" not in delta_rm
    assert _apply_sessions_delta(f2, d2, delta_rm) == {**f3, "digest": d3}


# ---------------------------------------------------------------------------
# 6. Dual-socket suppress_projections=True (RuntimeServer + AttachClient)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_suppress_projections_sends_welcome_and_skips_subsequent_broadcasts() -> None:
    from local_operator.session.runtime.server import RuntimeServer, _ClientConn

    # Verify _projection_recipients excludes suppress_projections=True while keeping
    # normal attach + daemon connections intact.
    server = object.__new__(RuntimeServer)
    server.phone_watchers = 1  # type: ignore[attr-defined]
    w_daemon = object()
    w_suppressed = object()
    w_normal = object()
    conn_daemon = _ClientConn(
        writer=w_daemon, kind="daemon", watch_gated_projections=True  # type: ignore[arg-type]
    )
    conn_suppressed = _ClientConn(
        writer=w_suppressed, kind="attach", suppress_projections=True  # type: ignore[arg-type]
    )
    conn_normal = _ClientConn(
        writer=w_normal, kind="attach", suppress_projections=False  # type: ignore[arg-type]
    )
    server._clients = {  # type: ignore[attr-defined]
        id(w_daemon): conn_daemon,
        id(w_suppressed): conn_suppressed,
        id(w_normal): conn_normal,
    }
    recipients = server._projection_recipients()
    assert conn_daemon in recipients
    assert conn_normal in recipients
    assert conn_suppressed not in recipients

    # Verify AttachClient sends suppress_projections: True in auth and accepts welcome
    received_auth: list[dict[str, Any]] = []
    welcomed: list[SessionProjection] = []

    async def fake_owner(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        raw_auth = await reader.readline()
        received_auth.append(json.loads(raw_auth.decode("utf-8")))
        welcome = {
            "op": "welcome",
            "data": SessionProjection(session_id="sess-sup", pid=777, version=1).to_json(),
        }
        writer.write(json.dumps(welcome).encode("utf-8") + b"\n")
        await writer.drain()
        await reader.readline()
        writer.close()

    tcp = await asyncio.start_server(fake_owner, "127.0.0.1", 0)
    port = tcp.sockets[0].getsockname()[1]
    try:
        rec = SessionRecord(
            pid=777,
            kind="tui",
            session_id="sess-sup",
            conversation_name="sup",
            cwd="/tmp",
            model_label="m",
            control_port=port,
            control_key="secret",
        )
        client = AttachClient(
            welcomed.append,
            lambda _r: None,
            locality="remote",
            origin="mobile",
            suppress_projections=True,
        )
        await client.connect(rec, "sess-sup")
        assert received_auth[0].get("suppress_projections") is True
        assert len(welcomed) == 1
        assert welcomed[0].session_id == "sess-sup"
        client.close()
    finally:
        tcp.close()
        await tcp.wait_closed()


# ---------------------------------------------------------------------------
# 7. to_json() parity vs legacy asdict + isolation from mutation
# ---------------------------------------------------------------------------


def _legacy_projection_to_json(proj: SessionProjection) -> dict[str, Any]:
    def _legacy_entry(row: TranscriptEntry) -> dict[str, Any]:
        d = asdict(row)
        d.pop("_inline_ui_source", None)
        if not row.files:
            d.pop("files", None)
        if not row.stop_reason:
            d.pop("stop_reason", None)
        if not row.calls_tools:
            d.pop("calls_tools", None)
        if not row.custom_type:
            d.pop("custom_type", None)
        if not row.terminal:
            d.pop("terminal", None)
        if not row.invocation_start:
            d.pop("invocation_start", None)
        if row.kind != "user" or row.fork_point is not True:
            d.pop("fork_point", None)
        if row.ask_caption_safe is None:
            d.pop("ask_caption_safe", None)
        return d

    data = asdict(proj)
    # Recursive asdict follows today's TodoItem fields. Freeze the original
    # three-key wire shape and order for both the session and its children.
    for owner in [data, *data["subagents"]]:
        for phase in owner["todos"]:
            phase["items"] = [
                {"text": item["text"], "status": item["status"], "reason": item["reason"]}
                for item in phase["items"]
            ]
    if not proj.settings_results:
        data.pop("settings_results", None)
    if proj.effective_identity is None:
        data.pop("effective_identity", None)
    if proj.transcript:
        data["transcript"] = [_legacy_entry(row) for row in proj.transcript]
    if not proj.transcript_head_pinned:
        data.pop("transcript_head_pinned", None)
    data.pop("transcript_opener_absent", None)
    if not proj.transcript_has_older:
        data.pop("transcript_has_older", None)
    if not proj.steer_journal_order:
        data.pop("steer_journal_order", None)
    if proj.peer_cycles is None:
        data.pop("peer_cycles", None)
    data["pending"] = proj.pending.to_json() if proj.pending else None
    if proj.asks is not None:
        data["asks"] = [row.to_json() for row in proj.asks]
    if proj.asks is None:
        data.pop("asks", None)
    if proj.asks_open is None:
        data.pop("asks_open", None)
    if proj.ask_proof is None:
        data.pop("ask_proof", None)
    if proj.heartbeat_stale is None:
        data.pop("heartbeat_stale", None)
    if proj.spend_channels is None:
        data.pop("spend_channels", None)
    if not proj.supplements:
        data.pop("supplements", None)
    return data


def test_session_projection_to_json_matches_legacy_asdict_byte_for_byte() -> None:
    populated = SessionProjection(
        session_id="s-parity",
        pid=42,
        kind="tui",
        conversation_name="Parity check",
        cwd="/tmp/work",
        model_label="claude-sonnet-4-5",
        model_selector="anthropic/claude-sonnet-4-5",
        effort="high",
        effort_ladder=["low", "medium", "high"],
        streaming=True,
        activity="responding",
        activity_started_s=1.5,
        stop_reason="toolUse",
        cut_off=False,
        queued_count=1,
        ended=False,
        degraded=False,
        heartbeat_stale=False,
        transcript=[
            TranscriptEntry(
                id="u-1",
                kind="user",
                text="hi",
                images=[{"index": 0, "mime_type": "image/png"}],
                files=[{"index": 0, "name": "a.pdf"}],
                invocation_start=True,
                fork_point=True,
            ),
            TranscriptEntry(
                id="a-1",
                kind="assistant",
                text="calling",
                stop_reason="toolUse",
                calls_tools=True,
                fork_point=True,  # Even a stray flag must not reach the wire on a non-user row.
                _inline_ui_source="marked",
            ),
            TranscriptEntry(
                id="a-1:c1",
                kind="tool",
                tool_call_id="c1",
                tool_name="bash",
                tool_state="done",
                summary="ls",
                details={"args": {"command": "ls"}, "output": "ok"},
                ask_caption_safe=True,
            ),
            TranscriptEntry(
                id="n-1",
                kind="notice",
                text="stopped",
                custom_type="session_incident",
                terminal=True,
            ),
            TranscriptEntry(id="u-2", kind="user", text="continue"),
        ],
        transcript_head_pinned=True,
        transcript_opener_absent=True,
        transcript_has_older=True,
        steer_journal_order={"st-1": "a-1"},
        peer_cycles=1,
        todos=[
            TodoPhase(name="Phase 1", items=[TodoItem(text="step", status="done", reason="ok")])
        ],
        subagents=[
            SubagentRow(
                job_id="j1",
                label="worker",
                status="completed",
                todos=[TodoPhase(name="Todos", items=[TodoItem(text="sub", status="pending")])],
                ancestors=["root"],
                ancestor_ids=["j0"],
                child_ids=[],
                peer_ids=["j2"],
            )
        ],
        pending=PendingRequest(
            request_id="req-1",
            kind="ask",
            title="Proceed?",
            options=[AskOptionWire(label="Yes", description="Continue")],
        ),
        pending_count=1,
        asks=[PendingAskWire(ask_id="ask-1", status="open")],
        asks_open=1,
        usage={"input": 100, "output": 50},
        cumulative_parent_cost=0.05,
        child_costs={"j1": 0.01},
        subagent_cost=0.01,
        subagent_cost_knowledge="exact",
        cost_knowledge="exact",
        context_tokens=150,
        context_window=200000,
        context_is_estimate=False,
        spend_channels={"total_micro": 50000, "rows": []},
        version=7,
        attention={"kind": "complete", "token": "tok-1"},
        supplements={"a-1": {"version": 1, "kind": "document"}},
        settings_results={"model": {"request_id": "r1", "ok": True}},
        effective_identity={"speaker": "coder", "team": "lop", "role_of_speaker": "coder"},
        # asdict copies this dict on the legacy path, as to_json copies it on the
        # real one; both must emit the same bytes.
        ask_proof={"counts": True, "reason": "ok"},
    )
    expected = _legacy_projection_to_json(populated)
    original = json.dumps(expected)
    assert json.dumps(populated.to_json()) == original

    # Only the selected pending item gets an extra key. A stale selection on
    # the resolved parent must not change its bytes, even while the child runs.
    populated.todos[0].items[0].active = True
    child = populated.subagents[0].todos[0].items[0]
    child.active = True
    expected["subagents"][0]["todos"][0]["items"][0]["active"] = True
    assert json.dumps(populated.to_json()) == json.dumps(expected)
    child.active = False
    assert json.dumps(populated.to_json()) == original

    # Sparse defaults projection parity
    minimal = SessionProjection(session_id="s-min", pid=0)
    assert json.dumps(minimal.to_json()) == json.dumps(_legacy_projection_to_json(minimal))

    # Mutation isolation: editing serialized dict never mutates source projection
    serialized = populated.to_json()
    serialized["transcript"][2]["details"]["output"] = "MUTATED"
    serialized["attention"]["kind"] = "MUTATED"
    assert populated.transcript[2].details["output"] == "ok"
    assert populated.attention["kind"] == "complete"


# ---------------------------------------------------------------------------
# 8. Cache decoupling, lazy child todos, stat caches, RequestLog, Yamux
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_invalidate_merged_summaries_keeps_durable_scan_warm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "cfg"
    sdir = cfg / "sessions" / "a1b2c3d4e501"
    sdir.mkdir(parents=True)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    await Transcript(sdir).append_message(Message.user("hello", id="u-1"))

    from local_operator import resume as resume_module

    scans = {"n": 0}
    real_rows = resume_module.recent_session_rows

    def counting_rows(config_dir, limit=None, *, strict=False, include_temporary=False):
        scans["n"] += 1
        return real_rows(config_dir, limit, strict=strict)

    monkeypatch.setattr(resume_module, "recent_session_rows", counting_rows)
    table = SessionTable()
    await table.summaries()
    assert scans["n"] == 1
    # Merged-only invalidation (e.g. POST /seen, pin, tag) keeps durable cache warm!
    table.invalidate_merged_summaries()
    await table.summaries()
    assert scans["n"] == 1
    # Structural invalidation forces durable rescan
    table.invalidate_durable_rows()
    await table.summaries()
    assert scans["n"] == 2


def test_lazy_child_todos_skipped_in_durable_projection_and_loaded_in_subagent_detail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "cfg"
    root_sid = "aa0000000001"
    child_sid = "cc0000000001"
    root_dir = cfg / "sessions" / root_sid
    child_dir = cfg / "sessions" / child_sid
    root_dir.mkdir(parents=True)
    child_dir.mkdir(parents=True)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)

    asyncio.run(Transcript(root_dir).append_message(Message.user("root", id="r-1")))
    asyncio.run(Transcript(child_dir).append_message(Message.user("child", id="c-1")))
    asyncio.run(
        Transcript(child_dir).append_custom(
            "todo_snapshot", {"items": [{"text": "Finish audit", "status": "done"}]}
        )
    )
    asyncio.run(
        Transcript(root_dir).append_custom(
            "subagent_roster",
            {
                "jobs": [{"id": "job-1", "status": "completed"}],
                "records": [
                    {
                        "job_id": "job-1",
                        "label": "Auditor",
                        "outcome": "completed",
                        "session_dir": str(child_dir),
                    }
                ],
            },
        )
    )

    _durable_fold_cache().invalidate_all()
    # Cold durable projection performs zero child disk todo reads
    proj = _durable_projection(root_sid)
    assert proj is not None
    assert proj.subagents[0].todos == []

    # api_subagent_detail lazily loads the child's todo_snapshot on demand!
    daemon = MobileDaemon(port=0, password="pw", dial_registrants=False)
    with TestClient(build_app(daemon)) as client:
        client.post("/login", data={"password": "pw"})
        resp = client.get(f"/api/sessions/{root_sid}/agents/job-1")
        assert resp.status_code == 200
        todos = resp.json()["todos"]
        assert len(todos) == 1
        assert todos[0]["items"][0]["text"] == "Finish audit"


def test_push_handle_and_agent_avatar_stat_caches_observe_rotations(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    key_file = push_handles.key_path(cfg)
    key1 = b"A" * 32
    key_file.write_bytes(key1)
    assert push_handles._read_key(key_file) == key1
    # Cached hit
    assert push_handles._read_key(key_file) == key1
    # Rotate via atomic replace (new inode) -> immediately observed
    key2 = b"B" * 32
    tmp_key = cfg / "push-handle.key.tmp"
    tmp_key.write_bytes(key2)
    os.replace(tmp_key, key_file)
    assert push_handles._read_key(key_file) == key2
    # Delete -> immediately returns None
    key_file.unlink()
    assert push_handles._read_key(key_file) is None

    # agent_avatar attachment.json stat cache
    sdir = cfg / "sessions" / "sess1"
    sdir.mkdir(parents=True)
    att = sdir / "attachment.json"
    att.write_text(json.dumps({"agent": "coder"}), encoding="utf-8")
    assert agent_avatar._read_attachment_agent(cfg, "sess1") == "coder"
    tmp_att = sdir / "attachment.json.tmp"
    tmp_att.write_text(json.dumps({"agent": "reviewer"}), encoding="utf-8")
    os.replace(tmp_att, att)
    assert agent_avatar._read_attachment_agent(cfg, "sess1") == "reviewer"
    att.unlink()
    assert agent_avatar._read_attachment_agent(cfg, "sess1") == ""


def test_request_log_offloads_off_loop_with_no_ring_and_immediate_visibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    log_file = tmp_path / "requests.log"
    req_log = RequestLog(log_file)
    assert not hasattr(req_log, "ring")

    daemon = MobileDaemon(port=0, password="pw", dial_registrants=False)
    app = req_log.middleware(build_app(daemon), skip=frozenset({"/healthz"}))
    try:
        with TestClient(app) as client:
            resp = client.post("/login", data={"password": "pw"}, follow_redirects=False)
            assert resp.status_code == 303
            # Immediately visible on disk without calling req_log.close()!
            lines = [json.loads(line) for line in log_file.read_text().splitlines() if line.strip()]
            assert any(line["path"] == "/login" and line["status"] == 303 for line in lines)
    finally:
        req_log.close()


@pytest.mark.asyncio
async def test_yamux_stream_write_slices_at_write_data_chunk_and_preserves_max_data_frame() -> None:
    assert yamux.MAX_DATA_FRAME == 262144
    assert yamux.WRITE_DATA_CHUNK == 32768

    sent_frames: list[tuple[int, int, int, int, bytes]] = []

    async def capture(raw: bytes) -> None:
        ver, ftype, flags, sid, length = yamux.HEADER.unpack_from(raw)
        assert ver == yamux.VERSION
        sent_frames.append((ftype, flags, sid, length, raw[yamux.HEADER_SIZE :]))

    session = yamux.Session(capture, client=True)
    stream = await session.open_stream()
    sent_frames.clear()
    payload = b"Z" * 100_000
    await stream.write(payload)
    data_frames = [f for f in sent_frames if f[0] == yamux.TYPE_DATA]
    assert [f[3] for f in data_frames] == [32768, 32768, 32768, 1696]
    assert b"".join(f[4] for f in data_frames) == payload


@pytest.mark.asyncio
async def test_notify_list_changed_gated_during_pure_token_streaming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pure token streaming repaints must NOT wake list subscribers; title/streaming flips MUST."""
    cfg = tmp_path / "cfg"
    sid = "57ea00000001"
    (cfg / "sessions" / sid).mkdir(parents=True)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)

    daemon = MobileDaemon(port=0, password="pw", dial_registrants=False)
    server_writer: list[asyncio.StreamWriter] = []
    ready_ev = asyncio.Event()

    async def fake_rt(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readline()
        server_writer.append(writer)
        welcome = {
            "op": "welcome",
            "data": SessionProjection(
                session_id=sid,
                pid=88881,
                conversation_name="Original",
                streaming=True,
                version=1,
                transcript=[TranscriptEntry(id="a-1", kind="assistant", text="A", final=False)],
            ).to_json(),
        }
        writer.write(json.dumps(welcome).encode("utf-8") + b"\n")
        await writer.drain()
        ready_ev.set()
        while await reader.readline():
            pass

    tcp = await asyncio.start_server(fake_rt, "127.0.0.1", 0)
    port = tcp.sockets[0].getsockname()[1]
    rec = SessionRecord(
        pid=88881,
        kind="tui",
        session_id=sid,
        conversation_name="Original",
        cwd="/tmp",
        model_label="m",
        control_port=port,
        control_key="k",
    )
    entry = SessionEntry(rec)
    daemon.table.entries[rec.pid] = entry
    dial_task = asyncio.create_task(daemon_module._dial(daemon, entry))
    try:
        await asyncio.wait_for(entry.ready.wait(), timeout=5.0)
        calls = 0
        orig = daemon.table.notify_list_changed

        def _count() -> None:
            nonlocal calls
            calls += 1
            orig()

        daemon.table.notify_list_changed = _count  # type: ignore[method-assign]
        w = server_writer[0]
        # Push 10 pure token streaming frames (only assistant text & version change)
        for v in range(2, 12):
            frame = {
                "op": "projection",
                "data": SessionProjection(
                    session_id=sid,
                    pid=88881,
                    conversation_name="Original",
                    streaming=True,
                    version=v,
                    transcript=[
                        TranscriptEntry(id="a-1", kind="assistant", text="A" * v, final=False)
                    ],
                ).to_json(),
            }
            w.write(json.dumps(frame).encode("utf-8") + b"\n")
            await w.drain()
        for _ in range(100):
            if entry.projection is not None and entry.projection.version >= 11:
                break
            await asyncio.sleep(0.01)
        assert entry.projection is not None and entry.projection.version == 11
        assert calls == 0, f"expected 0 list notifications during token streaming, got {calls}"

        # Now flip streaming -> False (list-visible change): MUST notify once!
        done_frame = {
            "op": "projection",
            "data": SessionProjection(
                session_id=sid,
                pid=88881,
                conversation_name="Original",
                streaming=False,
                version=12,
                transcript=[TranscriptEntry(id="a-1", kind="assistant", text="A" * 11, final=True)],
            ).to_json(),
        }
        w.write(json.dumps(done_frame).encode("utf-8") + b"\n")
        await w.drain()
        for _ in range(100):
            if entry.projection is not None and entry.projection.version >= 12:
                break
            await asyncio.sleep(0.01)
        assert calls == 1
    finally:
        dial_task.cancel()
        try:
            await dial_task
        except (asyncio.CancelledError, Exception):
            pass
        for w in server_writer:
            w.close()
        tcp.close()
        await tcp.wait_closed()


@pytest.mark.asyncio
async def test_sessions_delta_live_sse_stream_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GET /api/sessions/events?delta=1 emits stamped seed then compact sessions_delta."""
    cfg = tmp_path / "cfg"
    sid = "115700000001"
    (cfg / "sessions" / sid).mkdir(parents=True)
    await Transcript(cfg / "sessions" / sid).append_message(Message.user("hi", id="u-1"))
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)

    daemon = MobileDaemon(port=0, password="pw", dial_registrants=False)
    rec = SessionRecord(
        pid=77701,
        kind="tui",
        session_id=sid,
        conversation_name="Alpha",
        cwd="/tmp",
        model_label="m",
        control_port=0,
        control_key="k",
    )
    entry = SessionEntry(rec)
    entry.projection = SessionProjection(
        session_id=sid, pid=77701, conversation_name="Alpha", streaming=False, version=1
    )
    daemon.table.entries[rec.pid] = entry
    app = build_app(daemon)
    endpoint = next(
        r.endpoint for r in app.routes if isinstance(r, Route) and r.path == "/api/sessions/events"
    )
    from starlette.requests import Request

    from local_operator.mobile.auth import COOKIE_NAME, sign_cookie

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/api/sessions/events",
        "query_string": b"delta=1",
        "headers": [(b"cookie", f"{COOKIE_NAME}={sign_cookie('pw')}".encode("ascii"))],
    }
    resp = await endpoint(Request(scope))
    seed_raw = await anext(resp.body_iterator)
    assert seed_raw.startswith("event: sessions\n")
    seed_data = json.loads(seed_raw.split("data: ", 1)[1].strip())
    seed_digest = seed_data["digest"]
    assert seed_digest

    # Mutate live entry title & notify
    entry.projection = SessionProjection(
        session_id=sid, pid=77701, conversation_name="Beta", streaming=True, version=2
    )
    daemon.table.invalidate_merged_summaries()
    daemon.table.notify_list_changed()

    update_raw = await asyncio.wait_for(anext(resp.body_iterator), timeout=3.0)
    await resp.body_iterator.aclose()
    assert update_raw.startswith("event: sessions_delta\n")
    delta_data = json.loads(update_raw.split("data: ", 1)[1].strip())
    assert delta_data["base_digest"] == seed_digest
    assert delta_data["digest"] != seed_digest
    assert len(delta_data["upsert"]) == 1
    assert delta_data["upsert"][0]["conversation_name"] == "Beta"
    assert "capabilities" not in (delta_data.get("fields") or {})


# ---------------------------------------------------------------------------
# Wave 1 remediation regression tests (MAJOR-1..3, MINOR-1..3)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_prepare_phone_record_suppresses_attach_projections_on_runtime_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR-1: phone-started sessions suppress AttachClient broadcasts while _dial streams."""
    from typing import cast

    from local_operator.session.runtime.server import RuntimeServer

    cfg = tmp_path / "cfg"
    cfg.mkdir(parents=True)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)

    sid = "beef12340001"

    class _MiniHandle:
        def __init__(self) -> None:
            self._projection = SessionProjection(
                session_id=sid,
                pid=0,
                kind="tui",
                conversation_name="Prepared",
                cwd=str(tmp_path),
                model_label="m",
                version=1,
            )

        @property
        def session_projection_seed(self) -> SessionProjection:
            return self._projection

        def subscribe(self, fn: Any) -> Any:
            self.repaint = fn
            return lambda: None

        async def refresh(self) -> None:
            return None

    handle = _MiniHandle()
    server = RuntimeServer(cast(Any, handle), kind="tui")
    server.start()
    daemon = MobileDaemon(port=0, password="pw", dial_registrants=True)
    try:
        from local_operator.session.runtime import registry

        record: SessionRecord | None = None
        for _ in range(50):
            found = [r for r, state in registry.scan() if state == "live" and r.session_id == sid]
            if found:
                record = found[0]
                break
            await asyncio.sleep(0.05)
        assert record is not None

        phone_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        daemon.table.session_subscribers[sid] = {phone_q}
        await daemon._prepare_phone_record(record)
        assert record.pid in daemon.table.entries
        daemon.notify_watch_transition(record.pid, watching=True)
        for _ in range(50):
            if server.phone_watchers >= 1:
                break
            await asyncio.sleep(0.02)
        assert server.phone_watchers >= 1

        recipients = server._projection_recipients()
        kinds = [conn.kind for conn in recipients]
        assert kinds == ["daemon"]
        assert any(c.kind == "attach" and c.suppress_projections for c in server._clients.values())

        # Also verify an in-flight _dial task (before ready/writer) suppresses attach projections.
        daemon.release_phone_view(sid)
        entry = daemon.table.entries[record.pid]
        if entry.writer is not None:
            entry.writer.close()
        entry.writer = None
        entry.ready.clear()
        old_dial = daemon._dial_tasks.pop(record.pid, None)
        if old_dial is not None:
            old_dial.cancel()
        blocker = asyncio.Event()

        async def _wait_in_flight() -> None:
            await blocker.wait()

        in_flight = asyncio.create_task(_wait_in_flight())
        daemon._dial_tasks[record.pid] = in_flight
        try:
            await daemon._connect_phone(record)
            assert any(
                c.kind == "attach" and c.suppress_projections for c in server._clients.values()
            )
        finally:
            blocker.set()
            await in_flight
    finally:
        daemon.table.session_subscribers.pop(sid, None)
        await daemon.close_phone_views()
        for task in list(daemon._dial_tasks.values()):
            task.cancel()
        if daemon._dial_tasks:
            await asyncio.gather(*daemon._dial_tasks.values(), return_exceptions=True)
        server.close()


def test_durable_fold_cache_respects_hide_cross_session_toggle_without_invalidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR-2: toggling hide_cross_session without invalidate_all() never poisons capped fold."""
    cfg = tmp_path / "cfg"
    sid = "c0ffeec0ffee"
    sdir = cfg / "sessions" / sid
    sdir.mkdir(parents=True)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)

    tr = Transcript(sdir)
    asyncio.run(tr.append_message(Message.user("ping peer", id="u-1")))
    asyncio.run(
        tr.append_message(
            Message.assistant(
                "sending",
                id="a-1",
                tool_calls=[
                    ToolCall(
                        id="c-send",
                        name="send",
                        arguments={"target": "other", "message": "secret"},
                    )
                ],
            )
        )
    )
    asyncio.run(
        tr.append_message(
            Message.tool_result(
                ToolResult(
                    tool_call_id="c-send",
                    tool_name="send",
                    content=[TextContent(text="delivered")],
                )
            )
        )
    )
    _durable_fold_cache().invalidate_all()

    hidden = False
    monkeypatch.setattr("local_operator.cross_session.cross_session_hidden", lambda: hidden)
    monkeypatch.setattr("local_operator.mobile.projection.cross_session_hidden", lambda: hidden)

    p_shown = _durable_projection(sid)
    assert p_shown is not None
    assert any(row.tool_name == "send" for row in p_shown.transcript)

    # Flip hide_cross_session -> True WITHOUT calling invalidate_all()
    hidden = True
    p_hidden = _durable_projection(sid)
    assert p_hidden is not None
    assert not any(row.tool_name == "send" for row in p_hidden.transcript)

    # Flip back -> False restores the cross-session row
    hidden = False
    p_restored = _durable_projection(sid)
    assert p_restored is not None
    assert any(row.tool_name == "send" for row in p_restored.transcript)


@pytest.mark.asyncio
async def test_summaries_refreshes_durable_rows_when_monotonic_below_ttl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR-3: cold and invalidated SessionTable refreshes durable rows when monotonic() < 10s."""
    cfg = tmp_path / "cfg"
    sid = "100000000001"
    sdir = cfg / "sessions" / sid
    sdir.mkdir(parents=True)
    await Transcript(sdir).append_message(Message.user("hello", id="u-1"))
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    monkeypatch.setattr(daemon_module.time, "monotonic", lambda: 3.0)

    table = SessionTable()
    cold_rows = await table.summaries()
    assert any(r["session_id"] == sid for r in cold_rows)

    # Add a second session, structurally invalidate while monotonic() is still 3.0
    sid2 = "100000000002"
    sdir2 = cfg / "sessions" / sid2
    sdir2.mkdir(parents=True)
    await Transcript(sdir2).append_message(Message.user("second", id="u-2"))
    table.invalidate_durable_rows()
    rebuilt_rows = await table.summaries()
    ids = {r["session_id"] for r in rebuilt_rows}
    assert {sid, sid2}.issubset(ids)


@pytest.mark.asyncio
async def test_request_log_records_entry_when_send_raises_on_response_start(
    tmp_path: Path,
) -> None:
    """MINOR-1: if send() raises on http.response.start, the failed request is still logged."""
    log_path = tmp_path / "requests.log"
    req_log = RequestLog(log_path)

    async def inner_app(scope: Any, receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok", "more_body": False})

    wrapped = req_log.middleware(inner_app)

    async def boom_send(msg: MutableMapping[str, Any]) -> None:
        raise RuntimeError("client disconnected during start")

    async def dummy_receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/api/sessions",
        "headers": [],
    }
    with pytest.raises(RuntimeError, match="client disconnected"):
        await wrapped(scope, dummy_receive, boom_send)
    req_log.close()

    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(lines) == 1
    assert lines[0]["path"] == "/api/sessions"
    assert lines[0]["status"] == 500


@pytest.mark.asyncio
async def test_push_maintenance_runs_tick_then_heartbeat_sequentially_and_isolates_count_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MINOR-2: detached push task runs tick -> heartbeat sequentially and catches count errors."""
    daemon = MobileDaemon(port=0, password="pw", dial_registrants=False)
    order: list[str] = []
    done_ev = asyncio.Event()

    async def broken_count() -> None:
        order.append("count_err")
        raise RuntimeError("transient attention read failure")

    class _FakeWorker:
        def tick(self) -> None:
            order.append("worker_tick")

    class _FakeLane:
        def heartbeat(self) -> None:
            order.append("lane_heartbeat")
            done_ev.set()

    monkeypatch.setattr(daemon, "_maybe_refresh_push_count_on_scan", broken_count)
    monkeypatch.setattr(daemon, "_maybe_arm_push_lane", lambda: asyncio.sleep(0))
    worker = _FakeWorker()
    lane = _FakeLane()

    # Run via detached maintenance helper directly: count error is caught, heartbeat still runs
    task = asyncio.create_task(daemon._run_push_maintenance(worker, lane))
    await asyncio.wait_for(task, timeout=2.0)
    assert order == ["count_err", "lane_heartbeat"]

    # When count succeeds, tick strictly precedes heartbeat
    order.clear()
    monkeypatch.setattr(daemon, "_maybe_refresh_push_count_on_scan", lambda: asyncio.sleep(0))
    task2 = asyncio.create_task(daemon._run_push_maintenance(worker, lane))
    await asyncio.wait_for(task2, timeout=2.0)
    assert order == ["worker_tick", "lane_heartbeat"]


@pytest.mark.asyncio
async def test_gzip_middleware_merges_multiple_accept_encoding_headers() -> None:
    """MINOR-3: multiple Accept-Encoding header lines are joined before negotiation."""
    payload = json.dumps({"items": ["x" * 200 for _ in range(20)]}).encode("utf-8")

    async def inner_app(scope: Any, receive: Any, send: Any) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send({"type": "http.response.body", "body": payload, "more_body": False})

    mw = daemon_module._GzipMiddleware(inner_app)
    sent: list[MutableMapping[str, Any]] = []

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(msg: MutableMapping[str, Any]) -> None:
        sent.append(msg)

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/api/test",
        "headers": [
            (b"accept-encoding", b"br"),
            (b"accept-encoding", b"gzip"),
        ],
    }
    await mw(scope, receive, send)
    start = next(m for m in sent if m["type"] == "http.response.start")
    hdrs = {k.decode().lower(): v.decode() for k, v in start["headers"]}
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    assert hdrs.get("content-encoding") == "gzip"
    assert "accept-encoding" in hdrs.get("vary", "").lower()
    assert gzip.decompress(body) == payload
