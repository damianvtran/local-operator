"""An in-process fake of the Radient Voice Lock Stage B hub (Hop 1, plan §3.1).

A real Starlette app served by a real uvicorn on ``127.0.0.1:0``, so the client
under test goes through httpx, the WebSocket upgrade and real close frames — no
mocked transport. It implements the frozen contract's observable rules:

* ``POST /v1/tools/transcriptions/live-ticket``: Bearer required; issues single
  use ``vlt_`` tickets bound to a ``vls_`` session id, honouring
  ``resume_session_id``; a test may queue canned refusals (status, code).
* ``GET /v1/tools/transcriptions/live``: refuses ``?ticket=`` (400) and an
  unknown/reused ticket (401 ``live_ticket_invalid``) with an HTTP denial; then
  runs the next queued per-connection SCRIPT (default: ``session.ready`` and
  read until the client closes), recording every frame the client sent.

Synthetic ids and tokens only. Shared by ``tests/unit/stt/test_radient_live.py``
and ``tests/unit/server/test_desktop_voice_live.py``.
"""

from __future__ import annotations

import contextlib
import json
import struct
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

FAKE_BEARER = "oauth-access-SYNTHETIC-0123456789"
COST = {
    "v": 1,
    "amount_usd": "0.000417",
    "basis": "billed",
    "units": 6,
    "unit": "second",
    "tool_type": "live_transcription",
    "provider": "elevenlabs",
    "model": "scribe_v3_live",
    "price_version": "live-transcription-rates@2026-12-16",
    "usage_record_id": "ur_synthetic_1",
}


def verified(session_id: str, seq: int, text: str, **overrides: Any) -> dict[str, Any]:
    """A contract-shaped ``transcript.verified`` frame (§3.1)."""
    frame: dict[str, Any] = {
        "type": "transcript.verified",
        "session_id": session_id,
        "segment_seq": seq,
        "episode_id": 1,
        "segment_index": seq - 1,
        "dedupe_key": f"{session_id}:{seq}",
        "text": text,
        "raw_text": None,
        "raw_unavailable": "provider_no_verbatim_and_voice_lock_filtered",
        "speaker_isolation": {
            "applied": True,
            "mode": "voiceprint",
            "profile_id": "vp_synthetic",
            "model_id": "campp_voxceleb_en_16k_v1",
            "sensitivity": "standard",
            "outcome": "matched",
            "degraded": False,
            "speakers_detected": 2,
            "matched_speakers": ["speaker_0"],
            "rejected_speakers": ["speaker_1"],
            "target_confidence": 0.8412,
            "unassigned_words_dropped": 0,
            "background_words_filtered": 9,
            "filter_latency_ms": 84,
        },
        "forwarded_secs_total": 6.4,
    }
    frame.update(overrides)
    return frame


@dataclass
class FakeConn:
    """One accepted upstream socket, as a script sees it."""

    ws: WebSocket
    session_id: str
    index: int
    received: list[Any] = field(default_factory=list)

    async def send(self, frame: dict[str, Any]) -> None:
        await self.ws.send_text(json.dumps(frame))

    async def ready(self) -> None:
        await self.send(
            {
                "type": "session.ready",
                "session_id": self.session_id,
                "profile_id": "vp_synthetic",
                "model_id": "campp_voxceleb_en_16k_v1",
                "sensitivity": "standard",
                "heartbeat_interval_ms": 25000,
                "max_duration_secs": 3600,
            }
        )

    async def receive(self) -> Any:
        """The next client frame (bytes or decoded JSON); ``None`` on disconnect."""
        message = await self.ws.receive()
        if message["type"] == "websocket.disconnect":
            return None
        if message.get("bytes") is not None:
            item: Any = message["bytes"]
        else:
            item = json.loads(message["text"])
            if item.get("type") == "ping":
                await self.send({"type": "pong", "ts_ms": item.get("ts_ms")})
        self.received.append(item)
        return item

    async def receive_until(self, predicate: Callable[[Any], bool]) -> Any:
        while True:
            item = await self.receive()
            if item is None or predicate(item):
                return item

    async def close(
        self,
        code: int,
        *,
        reason: str | None = None,
        cost: bool | dict[str, Any] = True,
        reconnect_after_ms: int | None = None,
    ) -> None:
        if reason is not None:
            frame: dict[str, Any] = {
                "type": "session.draining" if code == 1012 else "session.closed",
                "reason": reason,
                "last_settled_seq": 0,
            }
            if code == 1012 and reconnect_after_ms is not None:
                frame["reconnect_after_ms"] = reconnect_after_ms
            if isinstance(cost, dict):
                frame["cost"] = cost
            elif cost:
                frame["cost"] = COST
            await self.send(frame)
        await self.ws.close(code=code)

    async def drain(self) -> None:
        """Read until the client goes away."""
        while await self.receive() is not None:
            pass


Script = Callable[[FakeConn], Awaitable[None]]


async def default_script(conn: FakeConn) -> None:
    await conn.ready()
    await conn.drain()


class FakeRadientLive:
    """The fake hub. Queue behaviour, then read what the client did."""

    def __init__(self) -> None:
        self.mints: list[dict[str, Any]] = []
        self.mint_refusals: list[tuple[int, str]] = []
        self.mint_ws_urls: list[str] = []
        self.fresh_session_on_resume = False
        self.upgrade_refusals: list[tuple[int, str]] = []
        self.upgrade_redirects: list[str] = []
        self.scripts: list[Script] = []
        self.conns: list[FakeConn] = []
        self.upgrade_headers: list[dict[str, str]] = []
        self.upgrade_queries: list[str] = []
        self._tickets: dict[str, str] = {}
        self._sessions = 0
        self.base_url = ""
        self.app = Starlette(
            routes=[
                # Only the versioned path exists, as on the hub: a client that
                # addressed ``/v1/v1/...`` (or the bare host) gets a 404 here.
                Route("/v1/tools/transcriptions/live-ticket", self._mint, methods=["POST"]),
                WebSocketRoute("/v1/tools/transcriptions/live", self._live),
            ]
        )

    async def _mint(self, request: Request) -> Response:
        body = await request.json()
        self.mints.append({"headers": dict(request.headers), "body": body})
        if request.headers.get("authorization") != f"Bearer {FAKE_BEARER}":
            return JSONResponse({"error": "no", "code": "personal_auth_required"}, 403)
        if self.mint_refusals:
            status, code = self.mint_refusals.pop(0)
            return JSONResponse({"error": "refused", "code": code}, status)
        resume = body.get("resume_session_id")
        if resume and not self.fresh_session_on_resume:
            session_id = resume
        else:
            self._sessions += 1
            session_id = f"vls_{self._sessions:024x}"
        ticket = f"vlt_SYNTHETIC_TICKET_{len(self.mints):04d}"
        self._tickets[ticket] = session_id
        ws_url = (
            self.mint_ws_urls.pop(0)
            if self.mint_ws_urls
            else self.base_url.replace("http://", "ws://") + "/v1/tools/transcriptions/live"
        )
        return JSONResponse(
            {
                "message": "Live transcription ticket issued",
                "result": {
                    "ticket": ticket,
                    "ws_url": ws_url,
                    "session_id": session_id,
                    "expires_at": "2026-12-16T12:00:30Z",
                    "ttl_secs": 30,
                    "billing": {
                        "unit": "second",
                        "unit_price_usd": 0.0000694444,
                        "price_version": "live-transcription-rates@2026-12-16",
                        "initial_hold_usd": 0.0625,
                    },
                },
            }
        )

    async def _live(self, websocket: WebSocket) -> None:
        self.upgrade_headers.append(dict(websocket.headers))
        query = websocket.scope.get("query_string", b"").decode()
        self.upgrade_queries.append(query)
        if "ticket" in query:
            await websocket.send_denial_response(JSONResponse({"code": "bad_request"}, 400))
            return
        if self.upgrade_redirects:
            location = self.upgrade_redirects.pop(0)
            await websocket.send_denial_response(
                Response(status_code=302, headers={"Location": location})
            )
            return
        if self.upgrade_refusals:
            status, code = self.upgrade_refusals.pop(0)
            await websocket.send_denial_response(JSONResponse({"code": code}, status))
            return
        ticket = websocket.headers.get("x-radient-live-ticket", "")
        session_id = self._tickets.pop(ticket, None)  # single use (GETDEL)
        if session_id is None:
            await websocket.send_denial_response(JSONResponse({"code": "live_ticket_invalid"}, 401))
            return
        await websocket.accept()
        conn = FakeConn(websocket, session_id, len(self.conns))
        self.conns.append(conn)
        script = self.scripts.pop(0) if self.scripts else default_script
        with contextlib.suppress(WebSocketDisconnect, RuntimeError):
            await script(conn)


@contextlib.asynccontextmanager
async def serve(app: Any) -> AsyncIterator[str]:
    """Serve ``app`` on a real loopback port in THIS loop; yields ``http://host:port``."""
    config = uvicorn.Config(
        app, host="127.0.0.1", port=0, log_config=None, lifespan="off", log_level="warning"
    )
    server = uvicorn.Server(config)
    # Not ``serve()``: that installs process signal handlers, which a test
    # (possibly an xdist worker) must not take over. ``startup`` alone needs
    # what ``_serve`` would have prepared: a loaded config and its lifespan.
    config.load()
    server.lifespan = config.lifespan_class(config)
    await server.startup()
    try:
        port = server.servers[0].sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await server.shutdown()


@contextlib.asynccontextmanager
async def fake_hub() -> AsyncIterator[FakeRadientLive]:
    hub = FakeRadientLive()
    async with serve(hub.app) as url:
        hub.base_url = url
        yield hub


def versioned(base_url: str) -> str:
    """The hub root the daemon is configured with (``EnvConfig`` adds ``/v1``)."""
    return base_url + "/v1"


def audio(offset: int, samples: int = 640) -> bytes:
    """One Hop 1 binary frame of silence-valued PCM (40 ms by default)."""
    return struct.pack("<Q", offset) + b"\x01\x00" * samples
