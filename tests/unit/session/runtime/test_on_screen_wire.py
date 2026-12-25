"""The on-screen turn over the real runtime wire (owner dispatch -> Session.prompt).

``Prompt.on_screen`` rides the attach frame as ``on_screen: true``; the runtime
dispatch probes the handle's signature and hands it to
``ServingSessionHandle.prompt``, which threads it to ``Session.prompt``. Here a
REAL ``ServingSessionHandle`` + ``RuntimeServer`` over the loopback socket show
the durable user row carries the silent stamp and the model request carries the
on-screen directive - and that a frame without the key is an ordinary turn.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.types import AgentMessage, ChatRequest, MessageStartEvent
from local_operator.session.input_classifiers import ON_SCREEN_TURN_KEY
from local_operator.session.runtime.server import RuntimeServer
from local_operator.session.runtime.serving import ServingSessionHandle
from local_operator.session.session import ON_SCREEN_NOTE
from tests.e2e.harness import build_session, text_turn


async def _send(writer: asyncio.StreamWriter, frame: dict[str, Any]) -> None:
    writer.write(json.dumps(frame).encode() + b"\n")
    await writer.drain()


async def _read(reader: asyncio.StreamReader, op: str) -> dict[str, Any]:
    async with asyncio.timeout(10):
        while line := await reader.readline():
            frame = json.loads(line)
            assert frame.get("op") != "error", frame
            if frame.get("op") == op:
                return frame
    raise AssertionError(f"socket closed before {op}")


@pytest.mark.asyncio
async def test_on_screen_rides_the_prompt_frame_to_the_session(tmp_path: Path) -> None:
    requests: list[ChatRequest] = []
    starts: list[AgentMessage] = []

    async def stream(request: ChatRequest, signal: Any = None):
        is_turn = request.purpose == "turn"
        if is_turn:
            requests.append(request)
        for event in text_turn("ok" if is_turn else "Loopback test"):
            yield event

    session = build_session(tmp_path / "sessions" / "on-screen-wire", stream, cwd=tmp_path)
    session.subscribe(
        lambda event: starts.append(event.message) if isinstance(event, MessageStartEvent) else None
    )
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    server = RuntimeServer(handle, kind="daemon")
    await server.start_in_process()
    try:
        record = server._record
        reader, writer = await asyncio.open_connection("127.0.0.1", record.control_port)
        try:
            await _send(
                writer,
                {
                    "key": record.control_key,
                    "client": "attach",
                    "surface": "desktop",
                    "events": True,
                    "frontend_state": True,
                },
            )
            await _read(reader, "frontend_sync")

            async def prompt(text: str, req: int, **fields: Any) -> None:
                await _send(
                    writer,
                    {"op": "prompt", "text": text, "req": req, "wait_complete": True, **fields},
                )
                ack = await _read(reader, "ack")
                assert ack["req"] == req

            await prompt(
                "go buy a gift card",
                1,
                on_screen=True,
                input_mode="dictated",
                input_path="radient_voice_lock_live",
            )
            rows = [
                entry.payload
                for entry in session.transcript.entries()
                if entry.type == "message" and entry.payload.get("role") == "user"
            ]
            assert rows[-1]["provider_payload"][ON_SCREEN_TURN_KEY] is True
            assert rows[-1]["provider_payload"]["lop_input_surface"] == "desktop"
            assert any(ON_SCREEN_NOTE in m.text for m in requests[-1].messages)

            await prompt("what time is it", 2)
            rows = [
                entry.payload
                for entry in session.transcript.entries()
                if entry.type == "message" and entry.payload.get("role") == "user"
            ]
            assert ON_SCREEN_TURN_KEY not in rows[-1].get("provider_payload", {})
            assert not any(ON_SCREEN_NOTE in m.text for m in requests[-1].messages)
        finally:
            writer.close()
            await writer.wait_closed()
    finally:
        server.close()
        await handle.dispose()
