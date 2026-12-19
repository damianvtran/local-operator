"""Exercise inline UI negotiation against the real runtime TCP listener."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.types import (
    AbortSignal,
    ChatRequest,
    Message,
    MessageStartEvent,
    MessageUpdateEvent,
    StreamAttemptReceipt,
    StreamEvent,
)
from local_operator.harness.wake import DueWake, WakeSchedule
from local_operator.output_contract import OutputContract
from local_operator.session import session as session_module
from local_operator.session.inline_ui import INSTRUCTIONS
from local_operator.session.inline_ui_text import (
    INLINE_UI_PROVIDER_LOGIN_V1,
    INLINE_UI_V1,
)
from local_operator.session.runtime.server import _EVENT_QUEUE_MAX, RuntimeServer
from local_operator.session.runtime.serving import ServingSessionHandle
from tests.e2e.harness import build_session, text_turn
from tests.unit.session.runtime.test_server import FakeHandle


class _InlineHandle(FakeHandle):
    def __init__(self) -> None:
        super().__init__()
        self.raw_event: Callable[[dict[str, Any]], None] | None = None
        self.sidecars_requested = False

    def subscribe_events(
        self, on_event: Callable[[dict[str, Any]], None], *, inline_ui_sidecars: bool = False
    ) -> Callable[[], None]:
        self.raw_event = on_event
        self.sidecars_requested = inline_ui_sidecars
        return lambda: None


def _event(text: str, *, delta: str = "x") -> dict[str, Any]:
    return {
        "type": "message_update",
        "message": {"id": "answer", "role": "assistant", "text": text},
        "message_id": "answer",
        "delta": delta,
        "inline_ui": {
            "version": 1,
            "messages": {
                "answer": {
                    "version": 1,
                    "widgets": [
                        {"offset": 0, "payload": {"type": "bar", "title": text, "data": [["A", 1]]}}
                    ],
                }
            },
        },
    }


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


@asynccontextmanager
async def _attach(
    server: RuntimeServer, **hello: Any
) -> AsyncIterator[tuple[asyncio.StreamReader, asyncio.StreamWriter]]:
    record = server._record
    reader, writer = await asyncio.open_connection("127.0.0.1", record.control_port)
    try:
        await _send(
            writer,
            {
                "key": record.control_key,
                "client": "attach",
                "events": True,
                "frontend_state": True,
                **hello,
            },
        )
        yield reader, writer
    finally:
        writer.close()
        await writer.wait_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("hello", "owner_base", "owner_provider", "expected_base", "expected_provider"),
    [
        ({"inline_ui": True, "inline_ui_provider_login": True}, True, True, True, True),
        ({"inline_ui": True, "inline_ui_provider_login": True}, True, False, True, False),
        ({"inline_ui": True, "inline_ui_provider_login": True}, False, True, False, False),
        ({"inline_ui": True, "inline_ui_provider_login": 1}, True, True, True, False),
        ({"inline_ui_provider_login": True}, True, True, False, False),
    ],
)
async def test_provider_login_hello_resolution_is_strict(
    hello: dict[str, Any],
    owner_base: bool,
    owner_provider: bool,
    expected_base: bool,
    expected_provider: bool,
) -> None:
    server = RuntimeServer(_InlineHandle(), kind="daemon")
    await server.start_in_process()
    try:
        capabilities = set(server.record.capabilities)
        # A daemon advertises both strings by default, so "owner lacks the
        # provider capability" has to be constructed by removing it, not by
        # merely declining to add it.
        assert {INLINE_UI_V1, INLINE_UI_PROVIDER_LOGIN_V1} <= capabilities
        if not owner_base:
            capabilities.discard(INLINE_UI_V1)
        if owner_provider:
            capabilities.add(INLINE_UI_PROVIDER_LOGIN_V1)
        else:
            capabilities.discard(INLINE_UI_PROVIDER_LOGIN_V1)
        server.record.capabilities = [*capabilities]
        async with _attach(server, events=False, frontend_state=False, **hello) as (
            reader,
            _writer,
        ):
            await _read(reader, "projection")
            conn = next(iter(server._clients.values()))
            assert conn.inline_ui is expected_base
            assert conn.inline_ui_provider_login is expected_provider
    finally:
        server.close()


@pytest.mark.asyncio
async def test_warm_mobile_prompt_negotiates_inline_ui_per_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Exercise a standalone wake immediately after the opted-in prompt, not a
    # wake parked until the next human message.
    monkeypatch.setattr(session_module, "WAKE_OPERATOR_QUIET_S", 0)
    requests: list[ChatRequest] = []
    helpers: list[ChatRequest] = []

    async def stream(
        request: ChatRequest, signal: AbortSignal | None = None
    ) -> AsyncIterator[StreamEvent]:
        # Naming/housekeeping calls use this transport but must not receive the
        # turn's hint. Keep them separate from the conversation request checks.
        is_turn = request.purpose == "turn"
        (requests if is_turn else helpers).append(request)
        for event in text_turn('{"ok":true}' if is_turn else "Loopback test"):
            yield event

    session = build_session(tmp_path / "sessions" / "inline-prompt", stream, cwd=tmp_path)
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    server = RuntimeServer(handle, kind="daemon")
    await server.start_in_process()
    try:
        assert INLINE_UI_V1 in server._record.capabilities

        def check_request(label: str, *, enabled: bool) -> None:
            request = requests[-1]
            assert INSTRUCTIONS not in request.system_blocks, label
            assert request.inline_ui_hint == (INSTRUCTIONS if enabled else None), label
            assert all(INSTRUCTIONS not in message.text for message in request.messages), label
            print(f"model request {label}: inline instructions={enabled}")

        async def prompt(
            socket: tuple[asyncio.StreamReader, asyncio.StreamWriter],
            text: str,
            *,
            enabled: bool = False,
            **fields: Any,
        ) -> None:
            reader, writer = socket
            before = len(requests)
            req = before + 1
            await _send(
                writer,
                {"op": "prompt", "text": text, "req": req, "wait_complete": True, **fields},
            )
            ack = await _read(reader, "ack")
            assert ack["req"] == req and ack["settled"] is True
            assert len(requests) == before + 1, text
            assert requests[-1].messages[-1].text == text
            check_request(text, enabled=enabled)

        mobile = {"client": "daemon", "origin": "mobile", "locality": "remote"}
        async with _attach(server, **mobile, inline_ui=True) as negotiated:
            await prompt(negotiated, "marked", inline_ui=True, enabled=True)
            user = next(
                entry
                for entry in session.transcript.entries()
                if entry.payload.get("role") == "user"
            )
            payload = user.payload
            assert payload["provider_payload"][session_module.REMOTE_PROMPT_KEY] is True
            assert payload["provider_payload"][session_module.INPUT_SURFACE_KEY] == "mobile"
            assert "inline_ui" not in json.dumps(payload)
            await prompt(negotiated, "unmarked")
            await prompt(negotiated, "marked before wake", inline_ui=True, enabled=True)

            before = len(requests)
            schedule = WakeSchedule(
                id="inline-control", message="check", next_due_at=0, created_at=0
            )
            async with asyncio.timeout(10):
                await session._deliver_wake(
                    DueWake(schedule=schedule, occurrence=1, planned_total=1, final=True)
                )
                while len(requests) == before or session._is_streaming:
                    await asyncio.sleep(0.001)
            assert len(requests) == before + 1
            check_request("background wake", enabled=False)

            await prompt(negotiated, "truthy command", inline_ui=1)

            contract = OutputContract(format="json")
            session.set_output_contract(contract)
            await prompt(negotiated, "structured output", inline_ui=True)
            assert contract.system_block() in requests[-1].system_blocks
            session.set_output_contract(None)

        async with _attach(server, **mobile, inline_ui="true") as malformed:
            await prompt(malformed, "truthy hello", inline_ui=True)
        async with _attach(server, client="daemon", inline_ui=True) as nonmobile:
            await prompt(nonmobile, "origin in op only", inline_ui=True, origin="mobile")
        await session.prompt("local in-process TUI default")
        check_request("local in-process TUI default", enabled=True)
        async with _attach(server, surface="desktop") as old_desktop:
            await _read(old_desktop[0], "frontend_sync")
            await prompt(old_desktop, "legacy desktop", inline_ui=True)
        async with _attach(server) as old_terminal:
            await _read(old_terminal[0], "frontend_sync")
            await prompt(old_terminal, "legacy terminal", inline_ui=True)
        async with _attach(server, inline_ui=True) as terminal:
            await _read(terminal[0], "frontend_sync")
            await prompt(terminal, "terminal opted in only at hello")
            await prompt(terminal, "negotiated terminal", inline_ui=True, enabled=True)
        async with _attach(server, surface="desktop", inline_ui=True) as desktop:
            await _read(desktop[0], "frontend_sync")
            await prompt(desktop, "negotiated desktop", inline_ui=True, enabled=True)
        server._record.capabilities.remove(INLINE_UI_V1)
        async with _attach(server, **mobile, inline_ui=True) as unsupported:
            await prompt(unsupported, "runtime capability absent", inline_ui=True)
        assert all(
            INSTRUCTIONS not in request.system_blocks and request.inline_ui_hint is None
            for request in helpers
        )
    finally:
        server.close()
        await handle.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("delivery", [None, "queue"], ids=["steer", "queue"])
async def test_mobile_steer_carries_inline_ui_to_the_next_provider_call(
    tmp_path: Path, delivery: str | None
) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()
    requests: list[ChatRequest] = []

    async def stream(
        request: ChatRequest, signal: AbortSignal | None = None
    ) -> AsyncIterator[StreamEvent]:
        if request.purpose == "turn":
            requests.append(request)
            if len(requests) == 1:
                entered.set()
                await release.wait()
        for event in text_turn("Complete."):
            yield event

    session = build_session(tmp_path / "sessions" / "inline-steer", stream, cwd=tmp_path)
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    server = RuntimeServer(handle, kind="daemon")
    await server.start_in_process()
    try:
        async with _attach(
            server, client="daemon", origin="mobile", locality="remote", inline_ui=True
        ) as (reader, writer):
            await _send(writer, {"op": "prompt", "text": "Start without widgets.", "req": 1})
            assert (await _read(reader, "ack"))["req"] == 1
            async with asyncio.timeout(10):
                await entered.wait()
            assert INSTRUCTIONS not in requests[0].system_blocks
            assert requests[0].inline_ui_hint is None
            frame = {"op": "steer", "text": "Add a table.", "inline_ui": True, "req": 2}
            if delivery is not None:
                frame["delivery"] = delivery
            await _send(writer, frame)
            assert (await _read(reader, "ack"))["req"] == 2
            # Both modes carry the hint, but only ordinary steering may
            # interrupt the running step while the provider is still blocked.
            assert session._has_urgent_steering() is (delivery is None)
            release.set()
            async with asyncio.timeout(10):
                while len(requests) < 2:
                    await asyncio.sleep(0.001)
            assert requests[1].messages[-1].text == "Add a table."
            assert INSTRUCTIONS not in requests[1].system_blocks
            assert requests[1].inline_ui_hint == INSTRUCTIONS
    finally:
        release.set()
        server.close()
        await handle.dispose()


@pytest.mark.asyncio
async def test_reconnect_prose_seed_is_exact_before_an_inline_fence_closes() -> None:
    handle = _InlineHandle()
    server = RuntimeServer(handle, kind="daemon")
    await server.start_in_process()
    try:
        message = Message(role="assistant")
        message._inline_ui_source_version = 1
        handle._frontend._fold_live_event(MessageStartEvent(message=message))
        for delta in ("Exact ", "prose.\n\n```lop-ui\n{broken so far"):
            event = MessageUpdateEvent(message=message, delta=delta)
            handle._frontend._fold_live_event(event)
        async with _attach(server) as legacy, _attach(server, inline_ui=True) as modern:
            for (reader, _), rich in ((legacy, False), (modern, True)):
                payload = (await _read(reader, "frontend_sync"))["data"]
                seed = payload["snapshot"]["live_events"][-1]
                assert seed["delta"] == "Exact prose.\n\n\n"
                if rich:
                    assert seed["inline_ui"] == {
                        "version": 1,
                        "messages": {
                            message.id: {
                                "version": 1,
                                "text": "Exact prose.\n\n\n",
                                "widgets": [],
                            }
                        },
                    }
                else:
                    assert "inline_ui" not in seed
    finally:
        server.close()


@pytest.mark.asyncio
async def test_reconnect_projects_widgets_from_actual_stream_fragments() -> None:
    handle = _InlineHandle()
    server = RuntimeServer(handle, kind="daemon")
    await server.start_in_process()
    try:
        message = Message(role="assistant")
        handle._frontend._fold_live_event(MessageStartEvent(message=message))
        message._inline_ui_source_version = 1
        for delta in (
            "Summary.\n\n```lop-",
            'ui\n{"type":"bar","title":"Replay","data":[["A",1]]}\n',
            "```\nEnd.",
        ):
            handle._frontend._fold_live_event(MessageUpdateEvent(message=message, delta=delta))
        assert "inline_ui" not in handle._frontend.live_events_copy()[-1]
        async with _attach(server) as legacy, _attach(server, inline_ui=True) as modern:
            for (reader, writer), rich in ((legacy, False), (modern, True)):
                frame = await _read(reader, "frontend_sync")
                await _send(writer, {"op": "frontend_sync", "req": 1})
                reply = await _read(reader, "result")
                for payload in (frame["data"], reply["data"]):
                    event = payload["snapshot"]["live_events"][-1]
                    assert event["delta"] == "Summary.\n\n\nEnd."
                    if rich:
                        widget = event["inline_ui"]["messages"][message.id]["widgets"][0]
                        assert widget == {
                            "offset": len("Summary.\n\n"),
                            "payload": {"type": "bar", "title": "Replay", "data": [["A", 1]]},
                        }
                    else:
                        assert "inline_ui" not in event
    finally:
        server.close()


def _assert_event(observed: dict[str, Any], source: dict[str, Any], *, rich: bool) -> None:
    expected = dict(source)
    if not rich:
        del expected["inline_ui"]
    assert observed == expected


@pytest.mark.asyncio
async def test_mixed_viewers_gate_raw_events_and_live_sync_over_loopback() -> None:
    handle = _InlineHandle()
    server = RuntimeServer(handle, kind="daemon")
    seed = _event("seed")
    handle._frontend.mutate(live_events=[seed])
    await server.start_in_process()
    try:
        assert INLINE_UI_V1 in server._record.capabilities
        assert handle.sidecars_requested
        async with (
            _attach(server) as legacy,
            _attach(server, inline_ui=True) as modern,
            _attach(server, inline_ui="true", locality="remote") as malformed,
        ):
            viewers = ((legacy, False), (modern, True), (malformed, False))
            for (reader, writer), rich in viewers:
                seed_frame = await _read(reader, "frontend_sync")
                _assert_event(seed_frame["data"]["snapshot"]["live_events"][0], seed, rich=rich)
                await _send(writer, {"op": "frontend_sync", "req": 1, "inline_ui": True})
                reply = await _read(reader, "result")
                assert reply["req"] == 1
                _assert_event(reply["data"]["snapshot"]["live_events"][0], seed, rich=rich)

            latest = _event("live")
            handle._frontend.mutate(live_events=[latest])
            assert handle.raw_event is not None
            handle.raw_event(latest)
            for (reader, _), rich in viewers:
                update = await _read(reader, "frontend_update")
                _assert_event(update["data"]["changes"]["live_events"][0], latest, rich=rich)
                event = await _read(reader, "event")
                _assert_event(event["data"], latest, rich=rich)

        async with _attach(server, inline_ui=True) as (reader, _):
            reconnect = await _read(reader, "frontend_sync")
            _assert_event(reconnect["data"]["snapshot"]["live_events"][0], latest, rich=True)
        print(
            "loopback: legacy, opted-in and malformed hellos; "
            "raw/update/push/RPC/reconnect verified"
        )
    finally:
        server.close()


def _provider_event(label: str) -> dict[str, Any]:
    """A cumulative row holding a provider card beside a base sibling, plus a card-only row."""
    row_text = "Open Settings \u2192 Integrations to log in.\n"
    provider = {
        "offset": 0,
        "payload": {"type": "provider-login", "target": {"kind": "mcp_plugin", "id": "notion"}},
    }
    sibling = {
        "offset": len(row_text),
        "payload": {"type": "bar", "title": label, "data": [["A", 1]]},
    }
    return {
        "type": "message_update",
        "message": {"id": "answer", "role": "assistant", "text": row_text},
        "message_id": "answer",
        "delta": "x",
        "inline_ui": {
            "version": 1,
            "messages": {
                "mixed": {"version": 1, "text": row_text, "widgets": [provider, sibling]},
                "card-only": {"version": 1, "text": row_text, "widgets": [provider]},
            },
        },
    }


def _provider_view(source: dict[str, Any], mode: str) -> dict[str, Any]:
    """What one negotiated viewer must be handed for ``_provider_event``."""
    expected = json.loads(json.dumps(source))
    if mode == "provider":
        return expected
    rows = expected["inline_ui"]["messages"]
    # A base viewer keeps the sibling at its offset; a row left with nothing is
    # retracted with null so a stale card can never linger on a revision.
    rows["card-only"] = None
    rows["mixed"]["widgets"] = rows["mixed"]["widgets"][1:]
    if mode == "legacy":
        del expected["inline_ui"]
    return expected


@pytest.mark.asyncio
async def test_provider_login_cards_are_filtered_per_viewer_over_loopback() -> None:
    """One runtime, four negotiations: only an exact base+provider opt-in sees the card."""
    handle = _InlineHandle()
    server = RuntimeServer(handle, kind="daemon")
    seed = _provider_event("seed")
    handle._frontend.mutate(live_events=[seed])
    await server.start_in_process()
    try:
        assert INLINE_UI_PROVIDER_LOGIN_V1 in server._record.capabilities
        hellos = (
            # A provider opt-in alone grants nothing: the base opt-in gates it.
            ("legacy", {"inline_ui_provider_login": True}),
            ("base", {"inline_ui": True}),
            # Only the exact boolean counts, never a truthy substitute.
            ("base", {"inline_ui": True, "inline_ui_provider_login": "true"}),
            ("provider", {"inline_ui": True, "inline_ui_provider_login": True}),
        )
        async with AsyncExitStack() as stack:
            viewers = [
                (mode, await stack.enter_async_context(_attach(server, **hello)))
                for mode, hello in hellos
            ]
            for mode, (reader, writer) in viewers:
                seed_frame = await _read(reader, "frontend_sync")
                seeded = seed_frame["data"]["snapshot"]["live_events"][0]
                assert seeded == _provider_view(seed, mode)
                await _send(writer, {"op": "frontend_sync", "req": 1, "inline_ui": True})
                reply = await _read(reader, "result")
                assert reply["data"]["snapshot"]["live_events"][0] == _provider_view(seed, mode)

            latest = _provider_event("live")
            handle._frontend.mutate(live_events=[latest])
            assert handle.raw_event is not None
            handle.raw_event(latest)
            for mode, (reader, _writer) in viewers:
                update = await _read(reader, "frontend_update")
                assert update["data"]["changes"]["live_events"][0] == _provider_view(latest, mode)
                event = await _read(reader, "event")
                assert event["data"] == _provider_view(latest, mode)
    finally:
        server.close()


@pytest.mark.asyncio
async def test_real_marked_turn_serves_the_card_only_to_a_capable_settled_window(
    tmp_path: Path,
) -> None:
    """A real marked turn through the real runtime: the card rides the settled window, per viewer.

    Only the model stream is scripted. The session transcript, serving handle, display window and
    per-connection negotiation are the production path. Each viewer attaches AFTER the turn, so
    its first ``frontend_sync`` is the authoritative settled window, not a live frame.
    """
    card = '```lop-ui\n{"type":"provider-login","target":{"kind":"mcp_plugin","id":"notion"}}\n```'
    bar = '```lop-ui\n{"type":"bar","title":"Checks","data":[["A",1]]}\n```'
    reply = f"Notion is signed out.\n\n{card}\nThen retry.\n\n{bar}\nDone."

    async def stream(
        request: ChatRequest, signal: AbortSignal | None = None
    ) -> AsyncIterator[StreamEvent]:
        # A hint-aware provider marks the attempt, which is what makes the fences widgets.
        if request.purpose == "turn" and request.inline_ui_hint:
            yield StreamAttemptReceipt(inline_ui_source_version=1)
        for event in text_turn(reply if request.purpose == "turn" else "Loopback test"):
            yield event

    session = build_session(tmp_path / "sessions" / "provider-turn", stream, cwd=tmp_path)
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    server = RuntimeServer(handle, kind="daemon")
    await server.start_in_process()
    try:
        async with _attach(server, inline_ui=True) as (reader, writer):
            await _read(reader, "frontend_sync")
            await _send(
                writer,
                {
                    "op": "prompt",
                    "text": "Is Notion connected?",
                    "req": 1,
                    "wait_complete": True,
                    "inline_ui": True,
                },
            )
            assert (await _read(reader, "ack"))["settled"] is True

        windows: dict[str, dict[str, Any]] = {}
        for mode, hello in (
            ("legacy", {}),
            ("base", {"inline_ui": True}),
            ("provider", {"inline_ui": True, "inline_ui_provider_login": True}),
        ):
            async with _attach(server, display_window=True, **hello) as (reader, _writer):
                windows[mode] = (await _read(reader, "frontend_sync"))["data"]["display_history"]

        assistant_ids = {
            message["id"]
            for message in windows["legacy"]["messages"]
            if message.get("role") == "assistant"
        }
        assert len(assistant_ids) == 1
        (row_id,) = assistant_ids

        def kinds(mode: str) -> list[str]:
            row = windows[mode]["inline_ui"]["messages"][row_id]
            return [widget["payload"]["type"] for widget in row["widgets"]]

        # The card is spent ONLY on a viewer holding base + provider opt-ins, in prose order
        # (it follows the sentence that introduces it); the sibling keeps its own placement.
        assert kinds("provider") == ["provider-login", "bar"]
        assert kinds("base") == ["bar"]
        assert "inline_ui" not in windows["legacy"]
        # Every viewer is owed the same deterministic Settings guidance as plain prose.
        texts = {
            mode: windows[mode]["inline_ui"]["messages"][row_id]["text"]
            for mode in ("base", "provider")
        }
        assert texts["base"] == texts["provider"]
        assert "Open Settings \u2192 Integrations to log in." in texts["base"]
    finally:
        server.close()
        await handle.dispose()


@pytest.mark.asyncio
async def test_queue_compaction_keeps_latest_cumulative_sidecar_over_loopback() -> None:
    server = RuntimeServer(_InlineHandle(), kind="daemon")
    await server.start_in_process()
    try:
        async with _attach(server, inline_ui=True) as (reader, _):
            await _read(reader, "frontend_sync")
            # One synchronous burst fills the writer FIFO before its drain can run.
            for n in range(_EVENT_QUEUE_MAX + 1):
                server._relay_on_loop(_event(str(n)))
            folded = (await _read(reader, "event"))["data"]
            _assert_event(
                folded, _event(str(_EVENT_QUEUE_MAX - 1), delta="x" * _EVENT_QUEUE_MAX), rich=True
            )
            last = (await _read(reader, "event"))["data"]
            _assert_event(last, _event(str(_EVENT_QUEUE_MAX)), rich=True)
            print(
                f"loopback: {_EVENT_QUEUE_MAX} queued deltas folded with latest cumulative sidecar"
            )
    finally:
        server.close()


@pytest.mark.asyncio
async def test_live_streaming_turn_and_mid_turn_seed_deliver_provider_login_only_to_capable(
    tmp_path: Path,
) -> None:
    """Real Session -> ServingSessionHandle -> RuntimeServer live stream + mid-turn seed."""
    from local_operator.harness.types import StreamEndEvent, StreamTextDelta

    card = '```lop-ui\n{"type":"provider-login","target":{"kind":"mcp_plugin","id":"notion"}}\n```'
    bar = '```lop-ui\n{"type":"bar","title":"Checks","data":[["A",1]]}\n```'
    part_1 = f"Notion needs sign-in.\n\n{card}\nStill checking..."
    part_2 = f"\n\n{bar}\nDone."
    mid_turn_ready = asyncio.Event()
    resume_turn = asyncio.Event()

    async def stream(
        request: ChatRequest, signal: AbortSignal | None = None
    ) -> AsyncIterator[StreamEvent]:
        _ = signal
        if request.purpose != "turn":
            for event in text_turn("Live stream test"):
                yield event
            return
        if request.inline_ui_hint:
            yield StreamAttemptReceipt(inline_ui_source_version=1)
        yield StreamTextDelta(delta=part_1)
        mid_turn_ready.set()
        await asyncio.wait_for(resume_turn.wait(), timeout=10)
        yield StreamTextDelta(delta=part_2)
        yield StreamEndEvent(stop_reason="stop")

    session = build_session(tmp_path / "sessions" / "live-provider", stream, cwd=tmp_path)
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    server = RuntimeServer(handle, kind="daemon")
    await server.start_in_process()
    try:
        async with (
            _attach(server, inline_ui=True, inline_ui_provider_login=True) as capable,
            _attach(server, inline_ui=True) as base,
            _attach(server) as legacy,
        ):
            # Also attach a mobile relay daemon client (base inline_ui only, no provider_login).
            record = server._record
            daemon_reader, daemon_writer = await asyncio.open_connection(
                "127.0.0.1", record.control_port
            )
            try:
                await _send(
                    daemon_writer,
                    {
                        "key": record.control_key,
                        "client": "daemon",
                        "inline_ui": True,
                    },
                )
                for reader, _writer in (capable, base, legacy):
                    await _read(reader, "frontend_sync")

                await _send(
                    capable[1],
                    {
                        "op": "prompt",
                        "text": "Check Notion live",
                        "req": 1,
                        "wait_complete": False,
                        "inline_ui": True,
                    },
                )
                await _read(capable[0], "ack")
                await asyncio.wait_for(mid_turn_ready.wait(), timeout=10)

                async def read_events_until(
                    reader: asyncio.StreamReader, target_type: str
                ) -> list[dict[str, Any]]:
                    seen: list[dict[str, Any]] = []
                    async with asyncio.timeout(10):
                        while line := await reader.readline():
                            frame = json.loads(line)
                            assert frame.get("op") != "error", frame
                            if frame.get("op") == "event":
                                data = frame["data"]
                                seen.append(data)
                                if data.get("type") == target_type:
                                    return seen
                    raise AssertionError(f"closed before {target_type}")

                # Confirm message_update arrived for every viewer before unblocking the turn.
                cap_mid = await read_events_until(capable[0], "message_update")
                base_mid = await read_events_until(base[0], "message_update")
                leg_mid = await read_events_until(legacy[0], "message_update")
                assert any(
                    "provider-login" in json.dumps(ev.get("inline_ui", {})) for ev in cap_mid
                )
                assert all("provider-login" not in json.dumps(ev) for ev in base_mid)
                assert all("inline_ui" not in ev for ev in leg_mid)

                # Mid-turn reconnect seed: capable joiner sees provider-login in frontend_sync;
                # base and legacy joiners NEVER see it. Connect one joiner at a time to stay
                # within ``ATTACH_MAX_CLIENTS`` alongside the 3 live streaming viewers.
                for mode, hello in (
                    ("capable", {"inline_ui": True, "inline_ui_provider_login": True}),
                    ("base", {"inline_ui": True}),
                    ("legacy", {}),
                ):
                    async with _attach(server, **hello) as (join_r, _join_w):
                        seed_events = (await _read(join_r, "frontend_sync"))["data"]["snapshot"][
                            "live_events"
                        ]
                        if mode == "capable":
                            assert any(
                                "provider-login" in json.dumps(ev.get("inline_ui", {}))
                                for ev in seed_events
                            )
                        elif mode == "base":
                            assert all("provider-login" not in json.dumps(ev) for ev in seed_events)
                        else:
                            assert all("inline_ui" not in ev for ev in seed_events)

                # Finish the turn and verify message_end + agent_end across all viewers.
                resume_turn.set()
                cap_tail = await read_events_until(capable[0], "agent_end")
                base_tail = await read_events_until(base[0], "agent_end")
                leg_tail = await read_events_until(legacy[0], "agent_end")

                for event_type in ("message_end", "agent_end"):
                    cap_ev = next(ev for ev in cap_tail if ev.get("type") == event_type)
                    base_ev = next(ev for ev in base_tail if ev.get("type") == event_type)
                    leg_ev = next(ev for ev in leg_tail if ev.get("type") == event_type)
                    cap_widgets = next(iter(cap_ev["inline_ui"]["messages"].values()))["widgets"]
                    base_widgets = next(iter(base_ev["inline_ui"]["messages"].values()))["widgets"]
                    assert [w["payload"]["type"] for w in cap_widgets] == ["provider-login", "bar"]
                    assert [w["payload"]["type"] for w in base_widgets] == ["bar"]
                    assert "provider-login" not in json.dumps(base_ev)
                    assert "inline_ui" not in leg_ev

                # Drain any queued inline_ui frames sent to the mobile daemon client and verify
                # mobile NEVER receives provider-login cards.
                daemon_frames: list[dict[str, Any]] = []
                while True:
                    try:
                        line = await asyncio.wait_for(daemon_reader.readline(), timeout=0.25)
                    except asyncio.TimeoutError:
                        break
                    if not line:
                        break
                    daemon_frames.append(json.loads(line))
                assert all("provider-login" not in json.dumps(frame) for frame in daemon_frames)
            finally:
                daemon_writer.close()
                await daemon_writer.wait_closed()
    finally:
        resume_turn.set()
        server.close()
        await handle.dispose()


@pytest.mark.asyncio
async def test_tui_handle_subscribe_events_gates_provider_login_and_preserves_on_rebind(
    tmp_path: Path,
) -> None:
    """TuiSessionHandle defaults provider_login=False and preserves explicit opt-in on rebind."""
    from typing import cast

    from local_operator.harness.types import MessageEndEvent
    from local_operator.mobile.tui_handle import TuiSessionHandle
    from local_operator.tui.app import OperatorApp

    card = '```lop-ui\n{"type":"provider-login","target":{"kind":"mcp_plugin","id":"notion"}}\n```'
    bar = '```lop-ui\n{"type":"bar","title":"Stats","data":[["A",1]]}\n```'
    source = f"Sign in.\n\n{card}\nThen review.\n\n{bar}\nDone."

    async def noop_stream(
        request: ChatRequest, signal: AbortSignal | None = None
    ) -> AsyncIterator[StreamEvent]:
        _ = request, signal
        for event in text_turn("ok"):
            yield event

    first = build_session(tmp_path / "sessions" / "tui-1", noop_stream, cwd=tmp_path)
    second = build_session(tmp_path / "sessions" / "tui-2", noop_stream, cwd=tmp_path)

    class _FakeApp:
        def __init__(self, sess: Any) -> None:
            self._session = sess

    app = _FakeApp(first)
    handle = TuiSessionHandle(cast(OperatorApp, app))
    unsub_capable: Callable[[], None] | None = None
    try:
        # Default / mobile-style subscribe_events stays provider_login=False.
        base_events: list[dict[str, Any]] = []
        unsub_base = handle.subscribe_events(base_events.append, inline_ui_sidecars=True)
        msg_base = Message.assistant(source)
        msg_base._inline_ui_source_version = 1
        await first._emit(MessageEndEvent(message=msg_base))
        unsub_base()
        assert len(base_events) == 1
        base_widgets = base_events[0]["inline_ui"]["messages"][msg_base.id]["widgets"]
        assert [w["payload"]["type"] for w in base_widgets] == ["bar"]
        assert "provider-login" not in json.dumps(base_events[0])

        # RuntimeServer-style subscribe_events with inline_ui_provider_login=True emits
        # provider-login cards and preserves that opt-in across rebind().
        capable_events: list[dict[str, Any]] = []
        unsub_capable = handle.subscribe_events(
            capable_events.append,
            inline_ui_sidecars=True,
            inline_ui_provider_login=True,
        )
        msg_first = Message.assistant(source)
        msg_first._inline_ui_source_version = 1
        await first._emit(MessageEndEvent(message=msg_first))
        app._session = second
        handle.rebind()
        msg_second = Message.assistant(source)
        msg_second._inline_ui_source_version = 1
        await second._emit(MessageEndEvent(message=msg_second))
        assert len(capable_events) == 2
        for emitted, msg in ((capable_events[0], msg_first), (capable_events[1], msg_second)):
            widgets = emitted["inline_ui"]["messages"][msg.id]["widgets"]
            assert [w["payload"]["type"] for w in widgets] == ["provider-login", "bar"]
    finally:
        if unsub_capable is not None:
            unsub_capable()
        if handle._unsubscribe_events is not None:
            handle._unsubscribe_events()


@pytest.mark.asyncio
async def test_provider_only_frontend_sync_and_history_page_within_and_over_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Provider-only pages work on frontend_sync and history_page, and omit nulls over budget."""
    import local_operator.session.runtime.server as server_mod

    card = '```lop-ui\n{"type":"provider-login","target":{"kind":"mcp_plugin","id":"notion"}}\n```'
    provider_only_reply = f"Notion is signed out.\n\n{card}\nThen retry."

    async def stream(
        request: ChatRequest, signal: AbortSignal | None = None
    ) -> AsyncIterator[StreamEvent]:
        _ = signal
        if request.purpose == "turn" and request.inline_ui_hint:
            yield StreamAttemptReceipt(inline_ui_source_version=1)
        for event in text_turn(
            provider_only_reply if request.purpose == "turn" else "Provider-only"
        ):
            yield event

    session = build_session(tmp_path / "sessions" / "provider-only-turn", stream, cwd=tmp_path)
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    server = RuntimeServer(handle, kind="daemon")
    await server.start_in_process()
    try:
        # Seed one provider-only assistant turn plus enough follow-up rows so history_page
        # has an older page containing the provider-only assistant message.
        async with _attach(server, inline_ui=True) as (reader, writer):
            await _read(reader, "frontend_sync")
            await _send(
                writer,
                {
                    "op": "prompt",
                    "text": "Check Notion",
                    "req": 1,
                    "wait_complete": True,
                    "inline_ui": True,
                },
            )
            assert (await _read(reader, "ack"))["settled"] is True

        # Within budget on frontend_sync (push + RPC): capable sees the card;
        # base and legacy observe no inline_ui.
        async with (
            _attach(server, display_window=True, inline_ui=True, inline_ui_provider_login=True) as (
                cap_r,
                cap_w,
            ),
            _attach(server, display_window=True, inline_ui=True) as (base_r, base_w),
            _attach(server, display_window=True) as (leg_r, _leg_w),
        ):
            cap_sync = (await _read(cap_r, "frontend_sync"))["data"]["display_history"]
            base_sync = (await _read(base_r, "frontend_sync"))["data"]["display_history"]
            leg_sync = (await _read(leg_r, "frontend_sync"))["data"]["display_history"]

            assert "inline_ui" in cap_sync
            cap_widgets = next(iter(cap_sync["inline_ui"]["messages"].values()))["widgets"]
            assert [w["payload"]["type"] for w in cap_widgets] == ["provider-login"]
            assert "inline_ui" not in base_sync
            assert "inline_ui" not in leg_sync

            await _send(cap_w, {"op": "frontend_sync", "req": 10})
            cap_rpc = (await _read(cap_r, "result"))["data"]["display_history"]
            await _send(base_w, {"op": "frontend_sync", "req": 11})
            base_rpc = (await _read(base_r, "result"))["data"]["display_history"]
            assert "inline_ui" in cap_rpc
            assert "inline_ui" not in base_rpc

        # Append enough plain user rows so the provider-only assistant turn moves onto an
        # older history_page window, then exercise history_page within budget and over budget.
        await session.transcript.append_messages([Message.user(f"filler {i}") for i in range(130)])
        async with (
            _attach(server, display_window=True, inline_ui=True, inline_ui_provider_login=True) as (
                cap_r,
                cap_w,
            ),
            _attach(server, display_window=True, inline_ui=True) as (base_r, base_w),
        ):
            cap_head = (await _read(cap_r, "frontend_sync"))["data"]["display_history"]
            base_head = (await _read(base_r, "frontend_sync"))["data"]["display_history"]
            before_token = cap_head["before_token"]
            assert before_token

            await _send(
                cap_w,
                {"op": "history_page", "req": 20, "before": before_token, "anchor": ""},
            )
            cap_page = (await _read(cap_r, "result"))["data"]
            await _send(
                base_w,
                {
                    "op": "history_page",
                    "req": 21,
                    "before": base_head["before_token"],
                    "anchor": "",
                },
            )
            base_page = (await _read(base_r, "result"))["data"]
            assert cap_page["status"] == "ok"
            assert "inline_ui" in cap_page
            page_widgets = next(iter(cap_page["inline_ui"]["messages"].values()))["widgets"]
            assert [w["payload"]["type"] for w in page_widgets] == ["provider-login"]
            assert "inline_ui" not in base_page

            # Over-budget history_page: base page fits _MAX_LINE_BYTES, adding provider-login
            # exceeds it -> capable receives NO inline_ui (zero bogus null-retraction envelope).
            plain_reply_bytes = server_mod._frame_line_bytes(
                {"op": "result", "req": 22, "data": base_page}
            )
            with monkeypatch.context() as mp:
                mp.setattr(server_mod, "_MAX_LINE_BYTES", plain_reply_bytes + 8)
                await _send(
                    cap_w,
                    {
                        "op": "history_page",
                        "req": 22,
                        "before": before_token,
                        "anchor": "",
                    },
                )
                over_page = (await _read(cap_r, "result"))["data"]
            assert over_page["status"] == "ok"
            assert "inline_ui" not in over_page
    finally:
        server.close()
        await handle.dispose()


def test_sync_history_inline_ui_budget_retains_base_sibling_when_provider_overflows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When base fits _MAX_LINE_BYTES and base+provider overflows, capable keeps base siblings."""
    import local_operator.session.runtime.server as server_mod
    from local_operator.session.history_window import DisplayHistoryWindow

    provider_widget = {
        "offset": 0,
        "payload": {"type": "provider-login", "target": {"kind": "mcp_plugin", "id": "notion"}},
    }
    bar_widget = {
        "offset": 12,
        "payload": {"type": "bar", "title": "Metrics", "data": [["A", 1]]},
    }
    full_sidecar = {
        "version": 1,
        "messages": {
            "mixed": {
                "version": 1,
                "text": "Open Settings \u2192 Integrations to log in.",
                "widgets": [provider_widget, bar_widget],
            },
            "provider-only": {
                "version": 1,
                "text": "Open Settings \u2192 Integrations to log in.",
                "widgets": [provider_widget],
            },
        },
    }
    base_sidecar = {
        "version": 1,
        "messages": {
            "mixed": {
                "version": 1,
                "text": "Open Settings \u2192 Integrations to log in.",
                "widgets": [bar_widget],
            },
        },
    }
    window = DisplayHistoryWindow(
        status="ok",
        conversation_id="session",
        owner_epoch="epoch",
        history_generation=0,
        through_id=None,
    )
    window._sync_inline_ui = full_sidecar
    page = window.model_dump(mode="json")

    base_frame = {
        "op": "frontend_sync",
        "data": {"display_history": {**page, "inline_ui": base_sidecar}},
    }
    full_frame = {
        "op": "frontend_sync",
        "data": {"display_history": {**page, "inline_ui": full_sidecar}},
    }
    base_bytes = server_mod._frame_line_bytes(base_frame)
    full_bytes = server_mod._frame_line_bytes(full_frame)
    assert full_bytes > base_bytes

    # Cap sits between base and base+provider: capable viewer keeps base sibling ``bar``
    # and drops only provider-login (with zero bogus null entry for ``provider-only``).
    monkeypatch.setattr(server_mod, "_MAX_LINE_BYTES", base_bytes + 4)
    sync_frame: dict[str, Any] = {"op": "frontend_sync", "data": {"display_history": page.copy()}}
    original_frame: dict[str, Any] = {
        "op": "frontend_sync",
        "data": {"display_history": page.copy()},
    }
    updated_original = server_mod._fit_sync_history_inline_ui(
        sync_frame, window, original_frame=original_frame, provider_login=True
    )
    assert updated_original is not None
    restored = server_mod.restore_provider_carrier(
        sync_frame,
        updated_original,
        capable=True,
        fits=lambda candidate: server_mod._frame_line_bytes(candidate)
        <= server_mod._MAX_LINE_BYTES,
    )
    assert restored["data"]["display_history"]["inline_ui"] == base_sidecar

    # Standalone direct call also retains ``bar`` when provider overflows.
    standalone_frame: dict[str, Any] = {
        "op": "frontend_sync",
        "data": {"display_history": page.copy()},
    }
    server_mod._fit_sync_history_inline_ui(standalone_frame, window, provider_login=True)
    assert standalone_frame["data"]["display_history"]["inline_ui"] == base_sidecar

    # With room for everything, both ``provider-login`` and ``bar`` ride.
    monkeypatch.setattr(server_mod, "_MAX_LINE_BYTES", full_bytes + 4)
    roomy_frame: dict[str, Any] = {
        "op": "frontend_sync",
        "data": {"display_history": page.copy()},
    }
    server_mod._fit_sync_history_inline_ui(roomy_frame, window, provider_login=True)
    assert roomy_frame["data"]["display_history"]["inline_ui"] == full_sidecar
