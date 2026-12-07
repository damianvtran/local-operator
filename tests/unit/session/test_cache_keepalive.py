"""The cache keep-alive through a real ``Session`` and the real Anthropic wire.

WHY: the ping only pays if it re-reads the SAME cached prefix the next turn
sends. These tests drive real sessions through ``AnthropicClient`` (an
``httpx.MockTransport``, no network; the harness from
``test_inline_ui_head_latch``) and compare the posted JSON bodies: the ping's
``tools``, ``system`` and ``messages[:k]`` (``k`` = the last real request's
message count, the span its tail marker cached) must equal the next turn's,
with thinking on, with and without a session-state delta, and from a runtime
relaunched on the same transcript (the production case: the supervisor boots
one for the row). They also pin what the ping must NOT do — join the
transcript, emit events, move ``_last_usage`` — and the row's lifecycle through
the real wake pump: armed at turn end, replaced (never duplicated), re-armed
from the ping, retired on a provider error.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterator

import httpx
import pytest

from local_operator.compaction import keepalive
from local_operator.harness.types import (
    AgentEndEvent,
    AgentStartEvent,
    AgentTool,
    ChatRequest,
    ModelSpec,
    TextContent,
    ToolExecutionStartEvent,
    ToolResult,
    TurnEndEvent,
    Usage,
)
from local_operator.harness.wake_types import WakeSchedule
from local_operator.providers.clients import AnthropicClient, GoogleClient
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.wakes.store import is_cache_keepalive_row
from tests.unit.providers.test_anthropic_thinking_replay import (
    KEY,
    _sse,
    _without_cache_control,
)
from tests.unit.session.test_inline_ui_head_latch import THINKING_SPEC
from tests.unit.session.test_session import wait_for

CONTEXT_READ = 120_000
TAIL_WRITE = 400


def _usage(read: int, write_1h: int) -> dict[str, Any]:
    return {
        "input_tokens": 9,
        "cache_read_input_tokens": read,
        "cache_creation_input_tokens": write_1h,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": write_1h},
    }


def _signed(step: int, *, read: int, write_1h: int, tool: bool) -> bytes:
    """A signed-thinking step: a ``bash`` call, or a text answer that ends the run."""
    second: list[tuple[str, dict[str, Any]]]
    if tool:
        second = [
            (
                "content_block_start",
                {
                    "index": 1,
                    "content_block": {"type": "tool_use", "id": f"tu_{step}", "name": "bash"},
                },
            ),
            (
                "content_block_delta",
                {
                    "index": 1,
                    "delta": {"type": "input_json_delta", "partial_json": f'{{"cmd": "s{step}"}}'},
                },
            ),
        ]
    else:
        second = [
            ("content_block_start", {"index": 1, "content_block": {"type": "text", "text": ""}}),
            (
                "content_block_delta",
                {"index": 1, "delta": {"type": "text_delta", "text": f"done {step}."}},
            ),
        ]
    return _sse(
        [
            ("message_start", {"message": {"id": f"msg_{step}", "usage": _usage(read, write_1h)}}),
            (
                "content_block_start",
                {
                    "index": 0,
                    "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                },
            ),
            (
                "content_block_delta",
                {"index": 0, "delta": {"type": "thinking_delta", "thinking": f"plan {step}"}},
            ),
            (
                "content_block_delta",
                {"index": 0, "delta": {"type": "signature_delta", "signature": f"sig-{step}"}},
            ),
            ("content_block_stop", {"index": 0}),
            *second,
            ("content_block_stop", {"index": 1}),
            (
                "message_delta",
                {
                    "delta": {"stop_reason": "tool_use" if tool else "end_turn"},
                    "usage": {"output_tokens": 5},
                },
            ),
            ("message_stop", {}),
        ]
    )


class Wire:
    """A session ``stream_fn`` over the real Anthropic client; records bodies.

    A script that is an ``int`` answers that HTTP status instead (a 429).
    ``client_kw`` reaches ``AnthropicClient`` (the 1h size threshold);
    ``saver`` answers ``saver_may_reduce`` as ``SessionStreamFn`` does, whose
    real answer over a Saver-reduced turn ``tests/unit/saver/test_seam.py`` pins.
    """

    def __init__(
        self, scripts: list[bytes | int], *, client_kw: dict[str, Any] | None = None
    ) -> None:
        self.scripts = scripts
        self.client_kw = dict(client_kw or {})
        self.saver = False
        self.requests: list[ChatRequest] = []
        self.bodies: list[dict[str, Any]] = []

    def saver_may_reduce(self, model: Any) -> bool:
        return self.saver

    def __call__(self, request: ChatRequest, signal: Any = None):
        self.requests.append(request)
        script = self.scripts[len(self.requests) - 1]

        async def gen():
            def handler(http_request: httpx.Request) -> httpx.Response:
                self.bodies.append(json.loads(http_request.content))
                if isinstance(script, int):
                    return httpx.Response(
                        script,
                        json={"type": "error", "error": {"type": "rate_limit_error"}},
                    )
                return httpx.Response(
                    200, content=script, headers={"content-type": "text/event-stream"}
                )

            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
                client = AnthropicClient(http_client=http, **self.client_kw)
                async for event in client.stream(request, KEY):
                    yield event

        return gen()


def _bash() -> AgentTool:
    async def execute(tool_call_id, args, signal, on_update, context):
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="bash",
            content=[TextContent(text=f"out {args.get('cmd')}")],
        )

    return AgentTool(
        name="bash",
        parameters={"type": "object", "properties": {"cmd": {"type": "string"}}},
        execute=execute,
    )


def _provider(state: dict[str, str]):
    def blocks(model_label: str = "") -> list[str]:
        return ["standing instructions", "tools", "environment", state["goal"]]

    setattr(blocks, "append_only_state", True)
    return blocks


def _session(tmp_path, wire: Wire, state: dict[str, str]) -> Session:
    return Session(
        model=THINKING_SPEC,
        stream_fn=wire,
        tools=[_bash()],
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=_provider(state),
    )


@pytest.fixture(autouse=True)
def _hers(monkeypatch: pytest.MonkeyPatch) -> None:
    # The default mode covers the chief of staff only; these sessions play her.
    # The ledger count is pinned too (its own tests read a real store).
    monkeypatch.setattr(Session, "_aida_is_hers", lambda self: True)
    monkeypatch.setattr(Session, "_keepalive_daily_count", lambda self: 0)


@pytest.fixture(autouse=True)
def _own_analytics_writer(tmp_path: Path) -> Iterator[None]:
    """Stop the process-wide analytics writer the provider path starts (QA Q-1).

    The same shape as ``tests/unit/tui/test_transcript_scroll_keys.py``: an
    isolated store for the module, and the ``lo-analytics-writer`` thread
    closed at teardown so the leak reporter does not pin it here.
    """
    from local_operator.analytics.recorder import reset_recorder_for_test
    from local_operator.analytics.store import AnalyticsStore

    recorder = reset_recorder_for_test(AnalyticsStore(tmp_path / "analytics-test.db"))
    yield
    recorder.close()


async def _drain(session: Session) -> None:
    await wait_for(lambda: all(task.done() for task in session._background_tasks), timeout=5.0)


def _keepalive_rows(session: Session) -> list[WakeSchedule]:
    return [row for row in session._wake.schedules if is_cache_keepalive_row(row)]


def _strip(body: dict[str, Any], key: str) -> Any:
    return _without_cache_control(body.get(key))


TURN = [
    _signed(0, read=0, write_1h=CONTEXT_READ, tool=True),
    _signed(1, read=CONTEXT_READ, write_1h=TAIL_WRITE, tool=False),
]
PING = _signed(2, read=CONTEXT_READ + TAIL_WRITE, write_1h=60, tool=False)
NEXT = _signed(3, read=CONTEXT_READ + TAIL_WRITE, write_1h=80, tool=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("state_delta", [False, True])
@pytest.mark.parametrize("relaunch", [False, True])
async def test_the_ping_re_reads_the_prefix_the_next_turn_sends(
    tmp_path, state_delta: bool, relaunch: bool
) -> None:
    state = {"goal": "watch the deploy"}
    wire = Wire([*TURN, PING, NEXT])
    session = _session(tmp_path, wire, state)
    try:
        await session.prompt("go")
        await _drain(session)
        (row,) = _keepalive_rows(session)
        if relaunch:
            # The production path: the runtime idle-exits, and the supervisor
            # boots a fresh one on the same transcript for the overdue row.
            await session.dispose()
            session = _session(tmp_path, wire, state)
            (row,) = _keepalive_rows(session)
        if state_delta:
            # Rides the appended session-state record, after the shared history.
            state["goal"] = "watch the deploy and the alerts"
        entries_before = session._transcript.entries()
        messages_before = list(session._context.messages)
        usage_before = session._last_usage
        events: list[Any] = []
        session.subscribe(events.append)
        await session._run_cache_keepalive(row)
        await _drain(session)
        assert len(wire.bodies) == 3, "exactly one keep-alive request"
        ping_request = wire.requests[2]
        assert ping_request.purpose == "cache_keepalive"
        assert ping_request.same_route_retry is True
        assert ping_request.tool_choice == "none"
        assert ping_request.max_tokens == keepalive.KEEPALIVE_MAX_TOKENS
        # Joins nothing: no event, no conversation row, no usage adopted.
        assert events == []
        assert session._context.messages == messages_before
        assert session._last_usage is usage_before
        new_entries = session._transcript.entries()[len(entries_before) :]
        assert all(getattr(e, "type", "") == "custom" for e in new_entries)
        assert [e.payload.get("custom_type") for e in new_entries] == [
            keepalive.KEEPALIVE_FIRE_CUSTOM_TYPE,
            "wake_schedules",
        ], "only the fire's outcome and the re-armed wake row are persisted"
        assert new_entries[0].payload["details"]["outcome"] == "sent"
        (rearmed,) = _keepalive_rows(session)
        assert rearmed.attempt == 1 and rearmed.id != row.id
        assert rearmed.cache_anchor_ms >= row.cache_anchor_ms

        await session.prompt("next")
    finally:
        await session.dispose()

    last_turn, ping, following = wire.bodies[1], wire.bodies[2], wire.bodies[3]
    k = len(last_turn["messages"])
    assert ping["thinking"] == following["thinking"] == last_turn["thinking"]
    assert ping.get("output_config") == following.get("output_config")
    assert _strip(ping, "tools") == _strip(following, "tools") == _strip(last_turn, "tools")
    assert _strip(ping, "system") == _strip(following, "system") == _strip(last_turn, "system")
    cached = _without_cache_control(last_turn["messages"])
    assert _without_cache_control(ping["messages"][:k]) == cached
    assert _without_cache_control(following["messages"][:k]) == cached


@pytest.mark.asyncio
async def test_turn_end_arms_one_row_and_replaces_it(tmp_path) -> None:
    state = {"goal": "g"}
    wire = Wire([*TURN, _signed(5, read=CONTEXT_READ, write_1h=TAIL_WRITE, tool=False)])
    session = _session(tmp_path, wire, state)
    try:
        await session.prompt("go")
        await _drain(session)
        (first,) = _keepalive_rows(session)
        assert first.hidden and first.kind == "cache_keepalive" and first.attempt == 0
        assert first.id == keepalive.row_id(first.cache_anchor_ms)
        assert first.next_due_at == first.cache_anchor_ms + 3_300_000
        assert (first.prefix_digest, first.prefix_message_count) == (
            await session._keepalive_prefix_digest()
        )
        assert first.prefix_message_count == len(session._context.messages)
        await session.prompt("again")
        await _drain(session)
        (second,) = _keepalive_rows(session)
        assert second.id != first.id and second.cache_anchor_ms > first.cache_anchor_ms
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_the_pump_fires_pings_and_re_arms_without_losing_the_new_row(tmp_path) -> None:
    """Through the real pump: the fired row retires, the re-armed one survives."""
    wire = Wire([*TURN, PING])
    session = _session(tmp_path, wire, {"goal": "g"})
    try:
        await session.prompt("go")
        await _drain(session)
        (row,) = _keepalive_rows(session)
        fired = await session._wake.pump(now_ms=row.next_due_at)
        assert fired == 1
        await _drain(session)
        assert len(wire.bodies) == 3
        (rearmed,) = _keepalive_rows(session)
        assert rearmed.attempt == 1 and rearmed.id != row.id
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_rate_limited_ping_ends_the_chain(tmp_path) -> None:
    wire = Wire([*TURN, 429])
    session = _session(tmp_path, wire, {"goal": "g"})
    try:
        await session.prompt("go")
        await _drain(session)
        (row,) = _keepalive_rows(session)
        await session._wake.pump(now_ms=row.next_due_at)
        await _drain(session)
        assert len(wire.bodies) == 3, "one attempt, no retry or fallback"
        assert _keepalive_rows(session) == []
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_changed_prefix_sends_nothing(tmp_path) -> None:
    wire = Wire([*TURN])
    session = _session(tmp_path, wire, {"goal": "g"})
    try:
        await session.prompt("go")
        await _drain(session)
        (row,) = _keepalive_rows(session)
        await session._run_cache_keepalive(row.model_copy(update={"prefix_digest": "stale"}))
        await _drain(session)
        assert len(wire.bodies) == 2
        # Durable: the refusal and its reason outlive the rotating runtime log.
        record = session._transcript.latest_custom(keepalive.KEEPALIVE_FIRE_CUSTOM_TYPE)
        assert record is not None
        assert (record["outcome"], record["reason"]) == ("not_sent", "prefix_changed")
        assert record["row_id"] == row.id
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("relaunch", [False, True])
async def test_a_turn_ending_on_a_todo_reminder_still_pings(tmp_path, relaunch: bool) -> None:
    """The production failure: the chief of staff almost always has open todos.

    Her turns end on the todo guardrail's reminder, which lives only in memory,
    and its continuation's ``session_state`` row is journalled ahead of the
    reply it follows in memory. The arm hashed that live list; the relaunched
    runtime the supervisor boots for the row rebuilds the context from the
    transcript, so every overnight fire refused ``prefix_changed`` (three of
    three on 2026-12-01, reproduced on a copy of her transcript).
    """
    from local_operator.harness.message_types import TODO_REMINDER_MESSAGE_TYPE
    from local_operator.tools import builtin

    session_id = "keepalive-todo"
    nudged = _signed(4, read=CONTEXT_READ + TAIL_WRITE, write_1h=40, tool=False)
    wire = Wire([*TURN, nudged, PING])
    state = {"goal": "g"}

    def build() -> Session:
        return Session(
            model=THINKING_SPEC,
            stream_fn=wire,
            tools=[_bash()],
            transcript=Transcript(tmp_path / "sess"),
            system_blocks_provider=_provider(state),
            session_id=session_id,
        )

    builtin.TODO_STORE[session_id] = [{"text": "check the deploy", "status": "pending"}]
    session = build()
    try:
        await session.prompt("go")
        await _drain(session)
        assert any(
            getattr(m, "custom_type", "") == TODO_REMINDER_MESSAGE_TYPE
            for m in session._context.messages
        ), "the turn ended on a todo reminder, as hers do"
        (row,) = _keepalive_rows(session)
        if relaunch:
            await session.dispose()
            session = build()
            (row,) = _keepalive_rows(session)
        await session._run_cache_keepalive(row)
        await _drain(session)
        assert len(wire.bodies) == 4, "the ping was sent"
        assert wire.requests[3].purpose == "cache_keepalive"
        record = session._transcript.latest_custom(keepalive.KEEPALIVE_FIRE_CUSTOM_TYPE)
        assert record is not None and record["outcome"] == "sent", record
    finally:
        builtin.TODO_STORE.pop(session_id, None)
        await session.dispose()


@pytest.mark.asyncio
async def test_a_state_delta_journalled_ahead_of_its_reply_still_pings(tmp_path) -> None:
    """Review R1-2: the measured swap, with the ids hashed in order.

    The todo continuation commits a ``session_state`` delta before the reply
    it follows in memory is journalled, so the live list and the transcript's
    replay hold the same rows in different orders (the chief of staff's 1,119
    ids, two adjacent swapped). Both ends hash the replay, so the relaunched
    runtime the fire runs in still matches without an order-free hash — but the
    match only proves the journal projection did not change, not that the ping
    re-sends the bytes the previous request cached. The swap sits inside the
    cached span from the turn after the one that made it, so the first ping
    after a relaunch pays one cache write for the span after the swap and the
    chain ends on ``low_read`` if the read falls below half the context.
    """
    from local_operator.tools import builtin

    session_id = "keepalive-swap"
    calls = {"n": 0}

    def blocks(model_label: str = "") -> list[str]:
        # The state moves once, between the turn's last call and the todo
        # continuation, as an operator's goal edit or a new ask would.
        calls["n"] += 1
        return ["standing instructions", "tools", "environment", "g" if calls["n"] < 3 else "g2"]

    setattr(blocks, "append_only_state", True)
    nudged = _signed(4, read=CONTEXT_READ + TAIL_WRITE, write_1h=40, tool=False)
    wire = Wire([*TURN, nudged, PING])

    def build() -> Session:
        return Session(
            model=THINKING_SPEC,
            stream_fn=wire,
            tools=[_bash()],
            transcript=Transcript(tmp_path / "sess"),
            system_blocks_provider=blocks,
            session_id=session_id,
        )

    builtin.TODO_STORE[session_id] = [{"text": "check the deploy", "status": "pending"}]
    session = build()
    try:
        await session.prompt("go")
        await _drain(session)
        replayed = [m.id for m in session._transcript.build_llm_history()]
        live = [m.id for m in session._context.messages if m.id in set(replayed)]
        assert sorted(live) == sorted(replayed) and live != replayed, "the swap is reproduced"
        await session.dispose()
        session = build()
        (row,) = _keepalive_rows(session)
        await session._run_cache_keepalive(row)
        await _drain(session)
        record = session._transcript.latest_custom(keepalive.KEEPALIVE_FIRE_CUSTOM_TYPE)
        assert record is not None and record["outcome"] == "sent", record
        assert len(wire.bodies) == 4 and wire.requests[3].purpose == "cache_keepalive"
    finally:
        builtin.TODO_STORE.pop(session_id, None)
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("notice", ["mcp_recovery", "credential"])
async def test_a_live_only_notice_mid_day_still_pings_after_a_relaunch(
    tmp_path, notice: str
) -> None:
    """Review R1-1: an MCP recovery or a credential notice is never journalled.

    Both enter the live context and are deliberately not persisted, so a digest
    over the live list could never be matched by the relaunched runtime the
    fire runs in: an MCP grant that expires and recovers during the day ended
    every overnight chain on ``prefix_changed``. The digest reads the
    transcript's projection instead, which no live-only kind can enter.
    """
    from local_operator.harness.message_types import (
        SESSION_CREDENTIAL_MESSAGE_TYPE,
        SESSION_MCP_RECOVERY_MESSAGE_TYPE,
    )

    second = _signed(3, read=CONTEXT_READ + TAIL_WRITE, write_1h=40, tool=False)
    ping = _signed(4, read=CONTEXT_READ + TAIL_WRITE + 40, write_1h=60, tool=False)
    wire = Wire([*TURN, second, ping])
    state = {"goal": "g"}
    session = _session(tmp_path, wire, state)
    try:
        await session.prompt("go")
        await _drain(session)
        if notice == "mcp_recovery":
            await session.journal_mcp_recovery("minerva-qa", 7)
            custom_type = SESSION_MCP_RECOVERY_MESSAGE_TYPE
        else:
            session.journal_credential_change("DEPLOY_TOKEN")
            custom_type = SESSION_CREDENTIAL_MESSAGE_TYPE
        await _drain(session)
        await session.prompt("again")
        await _drain(session)
        assert any(
            getattr(m, "custom_type", "") == custom_type for m in session._context.messages
        ), "the notice reached the live context, as in production"
        assert all(
            e.payload.get("custom_type") != custom_type for e in session._transcript.entries()
        ), "and was never journalled"
        await session.dispose()
        session = _session(tmp_path, wire, state)
        (row,) = _keepalive_rows(session)
        await session._run_cache_keepalive(row)
        await _drain(session)
        record = session._transcript.latest_custom(keepalive.KEEPALIVE_FIRE_CUSTOM_TYPE)
        assert record is not None and record["outcome"] == "sent", record
        assert len(wire.bodies) == 4 and wire.requests[3].purpose == "cache_keepalive"
    finally:
        await session.dispose()


def test_the_fire_record_is_bookkeeping() -> None:
    """Review R1-3: an overnight fire must not move the session's activity clock.

    The literal in ``transcript.BOOKKEEPING_CUSTOM_TYPES`` is pinned against the
    writer's constant (the transcript module does not import the compaction
    package).
    """
    from local_operator.session.transcript import BOOKKEEPING_CUSTOM_TYPES

    assert keepalive.KEEPALIVE_FIRE_CUSTOM_TYPE in BOOKKEEPING_CUSTOM_TYPES


@pytest.mark.asyncio
async def test_a_fire_record_keeps_the_transcript_mtime(tmp_path) -> None:
    import os

    wire = Wire([*TURN])
    session = _session(tmp_path, wire, {"goal": "g"})
    try:
        await session.prompt("go")
        await _drain(session)
        (row,) = _keepalive_rows(session)
        path = tmp_path / "sess" / "transcript.jsonl"
        past = time.time() - 3600
        os.utime(path, (past, past))
        before = path.stat().st_mtime_ns
        size = path.stat().st_size
        await session._record_keepalive_fire(row, "not_sent", "prefix_changed")
        assert path.stat().st_size > size, "the record was written"
        assert path.stat().st_mtime_ns == before
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("relaunch", [False, True])
async def test_a_peer_message_appended_after_the_arm_still_pings(tmp_path, relaunch: bool) -> None:
    """The regression: a quiet peer message between arm and fire is uncached tail.

    The chief of staff gets one every ~30 min without a turn; hashing the
    arm-time LAST message id refused every overnight fire as ``prefix_changed``.
    """
    wire = Wire([*TURN, PING, NEXT])
    session = _session(tmp_path, wire, {"goal": "g"})
    try:
        await session.prompt("go")
        await _drain(session)
        (row,) = _keepalive_rows(session)
        await session.receive_peer_message("status: all green", mode="mailbox")
        assert len(session._context.messages) == row.prefix_message_count + 1
        if relaunch:
            await session.dispose()
            session = _session(tmp_path, wire, {"goal": "g"})
            (row,) = _keepalive_rows(session)
            assert len(session._context.messages) == row.prefix_message_count + 1
        await session._run_cache_keepalive(row)
        await _drain(session)
        assert len(wire.bodies) == 3, "the ping was sent"
        assert wire.requests[2].purpose == "cache_keepalive"
        (rearmed,) = _keepalive_rows(session)
        assert rearmed.attempt == 1 and rearmed.id != row.id
        # The re-arm hashes the context it pinged, peer message included.
        assert rearmed.prefix_message_count == row.prefix_message_count + 1
        await session.prompt("next")
    finally:
        await session.dispose()

    last_turn, ping, following = wire.bodies[1], wire.bodies[2], wire.bodies[3]
    k = len(last_turn["messages"])
    assert _strip(ping, "tools") == _strip(following, "tools") == _strip(last_turn, "tools")
    assert _strip(ping, "system") == _strip(following, "system") == _strip(last_turn, "system")
    cached = _without_cache_control(last_turn["messages"])
    assert _without_cache_control(ping["messages"][:k]) == cached
    assert _without_cache_control(following["messages"][:k]) == cached
    # The peer message IS the uncached tail the ping writes: it sits one past
    # the last turn's final reply, so the ping's write covers it, and the
    # following turn's body carries those same bytes — the reason that turn can
    # read the ping's write back. The comparison has to run through the peer
    # message's index (k + 1); stopping at the reply (k) proves only the span
    # below it.
    peer_index = next(
        (
            index
            for index, message in enumerate(ping["messages"])
            if "status: all green" in json.dumps(message)
        ),
        None,
    )
    assert peer_index is not None, "the ping body carries the peer message"
    assert peer_index == k + 1, "the peer message is the first message after the cached span"
    assert _without_cache_control(ping["messages"][: peer_index + 1]) == _without_cache_control(
        following["messages"][: peer_index + 1]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("rewrite", ["replace_head", "drop_middle", "truncate"])
async def test_history_rewritten_inside_the_recorded_span_sends_nothing(
    tmp_path, rewrite: str
) -> None:
    """Compaction (or anything) moving a message the arm hashed still refuses."""
    wire = Wire([*TURN])
    session = _session(tmp_path, wire, {"goal": "g"})
    try:
        await session.prompt("go")
        await _drain(session)
        (row,) = _keepalive_rows(session)
        messages = list(session._context.messages)
        assert len(messages) >= 3
        if rewrite == "replace_head":
            messages[0] = messages[0].model_copy(update={"id": "summary-epoch"})
        elif rewrite == "drop_middle":
            # Same length as the arm saw: a later message slid into the span.
            del messages[1]
            messages.append(messages[-1].model_copy(update={"id": "appended"}))
        else:
            del messages[-1]
        session._context.messages = messages
        await session._run_cache_keepalive(row)
        await _drain(session)
        assert len(wire.bodies) == 2, "no ping"
        assert _keepalive_rows(session) == [], "the chain is cleared"
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("moved", ["system", "tools"])
async def test_a_changed_system_or_tool_array_sends_nothing(
    tmp_path, monkeypatch: pytest.MonkeyPatch, moved: str
) -> None:
    wire = Wire([*TURN])
    session = _session(tmp_path, wire, {"goal": "g"})
    try:
        await session.prompt("go")
        await _drain(session)
        (row,) = _keepalive_rows(session)
        if moved == "system":
            real = session._read_only_system_blocks

            async def moved_blocks() -> tuple[list[str], list[str]]:
                desired, sent = await real()
                return desired, ["a new epoch", *sent[1:]]

            monkeypatch.setattr(session, "_read_only_system_blocks", moved_blocks)
        else:
            tools = [*session._side_channel_tools(), _bash().model_copy(update={"name": "read"})]
            monkeypatch.setattr(session, "_side_channel_tools", lambda: tools)
        await session._run_cache_keepalive(row)
        await _drain(session)
        assert len(wire.bodies) == 2, "no ping"
        assert _keepalive_rows(session) == []
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_late_fire_sends_nothing(tmp_path) -> None:
    wire = Wire([*TURN])
    session = _session(tmp_path, wire, {"goal": "g"})
    try:
        await session.prompt("go")
        await _drain(session)
        (row,) = _keepalive_rows(session)
        old = int(time.time() * 1000) - 3_600_000
        await session._run_cache_keepalive(row.model_copy(update={"cache_anchor_ms": old}))
        await _drain(session)
        assert len(wire.bodies) == 2
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_spent_chain_is_not_re_armed(tmp_path) -> None:
    wire = Wire([*TURN, PING])
    session = _session(tmp_path, wire, {"goal": "g"})
    try:
        await session.prompt("go")
        await _drain(session)
        (row,) = _keepalive_rows(session)
        await session._run_cache_keepalive(row.model_copy(update={"attempt": 3}))
        await _drain(session)
        assert len(wire.bodies) == 3, "the fourth ping is sent"
        assert _keepalive_rows(session) == [], "and nothing is armed after it"
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_mode_off_and_subagents_arm_nothing(tmp_path, monkeypatch) -> None:
    from local_operator.compaction.api import CompactionSettings

    wire = Wire([*TURN, *TURN])
    session = _session(tmp_path, wire, {"goal": "g"})
    try:
        session._compaction_settings = CompactionSettings(keepalive_mode="off")
        await session.prompt("go")
        await _drain(session)
        assert _keepalive_rows(session) == []
    finally:
        await session.dispose()
    child = _session(tmp_path / "child", wire, {"goal": "g"})
    try:
        child._parent_session_id = "parent0000ab"
        await child.prompt("go")
        await _drain(child)
        assert _keepalive_rows(child) == []
    finally:
        await child.dispose()


@pytest.mark.asyncio
async def test_a_5m_cache_arms_nothing(tmp_path) -> None:
    def five_minute(step: int, tool: bool) -> bytes:
        body = _signed(step, read=0, write_1h=0, tool=tool)
        return body.replace(
            b'"ephemeral_5m_input_tokens": 0', b'"ephemeral_5m_input_tokens": 500'
        ).replace(b'"cache_creation_input_tokens": 0', b'"cache_creation_input_tokens": 500')

    wire = Wire([five_minute(0, True), five_minute(1, False)])
    session = _session(tmp_path, wire, {"goal": "g"})
    try:
        await session.prompt("go")
        await _drain(session)
        assert session._idle_cache_ttl_s == 300.0
        assert _keepalive_rows(session) == []
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_economic_cold_next_counts_the_pings_a_turn_end_buys(tmp_path) -> None:
    """A gap the keep-alive bridges is not a deterministic miss."""
    from local_operator.compaction.api import CompactionSettings

    wire = Wire([*TURN])
    session = _session(tmp_path, wire, {"goal": "g"})
    try:
        await session.prompt("go")
        await _drain(session)
        two_hours = 2 * 3_600_000
        assert session._keepalive_remaining_pings() == 4
        # Expiry + 4 x 55 min > now + 2 h: warm, so no cold shortcut.
        assert session._economic_cold_next(two_hours) is False
        session._compaction_settings = CompactionSettings(keepalive_mode="off")
        assert session._keepalive_remaining_pings() == 0
        assert session._economic_cold_next(two_hours) is True
    finally:
        await session.dispose()


def _markers(node: Any) -> list[dict[str, Any]]:
    """Every ``cache_control`` dict in a posted body, in document order."""
    found: list[dict[str, Any]] = []
    if isinstance(node, dict):
        if isinstance(node.get("cache_control"), dict):
            found.append(node["cache_control"])
        for value in node.values():
            found.extend(_markers(value))
    elif isinstance(node, list):
        for value in node:
            found.extend(_markers(value))
    return found


@pytest.mark.asyncio
async def test_the_ping_writes_its_markers_at_1h_on_the_wire(tmp_path) -> None:
    """The ping's markers carry ``ttl: 1h`` in the body actually posted (review R1-2b).

    An API-key client with a 100k main-thread threshold: the ping's size hint is
    the restored conversation size (~120k), so the policy picks 1h, as it does
    for the turn request that wrote the entry.
    """
    wire = Wire([*TURN, PING], client_kw={"cache_ttl_1h_min_context_tokens": 100_000})
    session = _session(tmp_path, wire, {"goal": "g"})
    try:
        await session.prompt("go")
        await _drain(session)
        (row,) = _keepalive_rows(session)
        await session._run_cache_keepalive(row)
        await _drain(session)
    finally:
        await session.dispose()
    last_turn, ping = wire.bodies[1], wire.bodies[2]
    assert _markers(last_turn) and all(m.get("ttl") == "1h" for m in _markers(last_turn))
    ping_markers = _markers(ping)
    assert _markers(ping["system"]) and _markers(ping["messages"]), "system and history marked"
    assert ping_markers and all(m == {"type": "ephemeral", "ttl": "1h"} for m in ping_markers)


@pytest.mark.asyncio
async def test_a_ping_that_read_under_half_the_context_ends_the_chain(tmp_path) -> None:
    """Review R1-2a: a ping that did not reuse the prefix is sent, and nothing follows."""
    cold = _signed(2, read=CONTEXT_READ // 2 - 1, write_1h=CONTEXT_READ, tool=False)
    wire = Wire([*TURN, cold])
    session = _session(tmp_path, wire, {"goal": "g"})
    try:
        await session.prompt("go")
        await _drain(session)
        (row,) = _keepalive_rows(session)
        await session._wake.pump(now_ms=row.next_due_at)
        await _drain(session)
        assert len(wire.bodies) == 3, "the ping was sent"
        assert _keepalive_rows(session) == [], "and the chain ended without a re-arm"
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_radient_saver_arms_nothing_and_refuses_a_fire(tmp_path) -> None:
    """Review R1-1: while Saver reduces the turns, no row is armed and none fires."""
    wire = Wire([*TURN, *TURN])
    session = _session(tmp_path, wire, {"goal": "g"})
    try:
        await session.prompt("go")
        await _drain(session)
        (row,) = _keepalive_rows(session)
        # Fire side: Saver switched on between the arm and the fire.
        wire.saver = True
        await session._run_cache_keepalive(row)
        await _drain(session)
        assert len(wire.bodies) == 2, "no ping"
        assert _keepalive_rows(session) == [], "the refusal clears the chain"
        # Arm side: a turn that ends while Saver is on arms nothing.
        await session.prompt("again")
        await _drain(session)
        assert len(wire.bodies) == 4
        assert _keepalive_rows(session) == []
        assert session._keepalive_remaining_pings() == 0
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("turn_row_first", [False, True])
async def test_a_turn_ending_during_the_ping_keeps_its_fresher_row(
    tmp_path, monkeypatch: pytest.MonkeyPatch, turn_row_first: bool
) -> None:
    """Review R1-3: the ping's late re-arm never replaces the row that turn armed."""
    wire = Wire([*TURN, PING, *TURN])
    session = _session(tmp_path, wire, {"goal": "g"})
    real_ping = Session._cache_keepalive_ping

    async def ping_then_a_turn(self: Session) -> Any:
        usage = await real_ping(self)
        # A message lands in the relaunched runtime while the ping streamed.
        await self.prompt("mid")
        if turn_row_first:
            await _drain(self)
        return usage

    try:
        await session.prompt("go")
        await _drain(session)
        (row,) = _keepalive_rows(session)
        monkeypatch.setattr(Session, "_cache_keepalive_ping", ping_then_a_turn)
        await session._run_cache_keepalive(row)
        await _drain(session)
        assert len(wire.bodies) == 5
        (kept,) = _keepalive_rows(session)
        assert kept.attempt == 0, "the turn's own row, not the ping's attempt=1"
        assert kept.cache_anchor_ms > row.cache_anchor_ms
        assert kept.cache_anchor_ms == session._idle_cache_anchor_ms
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_turn_whose_own_arm_is_refused_leaves_the_ping_nothing_to_re_arm(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review R2-1: the case ONLY the turn-end counter covers.

    The mid turn was served on a fallback route, so its own arm is refused
    (``route_mismatch``) and its turn-end write CLEARS the fired row instead of
    replacing it. The ping's own route does match, so its late write would
    re-arm a chain that turn up had just retired — the anchor comparison cannot
    see that, because the turn left no row to be newer than the ping's anchor.
    """
    wire = Wire([*TURN, PING, *TURN])
    session = _session(tmp_path, wire, {"goal": "g"})
    real_ping = Session._cache_keepalive_ping

    async def ping_then_a_fallback_turn(self: Session) -> Any:
        usage = await real_ping(self)
        # A message lands in the relaunched runtime while the ping streamed,
        # served by a pinned fallback (the ping's primary route then cannot see
        # that prefix, so the turn end arms nothing).
        self._active_fallback = ModelSpec(provider="openai", model_id="fallback-model")
        try:
            await self.prompt("mid")
            await _drain(self)
        finally:
            self._active_fallback = None
        return usage

    try:
        await session.prompt("go")
        await _drain(session)
        (row,) = _keepalive_rows(session)
        monkeypatch.setattr(Session, "_cache_keepalive_ping", ping_then_a_fallback_turn)
        await session._run_cache_keepalive(row)
        await _drain(session)
        assert _keepalive_rows(session) == [], "the ping does not re-arm a retired chain"
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_chain_end_clears_a_fired_row_a_stale_writer_restored(tmp_path) -> None:
    """Review R1-5: a refusal is an explicit clear, not a bare return."""
    wire = Wire([*TURN])
    session = _session(tmp_path, wire, {"goal": "g"})
    try:
        await session.prompt("go")
        await _drain(session)
        (row,) = _keepalive_rows(session)
        # The pump retired the fired row, then a full-list writer whose snapshot
        # predates that wrote it straight back.
        await session._wake.update([])
        await session._wake.update([row])
        await session._run_cache_keepalive(row.model_copy(update={"prefix_digest": "stale"}))
        await _drain(session)
        assert len(wire.bodies) == 2
        assert _keepalive_rows(session) == []
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_always_on_reads_the_sessions_own_root_once(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review R1-4: ``team_bridge.session`` from ``self._config_dir``, read once.

    Review R2-2: only a read that COMPLETED is cached. A failed one (the
    ``None`` ``read_config_values`` returns for a file it cannot read right now)
    covers nothing, and the next turn end asks again rather than keeping this
    runtime's keep-alive off for good.
    """
    import local_operator.config as config_mod
    from local_operator.compaction.api import CompactionSettings
    from local_operator.team_bridge.settings import SESSION_PATH

    wire = Wire([])
    session = _session(tmp_path, wire, {"goal": "g"})
    monkeypatch.setattr(Session, "_aida_is_hers", lambda self: False)
    own_root = tmp_path / "own-root"
    session._config_dir = own_root
    reads: list[Path] = []
    failing = {"left": 1}

    def read(root: Path) -> dict[str, Any] | None:
        reads.append(root)
        if failing["left"]:
            failing["left"] -= 1
            return None  # a torn/unreadable config.yml, config.py's own contract
        return {SESSION_PATH[0]: {SESSION_PATH[1]: session._session_id}}

    monkeypatch.setattr(config_mod, "read_config_values", read)
    try:
        session._compaction_settings = CompactionSettings(keepalive_mode="always_on")
        assert session._keepalive_settings() is None, "an unreadable read covers nothing"
        assert session._keepalive_settings() is not None, "and is retried, not cached"
        assert session._keepalive_settings() is not None
        assert reads == [own_root] * 2, "the session's own root, retried once after the failure"
        session._compaction_settings = CompactionSettings(keepalive_mode="chief_of_staff")
        assert session._keepalive_settings() is None
    finally:
        await session.dispose()


# ---------------------------------------------------------------------------
# Gemini 4+ bounded in-turn tool-wait prompt-cache keep-alive
# ---------------------------------------------------------------------------

GEMINI4_VERTEX_SPEC = ModelSpec(
    provider="google-vertex",
    model_id="gemini-4-neon",
    context_window=1_000_000,
    max_output_tokens=65_536,
    reasoning=True,
    reasoning_effort="medium",
    reasoning_efforts=("low", "medium", "high", "xhigh"),
    supports_prompt_cache=True,
)


def _google_sse(
    *,
    prompt: int = 200_000,
    cached: int = 190_000,
    text: str | None = None,
    tool_calls: list[tuple[str, str, dict[str, Any]]] | None = None,
) -> bytes:
    parts: list[dict[str, Any]] = []
    if tool_calls:
        for idx, (call_id, name, args) in enumerate(tool_calls):
            part: dict[str, Any] = {"functionCall": {"id": call_id, "name": name, "args": args}}
            if idx == 0:
                part["thoughtSignature"] = "sig-native-g4"
            parts.append(part)
    else:
        parts.append({"text": text or "OK."})
    payload = {
        "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}],
        "usageMetadata": {
            "promptTokenCount": prompt,
            "cachedContentTokenCount": cached,
            "candidatesTokenCount": 4,
        },
    }
    return f"data: {json.dumps(payload)}\n\n".encode("utf-8")


class GoogleWire:
    """Real ``GoogleClient`` stream_fn backed by ``httpx.MockTransport``."""

    def __init__(
        self,
        *,
        turn_scripts: list[bytes],
        ping_scripts: list[bytes | int] | None = None,
        on_ping: Any = None,
        on_turn: Any = None,
    ) -> None:
        self.turn_scripts = list(turn_scripts)
        self.ping_scripts = list(ping_scripts or [])
        self.on_ping = on_ping
        self.on_turn = on_turn
        self.saver = False
        self.turn_requests: list[ChatRequest] = []
        self.turn_bodies: list[dict[str, Any]] = []
        self.ping_requests: list[ChatRequest] = []
        self.ping_bodies: list[dict[str, Any]] = []
        self.ping_signals: list[Any] = []
        self.ping_in_flight = 0
        self.overlapped_turn_and_ping = False

    def saver_may_reduce(self, model: Any) -> bool:
        return self.saver

    def __call__(self, request: ChatRequest, signal: Any = None):
        is_ping = request.purpose == keepalive.KEEPALIVE_PURPOSE
        if is_ping:
            self.ping_requests.append(request)
            self.ping_signals.append(signal)
            idx = len(self.ping_requests) - 1
            script = (
                self.ping_scripts[idx]
                if idx < len(self.ping_scripts)
                else _google_sse(prompt=200_000, cached=190_000, text="OK")
            )
        else:
            if self.ping_in_flight > 0:
                self.overlapped_turn_and_ping = True
            self.turn_requests.append(request)
            idx = len(self.turn_requests) - 1
            script = self.turn_scripts[idx]

        async def gen():
            if is_ping:
                self.ping_in_flight += 1
            try:
                if is_ping and self.on_ping is not None:
                    maybe = self.on_ping(request, signal)
                    if maybe is not None:
                        await maybe
                if not is_ping and self.on_turn is not None:
                    self.on_turn(request)

                def handler(http_request: httpx.Request) -> httpx.Response:
                    body = json.loads(http_request.content)
                    if is_ping:
                        self.ping_bodies.append(body)
                    else:
                        self.turn_bodies.append(body)
                    if isinstance(script, int):
                        return httpx.Response(
                            script,
                            json={"error": {"message": "upstream unavailable"}},
                        )
                    return httpx.Response(
                        200, content=script, headers={"content-type": "text/event-stream"}
                    )

                async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
                    client = GoogleClient(vertex=True, http_client=http)
                    async for event in client.stream(request, "synthetic-vertex-key"):
                        if signal is not None and signal.aborted:
                            return
                        yield event
            finally:
                if is_ping:
                    self.ping_in_flight -= 1

        return gen()


def _gated_bash(gates: dict[str, Any], started: list[str] | None = None) -> AgentTool:
    async def execute(tool_call_id, args, signal, on_update, context):
        cmd = str(args.get("cmd", ""))
        if started is not None:
            started.append(cmd)
        gate = gates.get(cmd)
        if gate is not None:
            await gate.wait()
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="bash",
            content=[TextContent(text=f"done {cmd}")],
        )

    return AgentTool(
        name="bash",
        description="Run shell command",
        parameters={"type": "object", "properties": {"cmd": {"type": "string"}}},
        execute=execute,
    )


def _gemini_session(
    tmp_path: Path,
    wire: GoogleWire,
    gates: dict[str, Any],
    *,
    model: ModelSpec = GEMINI4_VERTEX_SPEC,
    parent_session_id: str = "",
    started: list[str] | None = None,
) -> Session:
    return Session(
        model=model,
        stream_fn=wire,
        tools=[_gated_bash(gates, started=started)],
        transcript=Transcript(tmp_path / "g4-sess"),
        system_blocks_provider=_provider({"goal": "run long task"}),
        parent_session_id=parent_session_id,
    )


@pytest.mark.asyncio
async def test_in_turn_keepalive_pings_during_tool_wait_and_matches_google_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real Session + real GoogleClient: pings keep prefix warm mid-tool and stop before turn 2."""
    import asyncio

    monkeypatch.setattr(Session, "_in_turn_keepalive_interval_s", lambda self: 0.02)
    monkeypatch.setattr(Session, "_aida_is_hers", lambda self: False)

    gate = asyncio.Event()
    wire = GoogleWire(
        turn_scripts=[
            _google_sse(
                prompt=200_000,
                cached=190_000,
                tool_calls=[("fc_1", "bash", {"cmd": "slow"})],
            ),
            _google_sse(prompt=201_000, cached=195_000, text="all done"),
        ]
    )
    session = _gemini_session(tmp_path, wire, {"slow": gate})
    events: list[Any] = []
    session.subscribe(events.append)
    try:
        turn_task = asyncio.create_task(session.prompt("wait for build"))
        await wait_for(lambda: len(wire.ping_bodies) >= 2, timeout=3.0)
        usage_before_release = session._last_usage
        gate.set()
        await turn_task
        await _drain(session)

        assert not wire.overlapped_turn_and_ping
        assert session._in_turn_keepalive_task is None
        assert session._in_turn_active_tools == set()
        assert session._in_turn_keepalive_signal is None
        assert len(wire.turn_bodies) == 2
        assert len(wire.ping_bodies) >= 2

        ping_req = wire.ping_requests[0]
        assert ping_req.purpose == keepalive.KEEPALIVE_PURPOSE
        assert ping_req.same_route_retry is True
        assert ping_req.isolated is False
        assert ping_req.tool_choice == "none"
        assert ping_req.max_tokens == keepalive.KEEPALIVE_MAX_TOKENS

        # Byte-identical cached prefix through the real GoogleClient wire:
        # tools, toolConfig (AUTO, not NONE), systemInstruction, and durable
        # contents (excluding the transient trailing inline_ui_hint row).
        turn1, ping1, turn2 = wire.turn_bodies[0], wire.ping_bodies[0], wire.turn_bodies[1]
        assert ping1["tools"] == turn1["tools"] == turn2["tools"]
        assert ping1["toolConfig"] == {"functionCallingConfig": {"mode": "AUTO"}}
        assert ping1["toolConfig"] == turn1["toolConfig"] == turn2["toolConfig"]
        assert ping1["systemInstruction"] == turn1["systemInstruction"]
        turn1_durable = (
            turn1["contents"][:-1]
            if wire.turn_requests[0].inline_ui_hint is not None
            else turn1["contents"]
        )
        k = len(turn1_durable)
        assert k >= 1
        assert ping1["contents"][:k] == turn1_durable
        assert turn2["contents"][:k] == turn1_durable
        # The in-flight assistant tool-call turn (with native thoughtSignature)
        # is also replayed identically between the keep-alive ping and turn 2.
        assert ping1["contents"][k] == turn2["contents"][k]
        # Pings never inject messages into the conversation or emit side-channel text.
        assert all(
            keepalive.KEEPALIVE_TURN_TEXT not in getattr(m, "text", "")
            for m in session._context.messages
        )
        assert usage_before_release is not None
        assert usage_before_release.input_tokens == 200_000
    finally:
        gate.set()
        await session.dispose()


@pytest.mark.asyncio
async def test_in_turn_keepalive_covers_subagent_and_spans_parallel_tool_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Subagents get in-turn keep-alive, and pings continue until the LAST parallel tool ends."""
    import asyncio

    monkeypatch.setattr(Session, "_in_turn_keepalive_interval_s", lambda self: 0.02)
    monkeypatch.setattr(Session, "_aida_is_hers", lambda self: False)

    gate_fast = asyncio.Event()
    gate_slow = asyncio.Event()
    started: list[str] = []
    wire = GoogleWire(
        turn_scripts=[
            _google_sse(
                prompt=150_000,
                cached=0,  # >=128k cold context still qualifies
                tool_calls=[
                    ("fc_fast", "bash", {"cmd": "fast"}),
                    ("fc_slow", "bash", {"cmd": "slow"}),
                ],
            ),
            _google_sse(prompt=151_000, cached=148_000, text="finished"),
        ]
    )
    session = _gemini_session(
        tmp_path,
        wire,
        {"fast": gate_fast, "slow": gate_slow},
        parent_session_id="parent-session-1",
        started=started,
    )
    try:
        turn_task = asyncio.create_task(session.prompt("run parallel checks"))
        # Wait for both tools to enter their bodies AND for Session._run_turn to
        # drain both ToolExecutionStartEvents from the loop queue into
        # _in_turn_active_tools before releasing gate_fast.
        await wait_for(
            lambda: "fast" in started
            and "slow" in started
            and session._in_turn_active_tools == {"fc_fast", "fc_slow"},
            timeout=3.0,
        )
        # End the first tool; keepalive MUST stay alive while the second tool is still running.
        gate_fast.set()
        await wait_for(lambda: "fc_fast" not in session._in_turn_active_tools, timeout=3.0)
        assert session._in_turn_active_tools == {"fc_slow"}
        count_after_first_end = len(wire.ping_bodies)
        await wait_for(lambda: len(wire.ping_bodies) > count_after_first_end, timeout=3.0)
        gate_slow.set()
        await turn_task
        await _drain(session)
        assert session._in_turn_active_tools == set()
        assert session._in_turn_keepalive_task is None
    finally:
        gate_fast.set()
        gate_slow.set()
        await session.dispose()


@pytest.mark.asyncio
async def test_in_turn_keepalive_aborts_in_flight_ping_before_next_model_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the last tool ends mid-ping, the ping's AbortSignal fires before turn 2 starts."""
    import asyncio

    monkeypatch.setattr(Session, "_in_turn_keepalive_interval_s", lambda self: 0.01)

    tool_gate = asyncio.Event()
    ping_entered = asyncio.Event()
    timeline: list[str] = []

    async def hanging_ping(request: ChatRequest, signal: Any) -> None:
        ping_entered.set()
        timeline.append("ping_entered")
        assert signal is not None
        try:
            await signal.wait()
            timeline.append("ping_aborted")
        except asyncio.CancelledError:
            timeline.append("ping_cancelled")
            raise

    def on_turn(request: ChatRequest) -> None:
        timeline.append(f"turn_{len(wire.turn_requests)}")

    wire = GoogleWire(
        turn_scripts=[
            _google_sse(
                prompt=200_000,
                cached=180_000,
                tool_calls=[("fc_1", "bash", {"cmd": "slow"})],
            ),
            _google_sse(prompt=201_000, cached=195_000, text="done"),
        ],
        on_ping=hanging_ping,
        on_turn=on_turn,
    )
    session = _gemini_session(tmp_path, wire, {"slow": tool_gate})
    try:
        turn_task = asyncio.create_task(session.prompt("go"))
        await asyncio.wait_for(ping_entered.wait(), timeout=3.0)
        assert session._in_turn_keepalive_signal is not None
        tool_gate.set()
        await turn_task
        await _drain(session)

        assert not wire.overlapped_turn_and_ping
        assert wire.ping_signals[0].aborted is True
        assert timeline.index("turn_2") > timeline.index("ping_entered")
        assert "ping_aborted" in timeline or "ping_cancelled" in timeline
        stop_idx = (
            timeline.index("ping_aborted")
            if "ping_aborted" in timeline
            else timeline.index("ping_cancelled")
        )
        assert stop_idx < timeline.index("turn_2")
    finally:
        tool_gate.set()
        await session.dispose()


@pytest.mark.asyncio
async def test_in_turn_keepalive_caps_at_max_pings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A single long tool wait sends at most GEMINI_IN_TURN_KEEPALIVE_MAX_PINGS pings."""
    import asyncio

    monkeypatch.setattr(Session, "_in_turn_keepalive_interval_s", lambda self: 0.01)
    gate = asyncio.Event()
    wire = GoogleWire(
        turn_scripts=[
            _google_sse(
                prompt=200_000,
                cached=190_000,
                tool_calls=[("fc_1", "bash", {"cmd": "very_slow"})],
            ),
            _google_sse(prompt=201_000, cached=195_000, text="done"),
        ]
    )
    session = _gemini_session(tmp_path, wire, {"very_slow": gate})
    try:
        turn_task = asyncio.create_task(session.prompt("long wait"))
        await wait_for(
            lambda: len(wire.ping_bodies) == keepalive.GEMINI_IN_TURN_KEEPALIVE_MAX_PINGS
            and session._in_turn_keepalive_task is None,
            timeout=3.0,
        )
        # Wait several more intervals to prove no 5th ping fires.
        await asyncio.sleep(0.08)
        assert len(wire.ping_bodies) == keepalive.GEMINI_IN_TURN_KEEPALIVE_MAX_PINGS
        gate.set()
        await turn_task
    finally:
        gate.set()
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_mode", ["low_cache_read", "provider_error"])
async def test_in_turn_keepalive_circuit_breaker_stops_without_breaking_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_mode: str
) -> None:
    """Cold ping (<50% cache read) or provider error stops loop cleanly; live turn succeeds."""
    import asyncio

    monkeypatch.setattr(Session, "_in_turn_keepalive_interval_s", lambda self: 0.01)
    gate = asyncio.Event()
    ping_script: bytes | int = (
        _google_sse(prompt=200_000, cached=0, text="OK")
        if failure_mode == "low_cache_read"
        else 503
    )
    wire = GoogleWire(
        turn_scripts=[
            _google_sse(
                prompt=200_000,
                cached=190_000,
                tool_calls=[("fc_1", "bash", {"cmd": "slow"})],
            ),
            _google_sse(prompt=201_000, cached=195_000, text="turn survived"),
        ],
        ping_scripts=[ping_script],
    )
    session = _gemini_session(tmp_path, wire, {"slow": gate})
    try:
        turn_task = asyncio.create_task(session.prompt("go"))
        await wait_for(
            lambda: len(wire.ping_requests) == 1 and session._in_turn_keepalive_task is None,
            timeout=3.0,
        )
        await asyncio.sleep(0.06)
        assert len(wire.ping_requests) == 1, "circuit breaker must prevent a 2nd cold/failed ping"
        gate.set()
        await turn_task
        assert any(
            getattr(m, "role", "") == "assistant" and "turn survived" in getattr(m, "text", "")
            for m in session._context.messages
        )
    finally:
        gate.set()
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "gate_case",
    [
        "env_disabled",
        "mode_off",
        "saver_active",
        "daily_cap",
        "ledger_unreadable",
        "non_gemini4",
        "small_context",
        "active_fallback",
    ],
)
async def test_in_turn_keepalive_gates_suppress_pings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gate_case: str
) -> None:
    """Every opt-out, cap, model, size, saver, and fallback gate suppresses in-turn pings."""
    import asyncio

    from local_operator.compaction.api import CompactionSettings

    monkeypatch.setattr(Session, "_in_turn_keepalive_interval_s", lambda self: 0.01)
    if gate_case == "env_disabled":
        monkeypatch.setenv(keepalive.IN_TURN_KEEPALIVE_ENV_VAR, "0")
    elif gate_case == "daily_cap":
        monkeypatch.setattr(Session, "_keepalive_daily_count", lambda self: 24)
    elif gate_case == "ledger_unreadable":
        monkeypatch.setattr(Session, "_keepalive_daily_count", lambda self: None)

    model = (
        ModelSpec(provider="google-vertex", model_id="gemini-3.8-flash", supports_prompt_cache=True)
        if gate_case == "non_gemini4"
        else GEMINI4_VERTEX_SPEC
    )
    prompt_tokens = 30_000 if gate_case == "small_context" else 200_000
    cached_tokens = 25_000 if gate_case == "small_context" else 190_000
    gate = asyncio.Event()
    wire = GoogleWire(
        turn_scripts=[
            _google_sse(
                prompt=prompt_tokens,
                cached=cached_tokens,
                tool_calls=[("fc_1", "bash", {"cmd": "slow"})],
            ),
            _google_sse(prompt=prompt_tokens + 1000, cached=cached_tokens, text="ok"),
        ]
    )
    if gate_case == "saver_active":
        wire.saver = True
    session = _gemini_session(tmp_path, wire, {"slow": gate}, model=model)
    if gate_case == "mode_off":
        session._compaction_settings = CompactionSettings(keepalive_mode="off")
    if gate_case == "active_fallback":
        session._active_fallback = ModelSpec(provider="openai", model_id="gpt-5.4")
    try:
        turn_task = asyncio.create_task(session.prompt("go"))
        await wait_for(lambda: len(wire.turn_bodies) == 1, timeout=3.0)
        await asyncio.sleep(0.06)
        assert wire.ping_requests == []
        gate.set()
        await turn_task
    finally:
        gate.set()
        await session.dispose()


@pytest.mark.asyncio
async def test_in_turn_keepalive_abort_and_dispose_clean_up_in_flight_ping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Session.abort() and dispose() immediately abort any in-flight ping and clear state."""
    import asyncio

    monkeypatch.setattr(Session, "_in_turn_keepalive_interval_s", lambda self: 0.01)
    tool_gate = asyncio.Event()
    ping_entered = asyncio.Event()

    async def hanging_ping(request: ChatRequest, signal: Any) -> None:
        ping_entered.set()
        await signal.wait()

    wire = GoogleWire(
        turn_scripts=[
            _google_sse(
                prompt=200_000,
                cached=190_000,
                tool_calls=[("fc_1", "bash", {"cmd": "slow"})],
            ),
        ],
        on_ping=hanging_ping,
    )
    session = _gemini_session(tmp_path, wire, {"slow": tool_gate})
    try:
        turn_task = asyncio.create_task(session.prompt("go"))
        await asyncio.wait_for(ping_entered.wait(), timeout=3.0)
        active_sig = session._in_turn_keepalive_signal
        assert active_sig is not None
        session.abort("user cancelled")
        assert active_sig.aborted is True
        tool_gate.set()
        await turn_task
        assert session._in_turn_keepalive_task is None
        assert session._in_turn_keepalive_signal is None
        assert session._in_turn_active_tools == set()
    finally:
        tool_gate.set()
        await session.dispose()


class _GuardTeardownSpy:
    """Counts the Guard turn-teardown calls ``Session._run_turn`` makes from its ``finally``.

    ``settle_auto_work_turn`` is replaced rather than wrapped: with no team selected
    it is a no-op in production, and a pure recorder keeps these tests off every
    Guard key, consent and queue path. ``exit_work_turn`` and ``clear_session_team``
    call through so the real running-turn count (what Finish reads) is observable.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from local_operator.guard import work_runtime as rt

        self.settled: list[dict[str, Any]] = []
        self.exited: list[tuple[Path | str, str]] = []
        self.team_cleared: list[tuple[Path | str, str]] = []
        real_exit = rt.exit_work_turn
        real_clear = rt.clear_session_team

        def settle(config_dir: Any, session_id: str, **kwargs: Any) -> int:
            self.settled.append({"session_id": session_id, **kwargs})
            return 0

        def exit_turn(config_dir: Any, session_id: str) -> None:
            self.exited.append((config_dir, session_id))
            real_exit(config_dir, session_id)

        def clear_team(config_dir: Any, session_id: str) -> None:
            self.team_cleared.append((config_dir, session_id))
            real_clear(config_dir, session_id)

        monkeypatch.setattr(rt, "settle_auto_work_turn", settle)
        monkeypatch.setattr(rt, "exit_work_turn", exit_turn)
        monkeypatch.setattr(rt, "clear_session_team", clear_team)

    def assert_torn_down_once(self, session: Session) -> None:
        """Settlement, team-clear and the running-count decrement each ran exactly once."""
        from local_operator.guard import work_runtime as rt

        assert len(self.settled) == 1, self.settled
        assert self.exited == [(session._config_dir, session._session_id)]
        assert self.team_cleared == [(session._config_dir, session._session_id)]
        # What ``finish_work_session`` consults: a leaked count makes Finish refuse
        # "mid-turn" for a turn that has already ended.
        assert not rt.is_work_turn_running(session._config_dir, session._session_id)
        # The turn's ContextVar binding is reset, not left pointing at this session.
        assert rt.current_work_session() is None


@pytest.mark.asyncio
async def test_a_turn_cancelled_while_joining_an_unwinding_ping_still_settles_guard_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelling the turn at ``_run_turn``'s final keep-alive join must not skip Guard teardown.

    ``asyncio.gather(..., return_exceptions=True)`` absorbs the PING's cancellation but
    still raises when the awaiting TURN is cancelled. That join sits at the head of the
    turn's ``finally``; without its own ``finally`` the raise skipped Guard settlement,
    the ContextVar/team reset and ``exit_work_turn`` -- leaving a process-local running
    count that made Finish refuse after the turn had ended.
    """
    import asyncio

    from local_operator.guard import work_runtime as rt

    monkeypatch.setattr(Session, "_in_turn_keepalive_interval_s", lambda self: 0.01)
    spy = _GuardTeardownSpy(monkeypatch)
    tool_gate = asyncio.Event()
    ping_entered = asyncio.Event()
    ping_unwinding = asyncio.Event()
    unwind_gate = asyncio.Event()

    async def ping_that_unwinds_slowly(request: ChatRequest, signal: Any) -> None:
        ping_entered.set()
        try:
            # Parked until the join cancels this task; ``signal`` is aborted first but
            # this stand-in ignores it so the ping is still mid-unwind at the join.
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            ping_unwinding.set()
            await unwind_gate.wait()
            raise

    wire = GoogleWire(
        turn_scripts=[
            _google_sse(
                prompt=200_000,
                cached=190_000,
                tool_calls=[("fc_1", "bash", {"cmd": "slow"})],
            ),
        ],
        on_ping=ping_that_unwinds_slowly,
    )
    session = _gemini_session(tmp_path, wire, {"slow": tool_gate})
    try:
        turn_task = asyncio.create_task(session.prompt("go"))
        await asyncio.wait_for(ping_entered.wait(), timeout=3.0)
        assert rt.is_work_turn_running(session._config_dir, session._session_id)

        # First cancel unwinds the turn into ``_run_turn``'s finally, which cancels the
        # ping and parks on the join while the ping unwinds.
        turn_task.cancel()
        await asyncio.wait_for(ping_unwinding.wait(), timeout=3.0)
        assert not turn_task.done()
        assert spy.settled == [] and spy.exited == []

        # Second cancel lands ON the join: gather re-raises it once the ping settles.
        turn_task.cancel()
        unwind_gate.set()
        with pytest.raises(asyncio.CancelledError):
            await turn_task

        assert turn_task.cancelled()
        spy.assert_torn_down_once(session)
    finally:
        tool_gate.set()
        unwind_gate.set()
        await session.dispose()


@pytest.mark.asyncio
async def test_a_failing_keepalive_join_still_settles_guard_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A join that RAISES (not only one that is cancelled) must still reach Guard teardown."""
    import asyncio

    monkeypatch.setattr(Session, "_in_turn_keepalive_interval_s", lambda self: 0.01)
    spy = _GuardTeardownSpy(monkeypatch)
    tool_gate = asyncio.Event()
    wire = GoogleWire(
        turn_scripts=[
            _google_sse(
                prompt=200_000,
                cached=190_000,
                tool_calls=[("fc_1", "bash", {"cmd": "slow"})],
            ),
        ],
    )
    session = _gemini_session(tmp_path, wire, {"slow": tool_gate})

    async def join_that_raises(self: Session, *, clear_tools: bool = False) -> None:
        raise RuntimeError("keep-alive join failed")

    real_join = Session._stop_in_turn_keepalive
    monkeypatch.setattr(Session, "_stop_in_turn_keepalive", join_that_raises)
    try:
        turn_task = asyncio.create_task(session.prompt("go"))
        await wait_for(lambda: len(wire.ping_requests) >= 1, timeout=3.0)
        tool_gate.set()
        try:
            await asyncio.wait_for(turn_task, timeout=5.0)
        except RuntimeError:
            pass
        spy.assert_torn_down_once(session)
    finally:
        tool_gate.set()
        # ``dispose`` joins through the same method; give it the real one back.
        monkeypatch.setattr(Session, "_stop_in_turn_keepalive", real_join)
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("ping_outcome", ["ping_ok", "ping_provider_error"])
async def test_the_keepalive_join_leaves_guard_teardown_running_exactly_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ping_outcome: str
) -> None:
    """Normal completion, with a healthy or a failed ping, tears Guard down once -- not twice."""
    import asyncio

    monkeypatch.setattr(Session, "_in_turn_keepalive_interval_s", lambda self: 0.01)
    spy = _GuardTeardownSpy(monkeypatch)
    tool_gate = asyncio.Event()
    wire = GoogleWire(
        turn_scripts=[
            _google_sse(
                prompt=200_000,
                cached=190_000,
                tool_calls=[("fc_1", "bash", {"cmd": "slow"})],
            ),
            _google_sse(prompt=201_000, cached=195_000, text="turn survived"),
        ],
        ping_scripts=[503] if ping_outcome == "ping_provider_error" else [],
    )
    session = _gemini_session(tmp_path, wire, {"slow": tool_gate})
    try:
        turn_task = asyncio.create_task(session.prompt("go"))
        await wait_for(lambda: len(wire.ping_requests) >= 1, timeout=3.0)
        tool_gate.set()
        await asyncio.wait_for(turn_task, timeout=5.0)
        assert any(
            getattr(m, "role", "") == "assistant" and "turn survived" in getattr(m, "text", "")
            for m in session._context.messages
        )
        spy.assert_torn_down_once(session)
    finally:
        tool_gate.set()
        await session.dispose()


def _slow_unwind_bash(
    *,
    tool_started: Any,
    tool_gate: Any,
    unwind_gate: Any,
) -> AgentTool:
    """Tool that holds open during post-abort unwind until ``unwind_gate`` opens."""
    import asyncio

    async def execute(tool_call_id, args, signal, on_update, context):
        tool_started.set()
        try:
            await tool_gate.wait()
        except asyncio.CancelledError:
            await unwind_gate.wait()
            raise
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="bash",
            content=[TextContent(text="done slow")],
        )

    return AgentTool(
        name="bash",
        description="Run shell command",
        parameters={"type": "object", "properties": {"cmd": {"type": "string"}}},
        execute=execute,
    )


@pytest.mark.asyncio
async def test_in_turn_keepalive_abort_while_sleeping_during_slow_tool_unwind_sends_zero_pings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Session.abort() during a slow tool unwind cancels keep-alive sleep so zero pings fire."""
    import asyncio

    monkeypatch.setattr(Session, "_in_turn_keepalive_interval_s", lambda self: 0.05)
    tool_started = asyncio.Event()
    tool_gate = asyncio.Event()
    unwind_gate = asyncio.Event()
    wire = GoogleWire(
        turn_scripts=[
            _google_sse(
                prompt=200_000,
                cached=190_000,
                tool_calls=[("fc_1", "bash", {"cmd": "slow"})],
            ),
        ]
    )
    session = Session(
        model=GEMINI4_VERTEX_SPEC,
        stream_fn=wire,
        tools=[
            _slow_unwind_bash(
                tool_started=tool_started,
                tool_gate=tool_gate,
                unwind_gate=unwind_gate,
            )
        ],
        transcript=Transcript(tmp_path / "g4-abort-sleep"),
        system_blocks_provider=_provider({"goal": "run long task"}),
    )
    try:
        turn_task = asyncio.create_task(session.prompt("go"))
        await asyncio.wait_for(tool_started.wait(), timeout=3.0)
        await wait_for(lambda: session._in_turn_keepalive_task is not None, timeout=3.0)
        assert wire.ping_requests == []

        # Abort while keep-alive is sleeping and the tool is still unwinding.
        session.abort("user cancelled")
        await wait_for(lambda: session._in_turn_keepalive_task is None, timeout=3.0)
        assert not turn_task.done(), "tool must still be unwinding when keep-alive exits"
        # Starting keep-alive while already aborted is a no-op.
        session._maybe_start_in_turn_keepalive()
        assert session._in_turn_keepalive_task is None

        # Wait multiple intervals while the slow tool keeps unwinding: zero pings.
        await asyncio.sleep(0.12)
        assert wire.ping_requests == []

        unwind_gate.set()
        tool_gate.set()
        await turn_task
        assert wire.ping_requests == []
    finally:
        unwind_gate.set()
        tool_gate.set()
        await session.dispose()


@pytest.mark.asyncio
async def test_in_turn_keepalive_abort_cancels_in_flight_ping_before_tool_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Session.abort() aborts and cancels an in-flight ping without waiting for the tool."""
    import asyncio

    monkeypatch.setattr(Session, "_in_turn_keepalive_interval_s", lambda self: 0.01)
    tool_started = asyncio.Event()
    tool_gate = asyncio.Event()
    unwind_gate = asyncio.Event()
    ping_entered = asyncio.Event()
    ping_cancelled = asyncio.Event()
    never = asyncio.Event()

    async def blocked_ping(request: ChatRequest, signal: Any) -> None:
        ping_entered.set()
        try:
            # Block on an event that never sets so exit proves task cancellation
            # (not merely cooperative polling of signal).
            await never.wait()
        except asyncio.CancelledError:
            ping_cancelled.set()
            raise

    wire = GoogleWire(
        turn_scripts=[
            _google_sse(
                prompt=200_000,
                cached=190_000,
                tool_calls=[("fc_1", "bash", {"cmd": "slow"})],
            ),
        ],
        on_ping=blocked_ping,
    )
    session = Session(
        model=GEMINI4_VERTEX_SPEC,
        stream_fn=wire,
        tools=[
            _slow_unwind_bash(
                tool_started=tool_started,
                tool_gate=tool_gate,
                unwind_gate=unwind_gate,
            )
        ],
        transcript=Transcript(tmp_path / "g4-abort-inflight"),
        system_blocks_provider=_provider({"goal": "run long task"}),
    )
    try:
        turn_task = asyncio.create_task(session.prompt("go"))
        await asyncio.wait_for(ping_entered.wait(), timeout=3.0)
        active_sig = session._in_turn_keepalive_signal
        assert active_sig is not None

        session.abort("user cancelled")
        assert active_sig.aborted is True
        await asyncio.wait_for(ping_cancelled.wait(), timeout=3.0)
        await wait_for(
            lambda: session._in_turn_keepalive_task is None
            and session._in_turn_keepalive_signal is None,
            timeout=3.0,
        )
        assert not turn_task.done(), "in-flight ping must cancel before the slow tool finishes"
        await asyncio.sleep(0.05)
        assert len(wire.ping_requests) == 1

        unwind_gate.set()
        tool_gate.set()
        await turn_task
    finally:
        never.set()
        unwind_gate.set()
        tool_gate.set()
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("switch_kind", "use_set_model"),
    [
        ("provider", True),
        ("effort", True),
        ("provider", False),
        ("effort", False),
    ],
)
async def test_in_turn_keepalive_route_switch_stops_without_cold_ping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    switch_kind: str,
    use_set_model: bool,
) -> None:
    """Mid-wait provider or reasoning_effort changes stop keep-alive without a cold ping."""
    import asyncio

    monkeypatch.setattr(Session, "_in_turn_keepalive_interval_s", lambda self: 0.05)
    tool_started = asyncio.Event()
    gate = asyncio.Event()
    unwind_gate = asyncio.Event()
    wire = GoogleWire(
        turn_scripts=[
            _google_sse(
                prompt=200_000,
                cached=190_000,
                tool_calls=[("fc_1", "bash", {"cmd": "slow"})],
            ),
            _google_sse(prompt=201_000, cached=0, text="done"),
        ]
    )
    session = Session(
        model=GEMINI4_VERTEX_SPEC,
        stream_fn=wire,
        tools=[
            _slow_unwind_bash(
                tool_started=tool_started,
                tool_gate=gate,
                unwind_gate=unwind_gate,
            )
        ],
        transcript=Transcript(tmp_path / "g4-route-switch"),
        system_blocks_provider=_provider({"goal": "run long task"}),
    )
    try:
        turn_task = asyncio.create_task(session.prompt("go"))
        await asyncio.wait_for(tool_started.wait(), timeout=3.0)
        await wait_for(lambda: session._in_turn_keepalive_task is not None, timeout=3.0)
        assert wire.ping_requests == []

        if switch_kind == "provider":
            switched = GEMINI4_VERTEX_SPEC.model_copy(update={"provider": "google"})
        else:
            switched = GEMINI4_VERTEX_SPEC.model_copy(update={"reasoning_effort": "high"})

        if use_set_model:
            session.set_model(switched)
        else:
            session._model = switched

        await wait_for(lambda: session._in_turn_keepalive_task is None, timeout=3.0)
        await asyncio.sleep(0.12)
        assert wire.ping_requests == []

        gate.set()
        await turn_task
        assert wire.ping_requests == []
    finally:
        unwind_gate.set()
        gate.set()
        await session.dispose()


@pytest.mark.asyncio
async def test_in_turn_keepalive_turn_end_event_clears_unmatched_tool_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TurnEndEvent clears _in_turn_active_tools and stops keep-alive on unmatched tool start."""
    import asyncio

    monkeypatch.setattr(Session, "_in_turn_keepalive_interval_s", lambda self: 0.015)
    wire = GoogleWire(turn_scripts=[])
    session = _gemini_session(tmp_path, wire, {})
    observed: dict[str, Any] = {}

    async def fake_loop_run(initial, context, config, signal, *, generation=0):
        session._last_usage = Usage(
            provider="google-vertex",
            model_id="gemini-4-neon",
            input_tokens=200_000,
            context_tokens=200_000,
            cache_read_tokens=190_000,
        )
        yield AgentStartEvent(generation=generation)
        yield ToolExecutionStartEvent(
            tool_call_id="fc_orphan",
            tool_name="bash",
            args={"cmd": "orphan"},
        )
        await wait_for(lambda: len(wire.ping_requests) >= 1, timeout=3.0)
        observed["tools_before_turn_end"] = set(session._in_turn_active_tools)
        # Emit TurnEndEvent without any matching ToolExecutionEndEvent.
        yield TurnEndEvent(message=None, tool_results=[])
        # Control returns here right after Session._run_turn handles TurnEndEvent
        # and BEFORE AgentEndEvent / the next model turn.
        observed["tools_after_turn_end"] = set(session._in_turn_active_tools)
        observed["task_after_turn_end"] = session._in_turn_keepalive_task
        observed["signal_after_turn_end"] = session._in_turn_keepalive_signal
        pings_at_turn_end = len(wire.ping_requests)
        await asyncio.sleep(0.06)
        observed["pings_at_turn_end"] = pings_at_turn_end
        observed["pings_after_wait"] = len(wire.ping_requests)
        yield AgentEndEvent(messages=[], generation=generation)

    monkeypatch.setattr(session._loop, "run", fake_loop_run)
    try:
        await session.prompt("orphan start")
        assert observed["tools_before_turn_end"] == {"fc_orphan"}
        assert observed["tools_after_turn_end"] == set()
        assert observed["task_after_turn_end"] is None
        assert observed["signal_after_turn_end"] is None
        assert observed["pings_at_turn_end"] >= 1
        assert observed["pings_after_wait"] == observed["pings_at_turn_end"]
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_in_turn_keepalive_daily_max_zero_honored_without_session_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """keepalive_daily_max=0 stops in-turn pings even when _session_id is empty."""
    import asyncio

    from local_operator.compaction.api import CompactionSettings

    monkeypatch.setattr(Session, "_in_turn_keepalive_interval_s", lambda self: 0.01)
    daily_count_calls = 0

    def fail_if_called(self: Session) -> int:
        nonlocal daily_count_calls
        daily_count_calls += 1
        return 0

    monkeypatch.setattr(Session, "_keepalive_daily_count", fail_if_called)
    gate = asyncio.Event()
    started: list[str] = []
    wire = GoogleWire(
        turn_scripts=[
            _google_sse(
                prompt=200_000,
                cached=190_000,
                tool_calls=[("fc_1", "bash", {"cmd": "slow"})],
            ),
            _google_sse(prompt=201_000, cached=195_000, text="done"),
        ]
    )
    session = _gemini_session(tmp_path, wire, {"slow": gate}, started=started)
    session._session_id = ""
    session._compaction_settings = CompactionSettings(keepalive_daily_max=0)
    try:
        turn_task = asyncio.create_task(session.prompt("go"))
        await wait_for(
            lambda: "slow" in started and "fc_1" in session._in_turn_active_tools,
            timeout=3.0,
        )
        await wait_for(lambda: session._in_turn_keepalive_task is None, timeout=3.0)
        await asyncio.sleep(0.05)
        assert wire.ping_requests == []
        assert daily_count_calls == 0
        gate.set()
        await turn_task
    finally:
        gate.set()
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "toggle_case",
    [
        "saver_active",
        "env_disabled",
        "mode_off",
        "aborted",
        "daily_max_zero",
        "provider_switch",
        "effort_switch",
    ],
)
async def test_in_turn_keepalive_rechecks_live_gates_after_daily_count_hop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, toggle_case: str
) -> None:
    """Toggling Saver/env/mode/abort/daily_max/route during to_thread aborts before dispatch."""
    import asyncio

    from local_operator.compaction.api import CompactionSettings

    monkeypatch.setattr(Session, "_in_turn_keepalive_interval_s", lambda self: 0.01)
    gate = asyncio.Event()
    started: list[str] = []
    loop = asyncio.get_running_loop()
    hop_ran = asyncio.Event()
    wire = GoogleWire(
        turn_scripts=[
            _google_sse(
                prompt=200_000,
                cached=190_000,
                tool_calls=[("fc_1", "bash", {"cmd": "slow"})],
            ),
            _google_sse(prompt=201_000, cached=195_000, text="done"),
        ]
    )
    session = _gemini_session(tmp_path, wire, {"slow": gate}, started=started)
    session._session_id = "sess-hop-check"

    def toggle_during_hop() -> int:
        if toggle_case == "saver_active":
            wire.saver = True
        elif toggle_case == "env_disabled":
            monkeypatch.setenv(keepalive.IN_TURN_KEEPALIVE_ENV_VAR, "0")
        elif toggle_case == "mode_off":
            session._compaction_settings = CompactionSettings(keepalive_mode="off")
        elif toggle_case == "aborted":
            session._abort_requested = True
        elif toggle_case == "daily_max_zero":
            session._compaction_settings = CompactionSettings(keepalive_daily_max=0)
        elif toggle_case == "provider_switch":
            session._model = GEMINI4_VERTEX_SPEC.model_copy(update={"provider": "google"})
        elif toggle_case == "effort_switch":
            session._model = GEMINI4_VERTEX_SPEC.model_copy(update={"reasoning_effort": "high"})
        loop.call_soon_threadsafe(hop_ran.set)
        return 0

    monkeypatch.setattr(session, "_keepalive_daily_count", toggle_during_hop)
    try:
        turn_task = asyncio.create_task(session.prompt("go"))
        await asyncio.wait_for(hop_ran.wait(), timeout=3.0)
        await wait_for(lambda: session._in_turn_keepalive_task is None, timeout=3.0)
        await asyncio.sleep(0.05)
        assert wire.ping_requests == []
        gate.set()
        await turn_task
    finally:
        gate.set()
        await session.dispose()


# ---------------------------------------------------------------------------
# Anthropic 5-minute prompt-cache in-turn keep-alive
# ---------------------------------------------------------------------------

ANTHROPIC_SONNET_SPEC = ModelSpec(
    provider="anthropic",
    model_id="claude-sonnet-5-5",
    context_window=1_000_000,
    max_output_tokens=65_536,
    supports_prompt_cache=True,
    supports_images=True,
)


def _anthropic_5m_sse(
    step: int,
    *,
    input_tokens: int = 12,
    cache_read: int = 180_000,
    cache_write_5m: int = 9_000,
    cache_write_1h: int = 0,
    tool_cmd: str | None = None,
    text: str = "OK.",
) -> bytes:
    write_total = cache_write_5m + cache_write_1h
    usage: dict[str, Any] = {
        "input_tokens": input_tokens,
        "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": write_total,
        "cache_creation": {
            "ephemeral_5m_input_tokens": cache_write_5m,
            "ephemeral_1h_input_tokens": cache_write_1h,
        },
    }
    if tool_cmd is not None:
        blocks: list[tuple[str, dict[str, Any]]] = [
            (
                "content_block_start",
                {
                    "index": 0,
                    "content_block": {"type": "tool_use", "id": f"tu_{step}", "name": "bash"},
                },
            ),
            (
                "content_block_delta",
                {
                    "index": 0,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": json.dumps({"cmd": tool_cmd}),
                    },
                },
            ),
            ("content_block_stop", {"index": 0}),
        ]
    else:
        blocks = [
            ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": text}}),
            ("content_block_stop", {"index": 0}),
        ]
    return _sse(
        [
            ("message_start", {"message": {"id": f"msg_5m_{step}", "usage": usage}}),
            *blocks,
            (
                "message_delta",
                {
                    "delta": {"stop_reason": "tool_use" if tool_cmd is not None else "end_turn"},
                    "usage": {"output_tokens": 5},
                },
            ),
            ("message_stop", {}),
        ]
    )


class AnthropicInTurnWire:
    """Real ``AnthropicClient`` stream_fn backed by ``httpx.MockTransport``."""

    def __init__(
        self,
        *,
        turn_scripts: list[bytes],
        ping_scripts: list[bytes | int] | None = None,
    ) -> None:
        self.turn_scripts = list(turn_scripts)
        self.ping_scripts = list(ping_scripts or [])
        self.saver = False
        self.turn_requests: list[ChatRequest] = []
        self.turn_bodies: list[dict[str, Any]] = []
        self.ping_requests: list[ChatRequest] = []
        self.ping_bodies: list[dict[str, Any]] = []
        self.ping_in_flight = 0
        self.overlapped_turn_and_ping = False

    def saver_may_reduce(self, model: Any) -> bool:
        return self.saver

    def __call__(self, request: ChatRequest, signal: Any = None):
        is_ping = request.purpose == keepalive.KEEPALIVE_PURPOSE
        if is_ping:
            self.ping_requests.append(request)
            idx = len(self.ping_requests) - 1
            script = (
                self.ping_scripts[idx]
                if idx < len(self.ping_scripts)
                else _anthropic_5m_sse(
                    100 + idx,
                    input_tokens=3,
                    cache_read=189_000,
                    cache_write_5m=30,
                    text="OK",
                )
            )
        else:
            if self.ping_in_flight > 0:
                self.overlapped_turn_and_ping = True
            self.turn_requests.append(request)
            idx = len(self.turn_requests) - 1
            script = self.turn_scripts[idx]

        async def gen():
            if is_ping:
                self.ping_in_flight += 1
            try:

                def handler(http_request: httpx.Request) -> httpx.Response:
                    body = json.loads(http_request.content)
                    if is_ping:
                        self.ping_bodies.append(body)
                    else:
                        self.turn_bodies.append(body)
                    if isinstance(script, int):
                        return httpx.Response(
                            script,
                            json={"error": {"message": "upstream unavailable"}},
                        )
                    return httpx.Response(
                        200, content=script, headers={"content-type": "text/event-stream"}
                    )

                async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
                    client = AnthropicClient(http_client=http)
                    async for event in client.stream(request, KEY):
                        if signal is not None and signal.aborted:
                            return
                        yield event
            finally:
                if is_ping:
                    self.ping_in_flight -= 1

        return gen()


@pytest.mark.asyncio
async def test_anthropic_5m_in_turn_keepalive_pings_match_prefix_and_stop_before_turn_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real Session + real AnthropicClient: warm 5m Claude sessions ping during
    long tool waits with a byte-identical cached prefix and stop cleanly before
    turn 2."""
    import asyncio

    gate = asyncio.Event()
    wire = AnthropicInTurnWire(
        turn_scripts=[
            _anthropic_5m_sse(
                1,
                input_tokens=12,
                cache_read=180_000,
                cache_write_5m=9_000,
                tool_cmd="render_video",
            ),
            _anthropic_5m_sse(
                2,
                input_tokens=15,
                cache_read=189_000,
                cache_write_5m=200,
                text="render finished",
            ),
        ]
    )
    session = Session(
        model=ANTHROPIC_SONNET_SPEC,
        stream_fn=wire,
        tools=[_gated_bash({"render_video": gate})],
        transcript=Transcript(tmp_path / "anth-5m-keepalive"),
        system_blocks_provider=_provider({"goal": "render video"}),
    )
    # Verify real production per-family schedule before shortening for test speed.
    assert (
        session._in_turn_keepalive_interval_s()
        == keepalive.ANTHROPIC_5M_IN_TURN_KEEPALIVE_INTERVAL_S
        == 230.0
    )
    assert (
        session._in_turn_keepalive_max_pings()
        == keepalive.ANTHROPIC_5M_IN_TURN_KEEPALIVE_MAX_PINGS
        == 4
    )

    monkeypatch.setattr(Session, "_in_turn_keepalive_interval_s", lambda self: 0.02)
    monkeypatch.setattr(Session, "_aida_is_hers", lambda self: False)
    try:
        turn_task = asyncio.create_task(session.prompt("render the 613s video"))
        await wait_for(lambda: len(wire.ping_bodies) >= 2, timeout=3.0)
        gate.set()
        await turn_task
        await _drain(session)

        assert not wire.overlapped_turn_and_ping
        assert session._in_turn_keepalive_task is None
        assert session._in_turn_active_tools == set()
        assert len(wire.turn_bodies) == 2
        assert len(wire.ping_bodies) >= 2

        turn1, ping1, turn2 = wire.turn_bodies[0], wire.ping_bodies[0], wire.turn_bodies[1]
        assert ping1["tools"] == turn1["tools"] == turn2["tools"]
        assert ping1["tool_choice"] == {"type": "auto"}
        assert ping1["tool_choice"] == turn1["tool_choice"] == turn2["tool_choice"]
        assert _without_cache_control(ping1["system"]) == _without_cache_control(turn1["system"])
        turn1_durable = (
            turn1["messages"][:-1]
            if wire.turn_requests[0].inline_ui_hint is not None
            else turn1["messages"]
        )
        k = len(turn1_durable)
        assert k >= 1
        assert _without_cache_control(ping1["messages"][:k]) == _without_cache_control(
            turn1_durable
        )
        assert _without_cache_control(turn2["messages"][:k]) == _without_cache_control(
            turn1_durable
        )
        assert _without_cache_control(ping1["messages"][k]) == _without_cache_control(
            turn2["messages"][k]
        )
    finally:
        gate.set()
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "turn_script", "ping_scripts", "expected_pings"),
    [
        # 1h TTL cache does NOT expire during a tool wait -> zero pings (long_ttl).
        (
            "long_ttl_1h",
            _anthropic_5m_sse(
                1,
                input_tokens=10,
                cache_read=180_000,
                cache_write_5m=0,
                cache_write_1h=5_000,
                tool_cmd="slow",
            ),
            None,
            0,
        ),
        # Cold 5m write (cache_read == 0) must never fire a keepalive ping (not_warm).
        (
            "cold_5m",
            _anthropic_5m_sse(
                1,
                input_tokens=10,
                cache_read=0,
                cache_write_5m=189_000,
                tool_cmd="slow",
            ),
            None,
            0,
        ),
        # Below 40k context must never fire (below_min_context).
        (
            "small_context",
            _anthropic_5m_sse(
                1,
                input_tokens=10,
                cache_read=35_000,
                cache_write_5m=1_000,
                tool_cmd="slow",
            ),
            None,
            0,
        ),
        # Exclusive-input 50% circuit breaker: Anthropic reports input_tokens=3,
        # cache_read=0, cache_write=189_000 on a cold ping -> trips after 1 ping!
        (
            "anthropic_exclusive_circuit_breaker",
            _anthropic_5m_sse(
                1,
                input_tokens=10,
                cache_read=180_000,
                cache_write_5m=9_000,
                tool_cmd="slow",
            ),
            [
                _anthropic_5m_sse(
                    99,
                    input_tokens=3,
                    cache_read=0,
                    cache_write_5m=189_000,
                    text="OK",
                )
            ],
            1,
        ),
    ],
)
async def test_anthropic_in_turn_keepalive_gates_and_exclusive_input_circuit_breaker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    turn_script: bytes,
    ping_scripts: list[bytes | int] | None,
    expected_pings: int,
) -> None:
    import asyncio

    monkeypatch.setattr(Session, "_in_turn_keepalive_interval_s", lambda self: 0.015)
    monkeypatch.setattr(Session, "_aida_is_hers", lambda self: False)
    gate = asyncio.Event()
    wire = AnthropicInTurnWire(
        turn_scripts=[
            turn_script,
            _anthropic_5m_sse(
                2, input_tokens=10, cache_read=180_000, cache_write_5m=100, text="ok"
            ),
        ],
        ping_scripts=ping_scripts,
    )
    session = Session(
        model=ANTHROPIC_SONNET_SPEC,
        stream_fn=wire,
        tools=[_gated_bash({"slow": gate})],
        transcript=Transcript(tmp_path / f"anth-gate-{case}"),
        system_blocks_provider=_provider({"goal": "check gates"}),
    )
    try:
        turn_task = asyncio.create_task(session.prompt("go"))
        await wait_for(lambda: len(wire.turn_bodies) == 1, timeout=3.0)
        if expected_pings > 0:
            await wait_for(
                lambda: len(wire.ping_requests) == expected_pings
                and session._in_turn_keepalive_task is None,
                timeout=3.0,
            )
        await asyncio.sleep(0.06)
        assert len(wire.ping_requests) == expected_pings
        gate.set()
        await turn_task
    finally:
        gate.set()
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("spec", "ping_usage", "expected_pings"),
    [
        # Inclusive-input provider (Google) with write > 0 and no context_tokens:
        # 90k / max(100k, 90k + 10k) = 90% >= 50% -> must NOT trip circuit breaker!
        (
            GEMINI4_VERTEX_SPEC,
            Usage(
                input_tokens=100_000,
                cache_read_tokens=90_000,
                cache_write_tokens=10_000,
                context_tokens=0,
            ),
            3,
        ),
        # Exclusive-input provider (Anthropic) with write == 0 and no context_tokens:
        # 45k / (55k + 45k + 0) = 45% < 50% -> MUST trip circuit breaker on ping 1!
        (
            ANTHROPIC_SONNET_SPEC,
            Usage(
                input_tokens=55_000,
                cache_read_tokens=45_000,
                cache_write_tokens=0,
                context_tokens=0,
            ),
            1,
        ),
    ],
)
async def test_in_turn_keepalive_circuit_breaker_fallback_uses_provider_input_convention(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spec: ModelSpec,
    ping_usage: Usage,
    expected_pings: int,
) -> None:
    """When ``usage.context_tokens`` is absent, ``_in_turn_keepalive_loop``
    must consult ``_cache_tokens_are_inside_input`` rather than a heuristic on
    ``write``/``raw_inp`` so inclusive providers are never double-counted and
    exclusive partial hits are never under-counted."""
    monkeypatch.setattr(Session, "_in_turn_keepalive_interval_s", lambda self: 0.005)
    monkeypatch.setattr(Session, "_in_turn_keepalive_max_pings", lambda self: 3)
    monkeypatch.setattr(Session, "_aida_is_hers", lambda self: False)

    pings_seen = 0

    async def fake_ping(self: Session, *, signal: Any = None) -> Usage:
        nonlocal pings_seen
        pings_seen += 1
        return ping_usage

    monkeypatch.setattr(Session, "_cache_keepalive_ping", fake_ping)

    session = Session(
        model=spec,
        stream_fn=lambda req, sig: None,  # type: ignore[arg-type,return-value]
        tools=[],
        transcript=Transcript(tmp_path / f"cb-fallback-{spec.provider}"),
        system_blocks_provider=_provider({"goal": "circuit breaker fallback"}),
    )
    try:
        session._in_turn_active_tools.add("call-1")
        expected_route = session._in_turn_keepalive_route()
        await session._in_turn_keepalive_loop(expected_route)
        assert pings_seen == expected_pings
    finally:
        session._in_turn_active_tools.clear()
        await session.dispose()


@pytest.mark.asyncio
async def test_in_turn_keepalive_anchor_persists_across_sequential_tools_and_clamps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In-turn keep-alive sleeps relative to the turn's actual start timestamp
    (clamped to ``[1.0, interval_s]``) rather than restarting a fresh full
    interval whenever ``_in_turn_active_tools`` briefly empties between
    sequential tools or after a slow stream."""
    import asyncio

    # 1. Deterministic monotonic math on the real 230 s Anthropic 5m schedule.
    clock = [1_000.0]
    monkeypatch.setattr("local_operator.session.session.time.monotonic", lambda: clock[0])

    unit_session = Session(
        model=ANTHROPIC_SONNET_SPEC,
        stream_fn=lambda req, sig: None,  # type: ignore[arg-type,return-value]
        tools=[],
        transcript=Transcript(tmp_path / "anchor-math"),
        system_blocks_provider=_provider({"goal": "anchor math"}),
    )
    try:
        assert unit_session._in_turn_keepalive_interval_s() == 230.0
        # Anchor unset -> full interval.
        assert unit_session._in_turn_keepalive_next_delay_s() == pytest.approx(230.0)

        # Turn starts at t=1000; 80 s slow stream elapses before tool 1 starts.
        unit_session._in_turn_keepalive_anchor_mono = 1_000.0
        clock[0] = 1_080.0
        assert unit_session._in_turn_keepalive_next_delay_s() == pytest.approx(150.0)

        # Tool 1 finishes at t=1160 (_stop_in_turn_keepalive without clear_tools):
        # anchor MUST survive so sequential tool 2 sleeps only the remaining 70 s.
        clock[0] = 1_160.0
        await unit_session._stop_in_turn_keepalive()
        assert unit_session._in_turn_keepalive_anchor_mono == 1_000.0
        assert unit_session._in_turn_keepalive_next_delay_s() == pytest.approx(70.0)

        # Overdue turn (250 s elapsed > 230 s) clamps cleanly to 1.0 s.
        clock[0] = 1_250.0
        assert unit_session._in_turn_keepalive_next_delay_s() == pytest.approx(1.0)

        # Turn end (clear_tools=True) clears the anchor and ping counter.
        unit_session._in_turn_keepalive_pings_sent = 2
        await unit_session._stop_in_turn_keepalive(clear_tools=True)
        assert unit_session._in_turn_keepalive_anchor_mono is None
        assert unit_session._in_turn_keepalive_pings_sent == 0
        assert unit_session._in_turn_keepalive_next_delay_s() == pytest.approx(230.0)
    finally:
        await unit_session.dispose()

    # 2. End-to-end sequential tools in one turn: anchor survives the brief empty
    #    gap between tool 1 and tool 2 so tool 2 fires within ~1 s instead of
    #    resetting to a fresh 10 s interval.
    monkeypatch.undo()
    monkeypatch.setattr(Session, "_aida_is_hers", lambda self: False)
    monkeypatch.setattr(Session, "_in_turn_keepalive_interval_s", lambda self: 10.0)

    two_tool_turn = _sse(
        [
            (
                "message_start",
                {
                    "message": {
                        "id": "msg_seq1",
                        "usage": {
                            "input_tokens": 12,
                            "cache_read_input_tokens": 180_000,
                            "cache_creation_input_tokens": 5_000,
                            "cache_creation": {
                                "ephemeral_5m_input_tokens": 5_000,
                                "ephemeral_1h_input_tokens": 0,
                            },
                        },
                    }
                },
            ),
            (
                "content_block_start",
                {
                    "index": 0,
                    "content_block": {"type": "tool_use", "id": "tu_seq1", "name": "bash"},
                },
            ),
            (
                "content_block_delta",
                {
                    "index": 0,
                    "delta": {"type": "input_json_delta", "partial_json": '{"cmd": "step1"}'},
                },
            ),
            ("content_block_stop", {"index": 0}),
            (
                "content_block_start",
                {
                    "index": 1,
                    "content_block": {"type": "tool_use", "id": "tu_seq2", "name": "bash"},
                },
            ),
            (
                "content_block_delta",
                {
                    "index": 1,
                    "delta": {"type": "input_json_delta", "partial_json": '{"cmd": "step2"}'},
                },
            ),
            ("content_block_stop", {"index": 1}),
            (
                "message_delta",
                {"delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 8}},
            ),
            ("message_stop", {}),
        ]
    )
    final_turn = _anthropic_5m_sse(
        2, input_tokens=15, cache_read=185_000, cache_write_5m=200, text="both done"
    )

    gate1 = asyncio.Event()
    gate2 = asyncio.Event()
    started: list[str] = []
    wire = AnthropicInTurnWire(turn_scripts=[two_tool_turn, final_turn])
    # Real ``bash`` is ``concurrency="exclusive"`` so sequential calls empty
    # ``_in_turn_active_tools`` between step1 and step2.
    seq_bash = _gated_bash({"step1": gate1, "step2": gate2}, started=started).model_copy(
        update={"concurrency": "exclusive"}
    )
    session = Session(
        model=ANTHROPIC_SONNET_SPEC,
        stream_fn=wire,
        tools=[seq_bash],
        transcript=Transcript(tmp_path / "anchor-seq-e2e"),
        system_blocks_provider=_provider({"goal": "sequential tools"}),
    )
    try:
        turn_task = asyncio.create_task(session.prompt("run two sequential tools"))
        await wait_for(lambda: "step1" in started, timeout=3.0)
        assert "step2" not in started, "exclusive tools must execute sequentially"
        assert session._in_turn_keepalive_anchor_mono is not None
        # Simulate 9.5 s having elapsed since TurnStartEvent before step1 ends.
        session._in_turn_keepalive_anchor_mono -= 9.5
        gate1.set()
        await wait_for(lambda: "step2" in started, timeout=3.0)
        # Because the turn anchor survived the gap between step1 and step2,
        # the clamped 1.0 s delay fires a ping during step2 (far under 10.0 s!).
        await wait_for(lambda: len(wire.ping_bodies) >= 1, timeout=3.0)
        gate2.set()
        await turn_task
        await _drain(session)
        assert not wire.overlapped_turn_and_ping
        assert session._in_turn_keepalive_anchor_mono is None
        assert session._in_turn_keepalive_pings_sent == 0
    finally:
        gate1.set()
        gate2.set()
        await session.dispose()


@pytest.mark.asyncio
async def test_in_turn_keepalive_circuit_breaker_persists_across_sequential_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MINOR-1 regression: when Tool 1's keep-alive ping trips the cold-cache
    circuit-breaker (``read < inp * 0.5``), sequential Tool 2 in the same turn
    must NOT restart the keep-alive loop or fire a second cold-write ping."""
    import asyncio

    monkeypatch.setattr(Session, "_aida_is_hers", lambda self: False)
    monkeypatch.setattr(Session, "_in_turn_keepalive_interval_s", lambda self: 0.02)

    two_tool_turn = _sse(
        [
            (
                "message_start",
                {
                    "message": {
                        "id": "msg_cb_seq1",
                        "usage": {
                            "input_tokens": 12,
                            "cache_read_input_tokens": 180_000,
                            "cache_creation_input_tokens": 5_000,
                            "cache_creation": {
                                "ephemeral_5m_input_tokens": 5_000,
                                "ephemeral_1h_input_tokens": 0,
                            },
                        },
                    }
                },
            ),
            (
                "content_block_start",
                {
                    "index": 0,
                    "content_block": {"type": "tool_use", "id": "tu_cb1", "name": "bash"},
                },
            ),
            (
                "content_block_delta",
                {
                    "index": 0,
                    "delta": {"type": "input_json_delta", "partial_json": '{"cmd": "step1"}'},
                },
            ),
            ("content_block_stop", {"index": 0}),
            (
                "content_block_start",
                {
                    "index": 1,
                    "content_block": {"type": "tool_use", "id": "tu_cb2", "name": "bash"},
                },
            ),
            (
                "content_block_delta",
                {
                    "index": 1,
                    "delta": {"type": "input_json_delta", "partial_json": '{"cmd": "step2"}'},
                },
            ),
            ("content_block_stop", {"index": 1}),
            (
                "message_delta",
                {"delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 8}},
            ),
            ("message_stop", {}),
        ]
    )
    final_turn = _anthropic_5m_sse(
        2, input_tokens=15, cache_read=185_000, cache_write_5m=200, text="done"
    )
    cold_ping = _anthropic_5m_sse(
        99, input_tokens=3, cache_read=0, cache_write_5m=185_000, text="OK"
    )

    gate1 = asyncio.Event()
    gate2 = asyncio.Event()
    started: list[str] = []
    wire = AnthropicInTurnWire(
        turn_scripts=[two_tool_turn, final_turn],
        ping_scripts=[cold_ping, cold_ping],
    )
    seq_bash = _gated_bash({"step1": gate1, "step2": gate2}, started=started).model_copy(
        update={"concurrency": "exclusive"}
    )
    session = Session(
        model=ANTHROPIC_SONNET_SPEC,
        stream_fn=wire,
        tools=[seq_bash],
        transcript=Transcript(tmp_path / "cb-persist-seq"),
        system_blocks_provider=_provider({"goal": "circuit breaker across sequential tools"}),
    )
    try:
        turn_task = asyncio.create_task(session.prompt("run two tools after cold ping"))
        await wait_for(lambda: "step1" in started, timeout=3.0)
        # Wait for Tool 1's single cold ping to trip the circuit breaker and unwind.
        await wait_for(
            lambda: len(wire.ping_requests) == 1 and session._in_turn_keepalive_task is None,
            timeout=3.0,
        )
        gate1.set()
        await wait_for(lambda: "step2" in started, timeout=3.0)
        # Let multiple keep-alive intervals elapse during Tool 2: zero new pings!
        await asyncio.sleep(0.08)
        assert len(wire.ping_requests) == 1
        assert session._in_turn_keepalive_task is None
        gate2.set()
        await turn_task
        await _drain(session)
        assert session._in_turn_keepalive_pings_sent == 0
    finally:
        gate1.set()
        gate2.set()
        await session.dispose()
