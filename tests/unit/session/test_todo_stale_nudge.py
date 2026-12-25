"""Mid-turn todo freshness nudges: cadence gates, zero extra LLM calls, zero persistence.

Drives the REAL :class:`Session`, REAL :class:`AgentLoop`, and REAL ``todo`` tool
against a scripted provider for end-to-end behavior, plus focused unit gates on
``Session._mid_turn_todo_nudge`` so false-positive guards are pinned one by one.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.message_types import TODO_REMINDER_MESSAGE_TYPE
from local_operator.harness.types import (
    AbortSignal,
    AgentEndEvent,
    AgentTool,
    ChatRequest,
    CustomMessage,
    ModelSpec,
    StreamEndEvent,
    StreamEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolContext,
    ToolResult,
)
from local_operator.session.session import (
    _TODO_STALE_NUDGE_MAX_PER_TURN,
    _TODO_STALE_NUDGE_MIN_AGE_S,
    _TODO_STALE_NUDGE_MIN_WORK_CALLS,
    Session,
)
from local_operator.session.transcript import Transcript
from local_operator.tools import builtin
from local_operator.tools.registry import create_tools

MODEL = ModelSpec(provider="test", model_id="m", context_window=100_000)
SID = "todo-freshness-e2e"


@pytest.fixture(autouse=True)
def _clean_todo_store_and_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("LOP_TODO_STALE_NUDGE", raising=False)
    # Swap the module table itself so no test can touch another file's slots.
    monkeypatch.setattr(builtin, "TODO_STORE", {})
    yield


class ScriptStream:
    """Scripted provider replaying one entry per request with realistic stop reasons."""

    def __init__(self, turns: list[list[StreamEvent]]) -> None:
        self.turns = turns
        self.requests: list[ChatRequest] = []

    def __call__(self, request: ChatRequest, signal: AbortSignal | None):
        self.requests.append(request)
        index = len(self.requests) - 1
        events: list[StreamEvent] = (
            list(self.turns[index])
            if index < len(self.turns)
            else [StreamTextDelta(delta="unscripted")]
        )
        if not any(isinstance(e, StreamEndEvent) for e in events):
            has_tool = any(isinstance(e, StreamToolCallDelta) for e in events)
            events.append(StreamEndEvent(stop_reason="toolUse" if has_tool else "stop"))

        async def gen():
            for event in events:
                yield event

        return gen()


def _tool_step(call_id: str, name: str, payload: dict[str, Any]) -> list[StreamEvent]:
    return [
        StreamToolCallDelta(index=0, id=call_id, name=name),
        StreamToolCallDelta(index=0, argument_delta=json.dumps(payload)),
    ]


def _text_step(text: str) -> list[StreamEvent]:
    return [StreamTextDelta(delta=text)]


def _work_tool(
    counter: dict[str, int] | None = None,
    on_call: Callable[[], None] | None = None,
) -> AgentTool:
    async def execute(tool_call_id, args, signal, on_update, context):
        if counter is not None:
            counter["n"] += 1
        if on_call is not None:
            on_call()
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="work_step",
            content=[TextContent(text="worked")],
        )

    return AgentTool(
        name="work_step",
        label="WorkStep",
        description="Advance a unit of test work.",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
        approval_tier="read",
        execute=execute,
    )


def _make_session(
    tmp_path: Path,
    stream: ScriptStream,
    *,
    sid: str = SID,
    counter: dict[str, int] | None = None,
    on_work: Callable[[], None] | None = None,
) -> Session:
    context = ToolContext(cwd=str(tmp_path), session_id=sid, has_ui=False)
    todo_tools = create_tools(context, ["todo"])
    return Session(
        model=MODEL,
        stream_fn=stream,
        tools=[*todo_tools, _work_tool(counter, on_work)],
        transcript=Transcript(tmp_path / f"sess-{sid}"),
        session_id=sid,
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable"],
    )


def _install_virtual_clock(
    session: Session,
    monkeypatch: pytest.MonkeyPatch,
    *,
    advance_on_todo_s: float = 0.0,
) -> dict[str, float]:
    """Offset the clock `_mid_turn_todo_nudge` reads without patching `time.monotonic`.

    `time.monotonic()` itself drives asyncio timers, so instead each `todo` touch
    advances an offset added only to the nudge's `now`. Touch timestamps recorded by
    `_record_todo_freshness_tool_end` use real monotonic time just after `real_clock`,
    so `age_s` is `(offset - elapsed_real_s)`, slightly under `offset`.
    """
    state = {"offset": 0.0}
    real_clock = time.monotonic()
    orig_nudge = session._mid_turn_todo_nudge
    orig_record = session._record_todo_freshness_tool_end

    def nudge_with_offset() -> CustomMessage | None:
        return orig_nudge(now=real_clock + state["offset"])

    def record_with_offset(tool_name: str, *, is_error: bool) -> None:
        orig_record(tool_name, is_error=is_error)
        if tool_name == "todo" and not is_error:
            state["offset"] += advance_on_todo_s

    monkeypatch.setattr(session, "_mid_turn_todo_nudge", nudge_with_offset)
    monkeypatch.setattr(session, "_record_todo_freshness_tool_end", record_with_offset)
    return state


def _request_texts(stream: ScriptStream, index: int) -> list[str]:
    return [
        block.text
        for message in stream.requests[index].messages
        for block in message.content
        if isinstance(block, TextContent)
    ]


def _nudge_texts(stream: ScriptStream, index: int) -> list[str]:
    return [t for t in _request_texts(stream, index) if "Todo check:" in t]


def _seed_open_list(session_id: str, items: list[dict[str, Any]]) -> None:
    builtin.TODO_STORE[session_id] = [{"name": "Todos", "items": [dict(i) for i in items]}]


# ---------------------------------------------------------------------------
# End-to-end through real Session + AgentLoop + todo tool
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mid_turn_nudge_rides_next_request_without_extra_llm_calls_or_persistence(
    tmp_path, monkeypatch
) -> None:
    """Stale open todos ride an ALREADY-scheduled tool-loop request and stay ephemeral."""
    turns = [_tool_step("t-init", "todo", {"op": "init", "items": ["alpha", "beta", "gamma"]})]
    # 13 sequential work calls after the initial plan (indices 1..13).
    for i in range(13):
        turns.append(_tool_step(f"w-{i}", "work_step", {}))
    turns.append(_tool_step("t-done", "todo", {"op": "done", "items": ["alpha", "beta", "gamma"]}))
    turns.append(_text_step("All three items complete."))
    stream = ScriptStream(turns)
    session = _make_session(tmp_path, stream)
    _install_virtual_clock(session, monkeypatch, advance_on_todo_s=11 * 60)

    end_events: list[AgentEndEvent] = []
    session.subscribe(lambda ev: end_events.append(ev) if isinstance(ev, AgentEndEvent) else None)

    try:
        await session.prompt("do alpha beta gamma")
    finally:
        await session.dispose()

    # Exactly one request per scripted model turn — the nudge cost ZERO extra LLM
    # calls, and nothing open remained at yield so `_todo_continuation` never fired.
    assert len(stream.requests) == len(
        turns
    ), f"expected {len(turns)} requests, got {len(stream.requests)}"

    # After `turns[12]` (the 12th work call) finishes, request 13 is the first that
    # can carry the nudge. While the fingerprint still matches, the live reminder
    # stays in the tail on request 14 too, then expires once `todo done` (executed
    # after request 14) changes the list before request 15.
    fired_indices = [i for i in range(len(stream.requests)) if _nudge_texts(stream, i)]
    assert fired_indices == [13, 14], f"unexpected nudge placement: {fired_indices}"
    assert len(_nudge_texts(stream, 13)) == 1
    body = _nudge_texts(stream, 13)[0]
    assert "<system-reminder>" in body and "</system-reminder>" in body
    assert "3 open (3 pending, 0 blocked)" in body and "ignore this and continue" in body
    assert "alpha" not in body and "beta" not in body

    # Live context holds it, but `AgentEndEvent.messages`, transcript, and replay do not.
    assert any(
        isinstance(m, CustomMessage) and m.custom_type == TODO_REMINDER_MESSAGE_TYPE
        for m in session._context.messages
    )
    assert end_events, "expected an AgentEndEvent"
    assert all(
        not (isinstance(m, CustomMessage) and m.custom_type == TODO_REMINDER_MESSAGE_TYPE)
        for m in end_events[-1].messages
    )
    assert all("Todo check:" not in getattr(m, "text", "") for m in end_events[-1].messages)

    raw = session._transcript.path.read_text(encoding="utf-8")
    assert "Todo check:" not in raw
    assert '"todo_reminder"' not in raw
    replayed = session._transcript.build_llm_history()
    assert all(
        not (isinstance(m, CustomMessage) and m.custom_type == TODO_REMINDER_MESSAGE_TYPE)
        for m in replayed
    )
    assert all("Todo check:" not in getattr(m, "text", "") for m in replayed)


@pytest.mark.asyncio
async def test_mid_turn_nudge_reconciled_by_batching_todo_with_real_work(
    tmp_path, monkeypatch
) -> None:
    """When the model answers the nudge with `todo` + work in one batch, work continues next."""
    turns: list[list[StreamEvent]] = [
        _tool_step("init", "todo", {"op": "init", "items": ["ship", "docs"]})
    ]
    for i in range(12):
        turns.append(_tool_step(f"w{i}", "work_step", {}))
    # Request 13 sees the nudge; model batches `todo done` for ship + next work call.
    turns.append(
        [
            StreamToolCallDelta(index=0, id="done1", name="todo"),
            StreamToolCallDelta(
                index=0, argument_delta=json.dumps({"op": "done", "items": ["ship"]})
            ),
            StreamToolCallDelta(index=1, id="w12", name="work_step"),
            StreamToolCallDelta(index=1, argument_delta="{}"),
        ]
    )
    turns.append(_tool_step("done2", "todo", {"op": "done", "items": ["docs"]}))
    turns.append(_text_step("Shipped and documented."))
    stream = ScriptStream(turns)
    session = _make_session(tmp_path, stream)
    _install_virtual_clock(session, monkeypatch, advance_on_todo_s=11 * 60)

    try:
        await session.prompt("ship and document")
    finally:
        await session.dispose()

    assert len(stream.requests) == len(turns)
    assert _nudge_texts(stream, 12) == []
    assert len(_nudge_texts(stream, 13)) == 1
    # After batched `todo done ship` moved the fingerprint, the nudge expires on request 14.
    assert _nudge_texts(stream, 14) == []
    assert [i["text"] for i in builtin.open_todos(SID)] == []


@pytest.mark.asyncio
async def test_new_user_turn_resets_idle_clock_so_returning_after_hours_is_not_nudged_immediately(
    tmp_path, monkeypatch
) -> None:
    """Turn-start clock reset means turn 2 never inherits turn 1's age or work count."""
    turns = [
        # Turn 1 (requests 0, 1, 2): plan and complete everything.
        _tool_step("t1", "todo", {"op": "init", "items": ["one"]}),
        _tool_step("t2", "todo", {"op": "done", "items": ["one"]}),
        _text_step("Turn 1 complete."),
    ]
    # Turn 2 (requests 3..16): 14 work calls (> 12 work threshold) with NO `todo` call
    # and one open carry-over item. Only the turn-start touch-clock reset keeps the
    # 2-hour-old pre-turn touch from nudging once work reaches 12 calls. The final
    # `todo done` resolves carryover AFTER every boundary that could have nudged,
    # so the yield-boundary `_todo_continuation` guardrail stays out of the way.
    for i in range(14):
        turns.append(_tool_step(f"t2-w{i}", "work_step", {}))
    turns.append(_tool_step("t2-done", "todo", {"op": "done", "items": ["carryover"]}))
    turns.append(_text_step("Finishing new work."))

    turn2_touch_ages: list[float] = []
    in_turn2 = {"active": False}
    session_ref: dict[str, Session] = {}

    def on_work() -> None:
        if in_turn2["active"]:
            turn2_touch_ages.append(time.monotonic() - session_ref["s"]._todo_last_touch_monotonic)

    stream = ScriptStream(turns)
    session = _make_session(tmp_path, stream, on_work=on_work)
    session_ref["s"] = session

    try:
        await session.prompt("first task")
        assert len(stream.requests) == 3

        _seed_open_list(SID, [{"text": "carryover", "status": "pending"}])
        session._todo_last_touch_monotonic = time.monotonic() - 7200.0
        session._todo_work_since_touch = 40
        in_turn2["active"] = True

        await session.prompt("second task")
    finally:
        await session.dispose()

    assert len(stream.requests) == len(turns)
    assert all(_nudge_texts(stream, i) == [] for i in range(len(stream.requests)))
    assert len(turn2_touch_ages) == 14
    assert (
        max(turn2_touch_ages) < 60.0
    ), f"touch clock was not reset at turn 2 start: {max(turn2_touch_ages):.1f}s"
    assert session._todo_stale_nudges_this_turn == 0


# ---------------------------------------------------------------------------
# Unit gates on the staleness policy (false-positive avoidance)
# ---------------------------------------------------------------------------


def _prime_stale_open_session(tmp_path: Path, sid: str = "unit-fresh") -> Session:
    session = _make_session(tmp_path, ScriptStream([]), sid=sid)
    _seed_open_list(
        sid,
        [
            {"text": "task a", "status": "pending"},
            {"text": "task b", "status": "blocked", "reason": "external: CI"},
        ],
    )
    session._todo_last_touch_monotonic = time.monotonic() - 3600.0
    session._todo_work_since_touch = 30
    return session


@pytest.mark.asyncio
async def test_requires_both_min_age_and_min_work_calls(tmp_path) -> None:
    session = _prime_stale_open_session(tmp_path)
    try:
        now = time.monotonic()
        # Young list, plenty of work -> no nudge.
        session._todo_last_touch_monotonic = now - (_TODO_STALE_NUDGE_MIN_AGE_S - 5)
        session._todo_work_since_touch = 100
        assert session._mid_turn_todo_nudge(now=now) is None

        # Old list, too little work -> no nudge.
        session._todo_last_touch_monotonic = now - 3600.0
        session._todo_work_since_touch = _TODO_STALE_NUDGE_MIN_WORK_CALLS - 1
        assert session._mid_turn_todo_nudge(now=now) is None

        # Both crossed -> fires.
        session._todo_work_since_touch = _TODO_STALE_NUDGE_MIN_WORK_CALLS
        nudge = session._mid_turn_todo_nudge(now=now)
        assert nudge is not None
        assert nudge.custom_type == TODO_REMINDER_MESSAGE_TYPE
        assert nudge.attribution == "system"
        assert "2 open (1 pending, 1 blocked)" in nudge.details["text"]
        # Reasons/titles belong to `todo view`/panel; mid-turn nudge lists no item titles.
        assert "task a" not in nudge.details["text"]
        assert "task b" not in nudge.details["text"]
        assert nudge.details["fingerprint"]
        assert "blocks" not in nudge.details
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_passive_wait_jobs_and_bookkeeping_never_count_as_work(tmp_path) -> None:
    session = _prime_stale_open_session(tmp_path)
    try:
        session._todo_work_since_touch = 0
        for tool_name in ("wait", "sleep", "jobs", "no_reply", "todo"):
            session._record_todo_freshness_tool_end(tool_name, is_error=False)
        # `todo` above reset work to 0 and refreshed touch clock.
        assert session._todo_work_since_touch == 0
        assert session._mid_turn_todo_nudge() is None

        # Simulate 30 minutes of pure waiting (`wait` + `jobs` polling): still zero work calls.
        session._todo_last_touch_monotonic = time.monotonic() - 1800.0
        for _ in range(20):
            session._record_todo_freshness_tool_end("wait", is_error=False)
            session._record_todo_freshness_tool_end("jobs", is_error=False)
        assert session._todo_work_since_touch == 0
        assert session._mid_turn_todo_nudge() is None
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_failed_tool_calls_do_not_count_or_reset_and_view_resets(tmp_path) -> None:
    session = _prime_stale_open_session(tmp_path)
    try:
        touch_before = session._todo_last_touch_monotonic
        session._todo_work_since_touch = 5
        session._record_todo_freshness_tool_end("work_step", is_error=True)
        assert session._todo_work_since_touch == 5
        # A failed `todo` call (e.g. validation error) did NOT sync the list.
        session._record_todo_freshness_tool_end("todo", is_error=True)
        assert session._todo_last_touch_monotonic == touch_before
        assert session._todo_work_since_touch == 5

        # A successful `todo` call (`view` included) resets both clocks.
        session._record_todo_freshness_tool_end("todo", is_error=False)
        assert session._todo_last_touch_monotonic > touch_before
        assert session._todo_work_since_touch == 0
        assert session._mid_turn_todo_nudge() is None
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_cooldown_and_per_turn_cap(tmp_path) -> None:
    session = _prime_stale_open_session(tmp_path)
    try:
        # Fixed NEGATIVE synthetic clock (Linux container uptime is small, and
        # `time.monotonic() - 5000.0` lands below zero): the cooldown state
        # must never rely on the clock being positive.
        base = -5000.0
        session._todo_last_touch_monotonic = base - 700.0
        session._todo_work_since_touch = 20

        first = session._mid_turn_todo_nudge(now=base)
        assert first is not None
        # Immediately afterwards, even with fresh work calls, cooldown blocks a repeat.
        session._todo_last_touch_monotonic = base - 700.0
        session._todo_work_since_touch = 20
        assert session._mid_turn_todo_nudge(now=base + 120.0) is None

        # Past cooldown (16 min later) and work counter accumulated -> fires again.
        session._todo_work_since_touch = 20
        second = session._mid_turn_todo_nudge(now=base + 16 * 60.0)
        assert second is not None

        # Exhaust remaining per-turn budget via cooldown-spaced steps, re-arming
        # work and age before EVERY probe (firing resets `_todo_work_since_touch`).
        t = base + 32 * 60.0
        fired = 2
        for _ in range(_TODO_STALE_NUDGE_MAX_PER_TURN + 3):
            session._todo_work_since_touch = 20
            session._todo_last_touch_monotonic = t - 700.0
            if session._mid_turn_todo_nudge(now=t) is not None:
                fired += 1
            t += 20 * 60.0
        assert fired == _TODO_STALE_NUDGE_MAX_PER_TURN
        assert session._todo_stale_nudges_this_turn == _TODO_STALE_NUDGE_MAX_PER_TURN
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_never_fires_when_no_open_todos_or_tool_missing_or_killed(
    tmp_path, monkeypatch
) -> None:
    session = _prime_stale_open_session(tmp_path)
    try:
        # All resolved -> silent even with huge age/work.
        _seed_open_list(
            "unit-fresh",
            [{"text": "done1", "status": "done"}, {"text": "drop1", "status": "dropped"}],
        )
        session._todo_last_touch_monotonic = time.monotonic() - 7200.0
        session._todo_work_since_touch = 100
        assert session._mid_turn_todo_nudge() is None

        # Open items again, then env kill switch (every documented falsy value).
        _seed_open_list("unit-fresh", [{"text": "open1", "status": "pending"}])
        for falsy in ("0", "false", "no", "off", "OFF"):
            monkeypatch.setenv("LOP_TODO_STALE_NUDGE", falsy)
            assert session._mid_turn_todo_nudge() is None, falsy
        monkeypatch.delenv("LOP_TODO_STALE_NUDGE", raising=False)
        assert session._mid_turn_todo_nudge() is not None

        # Remove `todo` tool from the session's inventory -> never nag about a tool it lacks.
        session._context.tools = [t for t in session._context.tools if t.name != "todo"]
        assert session._mid_turn_todo_nudge() is None
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_suppressed_on_abort_guardrail_park_or_side_conversation(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = _prime_stale_open_session(tmp_path)
    try:
        for attr in (
            "_todo_terminal_guard_refused",
            "_todo_terminal_parked",
            "_deliberate_stop_noted",
            "_abort_requested",
        ):
            monkeypatch.setattr(session, attr, True)
            assert session._mid_turn_todo_nudge() is None, attr
            monkeypatch.setattr(session, attr, False)

        session._side_conversation = True
        assert session._mid_turn_todo_nudge() is None
        session._side_conversation = False

        session._signal = AbortSignal()
        session._signal.abort()
        assert session._mid_turn_todo_nudge() is None
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_mid_turn_nudge_does_not_perturb_yield_continuation_latches(tmp_path) -> None:
    session = _make_session(tmp_path, ScriptStream([]), sid="latch-check")
    try:
        _seed_open_list("latch-check", [{"text": "open", "status": "pending"}])
        session._todo_last_touch_monotonic = time.monotonic() - 1200.0
        session._todo_work_since_touch = 20
        before_offer = session._todo_offer_id
        before_proj = dict(session._todo_projections)
        before_seen = set(session._todo_pending_seen)
        before_presented = dict(session._todo_presented)
        before_accounted = session._todo_accounted_pending

        nudge = session._mid_turn_todo_nudge()
        assert nudge is not None
        assert session._todo_offer_id == before_offer
        assert session._todo_projections == before_proj
        assert session._todo_pending_seen == before_seen
        assert session._todo_presented == before_presented
        assert session._todo_accounted_pending == before_accounted
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_expiry_scan_keeps_nudge_only_while_fingerprint_matches(tmp_path) -> None:
    session = _make_session(tmp_path, ScriptStream([]), sid="exp-check")
    try:
        _seed_open_list(
            "exp-check",
            [{"text": "one", "status": "pending"}, {"text": "two", "status": "pending"}],
        )
        session._todo_last_touch_monotonic = time.monotonic() - 1200.0
        session._todo_work_since_touch = 20
        nudge = session._mid_turn_todo_nudge()
        assert nudge is not None

        kept = session._live_todo_reminders([nudge])
        assert kept == [nudge]
        rendered = session._render_history([nudge])
        assert len(rendered) == 1 and "Todo check:" in rendered[0].text

        # Any real list mutation (status change) expires it at render.
        builtin.TODO_STORE["exp-check"][0]["items"][0]["status"] = "done"
        assert session._live_todo_reminders([nudge]) == []
        assert session._render_history([nudge]) == []

        # Compaction render never carries live-only reminders, even when appended to context.
        session._context.messages.append(nudge)
        comp = session._render_for_compaction()
        assert all("Todo check:" not in m.text for m in comp)
    finally:
        await session.dispose()
