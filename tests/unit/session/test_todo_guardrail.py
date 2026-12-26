"""The todo continuation guardrail: the session half of it.

``tests/unit/harness/test_loop.py`` pins the loop's re-entry mechanism against a
fake callback. These pin the policy the session feeds it — WHEN a nudge fires,
when the no-progress latch swallows it, and that the renderer actually lets it
reach the model. The failure being guarded against is silent in both directions:
a reminder the allow-list drops re-enters the loop with nothing to react to, and
a reminder that fires on an unchanged list burns the loop's continuation budget
and ends the turn with a warning notice instead of an answer.
"""

from __future__ import annotations

import json

import pytest

from local_operator.compaction.api import CompactionSettings
from local_operator.harness.message_types import TODO_REMINDER_MESSAGE_TYPE
from local_operator.harness.types import (
    AbortSignal,
    AgentEndEvent,
    ChatRequest,
    CustomMessage,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    ToolContext,
)
from local_operator.session.session import (
    Session,
    _default_convert_to_llm,
    _todo_reminder_text,
)
from local_operator.session.transcript import Transcript
from local_operator.tools import builtin
from local_operator.tools.registry import create_tools

MODEL = ModelSpec(provider="test", model_id="m", context_window=100_000)

#: The store is module state on the tool, so every test here owns its own key.
SESSION_ID = "todo-guardrail"


class ScriptedStream:
    """Replays a per-call event script; records every request it received."""

    def __init__(self, turns: list[list[StreamEvent]]) -> None:
        self.turns = turns
        self.requests: list[ChatRequest] = []

    def __call__(self, request: ChatRequest, signal: AbortSignal | None):
        self.requests.append(request)
        # Past the script: answer with a bare stop so a guardrail that nudges
        # more than the test expects fails on the assertion, not an IndexError.
        turn = self.turns[len(self.requests) - 1] if len(self.requests) <= len(self.turns) else []

        async def gen():
            for event in turn:
                yield event
            if not turn:
                yield StreamEndEvent(stop_reason="stop")

        return gen()


def make_session(tmp_path, stream) -> Session:
    return Session(
        model=MODEL,
        stream_fn=stream,
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        session_id=SESSION_ID,
        system_blocks_provider=lambda: ["stable"],
    )


def prose_turns(count: int) -> list[list[StreamEvent]]:
    """``count`` turns that answer in prose and call no tool — the exact shape
    that used to end a turn with every todo still open."""
    return [
        [StreamTextDelta(delta=f"prose {index}"), StreamEndEvent(stop_reason="stop")]
        for index in range(count)
    ]


@pytest.fixture(autouse=True)
def clean_store():
    builtin.TODO_STORE.pop(SESSION_ID, None)
    yield
    builtin.TODO_STORE.pop(SESSION_ID, None)


def reminders(messages) -> list[CustomMessage]:
    return [
        message
        for message in messages
        if isinstance(message, CustomMessage) and message.custom_type == TODO_REMINDER_MESSAGE_TYPE
    ]


@pytest.mark.asyncio
async def test_pending_todo_reenters_the_turn_with_the_items(tmp_path) -> None:
    """A prose-only answer with work still open does not end the turn."""
    builtin.TODO_STORE[SESSION_ID] = [
        {"text": "add the columns", "status": "pending"},
        {"text": "backfill", "status": "done"},
    ]
    stream = ScriptedStream(prose_turns(2))
    session = make_session(tmp_path, stream)

    await session.prompt("also add these columns")

    assert len(stream.requests) == 2  # the loop re-entered
    injected = reminders(session._context.messages)
    assert len(injected) == 1
    # It reached the model verbatim, naming the open item and the honest exits.
    sent = stream.requests[1].messages[-1].text
    assert "add the columns" in sent
    assert "backfill" not in sent  # settled work is not re-asserted
    assert "<system-reminder>" in sent
    assert "todo block" in sent and "`ask` tool" in sent
    await session.dispose()


@pytest.mark.asyncio
async def test_unchanged_list_is_nudged_exactly_once(tmp_path) -> None:
    """The no-progress latch. A model that yields twice on a byte-identical
    list cannot proceed; nudging it again would spend the loop's continuation
    budget and delay the user's answer by up to eight model calls."""
    builtin.TODO_STORE[SESSION_ID] = [{"text": "decide the domain", "status": "pending"}]
    stream = ScriptedStream(prose_turns(4))
    session = make_session(tmp_path, stream)

    await session.prompt("go")

    assert len(stream.requests) == 2  # one nudge, then the turn ends
    assert len(reminders(session._context.messages)) == 1
    assert session._todo_pending_seen == {(("Todos", "decide the domain", 1),)}
    await session.dispose()


@pytest.mark.asyncio
async def test_phased_unchanged_list_is_nudged_exactly_once(tmp_path) -> None:
    """A phased projection must reach the provider once, then stop."""
    builtin.TODO_STORE[SESSION_ID] = [
        {"name": "Foundation", "items": [{"text": "decide the domain", "status": "pending"}]},
        {"name": "Verification", "items": [{"text": "run the gate", "status": "pending"}]},
    ]
    stream = ScriptedStream(prose_turns(4))
    session = make_session(tmp_path, stream)

    await session.prompt("go")

    assert len(stream.requests) == 2, "one nudge, then the turn ends — not re-nudged every yield"
    assert len(reminders(session._context.messages)) == 1
    assert session._todo_pending_seen == {
        (("Foundation", "decide the domain", 1), ("Verification", "run the gate", 1))
    }
    sent = stream.requests[1].messages[-1].text
    assert "decide the domain" in sent and "<system-reminder>" in sent
    await session.dispose()


@pytest.mark.asyncio
async def test_todo_start_keeps_work_open_without_rearming_the_latch(tmp_path) -> None:
    # Legacy flat input, fresh activity both before and after the reminder.
    builtin.restore_todos(SESSION_ID, [{"text": t, "status": "pending"} for t in ("api", "ui")])
    stream = ScriptedStream(
        [
            _tool_events("c1", "todo", {"op": "start", "items": ["api", "ui"]}),
            _prose_events("In progress."),
            _tool_events("c2", "todo", {"op": "start", "items": ["ui"]}),
            _prose_events("Focusing on UI."),
        ]
    )
    ctx = ToolContext(cwd=str(tmp_path), session_id=SESSION_ID)
    session = Session(
        model=MODEL,
        stream_fn=stream,
        tools=create_tools(ctx, ["todo"]),
        transcript=Transcript(tmp_path / "sess"),
        session_id=SESSION_ID,
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        await session.prompt("work on both")
        assert len(stream.requests) == 4  # one reminder, not zero or two
        assert len(reminders(session._context.messages)) == 1
        assert session._todo_pending_seen == {(("Todos", "api", 1), ("Todos", "ui", 1))}
        wire = json.loads(session.frontend_state.model_dump_json(exclude_none=True))["todos"]
        assert wire == builtin.todo_snapshot(SESSION_ID)
        assert wire[0]["items"] == [
            {"text": "api", "status": "pending"},
            {"text": "ui", "status": "pending", "active": True},
        ]
        assert wire[0]["items"][1]["active"] is True  # JSON boolean, not 1 or "true"
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_progress_earns_another_nudge(tmp_path) -> None:
    """Movement re-arms the guardrail: the latch is about a STUCK model, not a
    cap on how many times a working one may be reminded."""
    builtin.TODO_STORE[SESSION_ID] = [
        {"text": "one", "status": "pending"},
        {"text": "two", "status": "pending"},
    ]
    stream = ScriptedStream(prose_turns(3))
    session = make_session(tmp_path, stream)

    def make_progress(request: ChatRequest, signal: AbortSignal | None):
        # A provider can only make progress *after* it receives the request.
        # Changing the list before render would trim the offer instead.
        if stream.requests:
            for item in builtin.TODO_STORE[SESSION_ID]:
                if item["status"] == "pending":
                    item["status"] = "done"
                    break
        return stream(request, signal)

    session._stream_fn = make_progress
    await session.prompt("go")

    # Nudge, item closed, nudge again, item closed, list empty -> turn ends.
    assert len(stream.requests) == 3
    assert len(reminders(session._context.messages)) == 2
    await session.dispose()


@pytest.mark.asyncio
async def test_a_fresh_user_turn_rearms_the_latch(tmp_path) -> None:
    """The user's next message may well be the answer the list was waiting on,
    so the latch must not carry across turns."""
    builtin.TODO_STORE[SESSION_ID] = [{"text": "decide the domain", "status": "pending"}]
    stream = ScriptedStream(prose_turns(6))
    session = make_session(tmp_path, stream)

    await session.prompt("go")
    assert session._todo_pending_seen
    await session.prompt("use example.com")

    # Two requests per turn: the prose answer plus one nudge each.
    assert len(stream.requests) == 4
    assert len(reminders(session._context.messages)) == 2
    await session.dispose()


@pytest.mark.asyncio
async def test_blocked_only_list_fires_a_reconciliation_nudge(tmp_path) -> None:
    """Blocked is no longer a list the guardrail ignores. The honest stop still
    ends the turn, but the model must account for what it parked first — this is
    the ~14-hours-on-six-blocked-items case. Exactly ONE pass: the byte-identical
    re-yield after the accounting is released, so the block is reconciled, never
    forbidden."""
    builtin.TODO_STORE[SESSION_ID] = [
        {"text": "pick a domain", "status": "blocked", "reason": "needs the user's call"},
        {"text": "old plan", "status": "dropped"},
        {"text": "schema", "status": "done"},
    ]
    stream = ScriptedStream(prose_turns(4))
    session = make_session(tmp_path, stream)

    await session.prompt("go")

    assert len(stream.requests) == 2  # one accounting pass, then released
    assert len(reminders(session._context.messages)) == 1
    # It reached the model on the continuation request, naming the parked item,
    # the condition it is parked on, and the reconciliation it owes.
    sent = stream.requests[1].messages[-1].text
    assert "pick a domain" in sent
    assert "needs the user's call" in sent  # the reason IS the condition to re-check
    assert "account for each blocked item" in sent
    # Settled work is still not re-asserted, and the pending paragraph stays out
    # of a list with nothing pending: it is an instruction about work that is not
    # there, and the model would have to reconcile it against its own list.
    assert "old plan" not in sent and "schema" not in sent
    assert "Do not end the turn while pending items remain" not in sent
    await session.dispose()


@pytest.mark.asyncio
async def test_a_parked_blocked_list_is_reconciled_once_across_turns(tmp_path) -> None:
    """REPLACES the old 2-prompts/4-requests contract (the over-fire repro).
    That contract re-armed the blocked latch on every fresh user turn, so an
    unchanged parked set was re-asserted on every turn — every peer wake, every
    quiet end. Measured across two operator sessions, both with ZERO pending and
    5-6 parked items: ~97 of ~116 quiet-end attempts were overridden by
    continued model output. The blocked group is now reconciled ONCE per
    identity change, ACROSS turns: turn 1 fires, turn 2 adds nothing — 3
    requests / 1 reminder, against the old 4 / 2."""
    builtin.TODO_STORE[SESSION_ID] = [
        {"text": "pick a domain", "status": "blocked", "reason": "needs the user's call"}
    ]
    stream = ScriptedStream(prose_turns(6))
    session = make_session(tmp_path, stream)

    await session.prompt("go")
    # The terminal ledger records the checked reason with the item's identity.
    assert session._todo_accounted == {
        ("Todos", "pick a domain", 1): ("needs the user's call", None, False)
    }
    await session.prompt("use example.com")

    # One reconciliation in turn 1; the fresh turn is NOT re-armed for a set whose
    # identity did not change (pending keeps the per-turn re-arm; blocked does not).
    assert len(stream.requests) == 3
    assert len(reminders(session._context.messages)) == 1
    await session.dispose()


@pytest.mark.asyncio
async def test_a_new_blocked_item_earns_exactly_one_more_reconciliation(tmp_path) -> None:
    """A new blocked item is a new IDENTITY, not churn. The parked set was
    accounted, but parking more work changes what the reminder must ask the
    model to reconcile — exactly one more nudge, then quiet again."""
    builtin.TODO_STORE[SESSION_ID] = [
        {"text": "pick a domain", "status": "blocked", "reason": "needs the user's call"}
    ]
    stream = ScriptedStream(prose_turns(2))
    session = make_session(tmp_path, stream)
    await session.prompt("go")  # the set is accounted for in prose
    assert await session._todo_continuation() == []

    builtin.TODO_STORE[SESSION_ID].append(
        {"text": "reserve the name", "status": "blocked", "reason": "waiting on the registrar"}
    )

    nudges = await session._todo_continuation()
    assert len(nudges) == 1, "a new parked item earns one more reconciliation"
    nudge = nudges[0]
    assert isinstance(nudge, CustomMessage)
    assert "reserve the name" in nudge.details["text"]
    assert "account for each blocked item" in nudge.details["text"]
    assert (
        await session._todo_continuation()
    ), "an offer without dispatch does not consume the check"
    await session.dispose()


@pytest.mark.asyncio
async def test_an_unblocked_or_resolved_change_earns_one_reconciliation(tmp_path) -> None:
    """The exit that matters most: the condition cleared, so a parked item
    leaves the blocked group. The status change IS an identity change, so the
    model owes exactly one pass saying where the moved item now stands — its
    pending row appears, and the parked set is re-stated alongside it only
    because the identity moved. Then quiet again."""
    builtin.TODO_STORE[SESSION_ID] = [
        {"text": "pick a domain", "status": "blocked", "reason": "needs the user's call"},
        {"text": "reserve the name", "status": "blocked", "reason": "waiting on the registrar"},
    ]
    stream = ScriptedStream(prose_turns(2))
    session = make_session(tmp_path, stream)
    await session.prompt("go")  # the two-item set is accounted
    assert await session._todo_continuation() == []

    # The user's call arrives: one parked item unblocks and is work again.
    builtin.TODO_STORE[SESSION_ID][0]["status"] = "pending"
    builtin.TODO_STORE[SESSION_ID][0].pop("reason", None)

    nudges = await session._todo_continuation()
    assert len(nudges) == 1
    nudge = nudges[0]
    assert isinstance(nudge, CustomMessage)
    assert "pick a domain" in nudge.details["text"]  # unblocked: open work again
    assert "reserve the name" not in nudge.details["text"]  # unrelated, already checked
    assert "Do not end the turn while pending items remain" in nudge.details["text"]
    assert (
        await session._todo_continuation()
    ), "an offer without dispatch does not consume the check"
    await session.dispose()


@pytest.mark.asyncio
async def test_no_todos_at_all_does_not_fire(tmp_path) -> None:
    stream = ScriptedStream(prose_turns(1))
    session = make_session(tmp_path, stream)

    await session.prompt("go")

    assert len(stream.requests) == 1
    assert reminders(session._context.messages) == []
    await session.dispose()


@pytest.mark.asyncio
async def test_reminder_leaves_no_trace_in_the_transcript(tmp_path) -> None:
    """The nudge is model-visible and user-invisible: nothing persists it, so a
    resume never replays a stale claim about a list that has moved on."""
    builtin.TODO_STORE[SESSION_ID] = [{"text": "ship it", "status": "pending"}]
    stream = ScriptedStream(prose_turns(2))
    session = make_session(tmp_path, stream)
    events: list[object] = []
    session.subscribe(events.append)

    await session.prompt("go")

    entries = session._transcript.entries()
    assert not any(
        TODO_REMINDER_MESSAGE_TYPE in repr(entry) for entry in entries
    ), "the reminder must never be persisted"
    # Every event shape this session emits is checked by repr, not by one known
    # attribute: a nudge leaking through any field is the failure, not just a
    # nudge leaking through `text`.
    assert not any(
        "<system-reminder>" in repr(event) for event in events
    ), "the reminder must never reach the event stream"
    await session.dispose()


# --- the renderer -----------------------------------------------------------


def _reminder(text: str, fingerprint=None) -> CustomMessage:
    details: dict[str, object] = {"text": text}
    if fingerprint is not None:
        details["fingerprint"] = fingerprint
    return CustomMessage(
        custom_type=TODO_REMINDER_MESSAGE_TYPE,
        attribution="system",
        details=details,
    )


def test_renderer_passes_the_reminder_through() -> None:
    """``_default_convert_to_llm`` is an ALLOW-LIST: an unlisted custom type is
    dropped as bookkeeping, which would leave the loop re-entering with nothing
    for the model to react to."""
    reminder = _reminder("still open: ship it")

    rendered = _default_convert_to_llm([Message.user("go"), reminder])

    assert [message.role for message in rendered] == ["user", "user"]
    assert rendered[-1].text == "still open: ship it"
    assert rendered[-1].id == reminder.id  # entry id preserved, like every branch


def test_renderer_keeps_only_the_newest_reminder() -> None:
    """An older reminder asserts a list that has since changed — replaying it
    would feed the model a claim that is now false."""
    old = _reminder("open: a, b")
    new = _reminder("open: b")

    rendered = _default_convert_to_llm([Message.user("go"), old, Message.assistant("working"), new])

    assert [message.text for message in rendered] == ["go", "working", "open: b"]


def test_render_skips_both_reminder_expiry_scans_when_no_reminder_exists(
    tmp_path, monkeypatch
) -> None:
    """A plain history must not enter either whole-history expiry scan."""
    session = make_session(tmp_path, ScriptedStream([]))
    calls: list[str] = []
    monkeypatch.setattr(
        session,
        "_live_todo_reminders",
        lambda messages, **kwargs: calls.append("todo") or messages,
    )
    monkeypatch.setattr(
        session,
        "_live_project_reminders",
        lambda messages, **kwargs: calls.append("project") or messages,
    )

    rendered = session._render_history([Message.user("go"), Message.assistant("ok")])

    assert [message.text for message in rendered] == ["go", "ok"]
    assert calls == []


def test_render_still_runs_both_reminder_expiry_stages_when_one_exists(
    tmp_path, monkeypatch
) -> None:
    """The single candidate check must not skip expiry when either type exists."""
    session = make_session(tmp_path, ScriptedStream([]))
    calls: list[str] = []
    monkeypatch.setattr(
        session,
        "_live_todo_reminders",
        lambda messages, **kwargs: calls.append("todo") or messages,
    )
    monkeypatch.setattr(
        session,
        "_live_project_reminders",
        lambda messages, **kwargs: calls.append("project") or messages,
    )

    rendered = session._render_history([Message.user("go"), _reminder("open: ship it")])

    assert rendered[-1].text == "open: ship it"
    assert calls == ["todo", "project"]


@pytest.mark.asyncio
async def test_reminder_expires_when_the_list_moves(tmp_path) -> None:
    """A reminder is a point-in-time assertion, and the ONE reminder case is the
    one that bites: it stays in the live message list after the model resolves
    the work, and every later request would keep insisting the finished item is
    still open."""
    builtin.TODO_STORE[SESSION_ID] = [{"text": "ship it", "status": "pending"}]
    stream = ScriptedStream(prose_turns(2))
    session = make_session(tmp_path, stream)
    await session.prompt("go")
    assert len(reminders(session._context.messages)) == 1
    # While the list stands still the assertion is still true, so it is still sent.
    # A delivered nudge should not be replayed even if the list is unchanged.
    still_sent = session._render_history(session._context.messages)
    assert not any("<system-reminder>" in message.text for message in still_sent)

    builtin.TODO_STORE[SESSION_ID][0]["status"] = "done"

    rendered = session._render_history(session._context.messages)
    assert not any("<system-reminder>" in message.text for message in rendered)
    # Expiry is a RENDER decision: the live list is never rewritten behind the
    # loop's back, so the guardrail's own latch still reads what it wrote.
    assert len(reminders(session._context.messages)) == 1
    await session.dispose()


@pytest.mark.asyncio
async def test_a_reason_only_rewrite_expires_the_assertion_without_a_new_nudge(
    tmp_path,
) -> None:
    """Two halves. The reason is rendered, so a re-``block`` that corrects the
    condition must still EXPIRE the stale assertion — a reason-blind latch kept
    it alive forever, the round-1 finding. But the reason is NOT the blocked
    group's identity: the rewrite is the model's own recheck bookkeeping, so it
    must not re-fire a reconciliation — the old full-fingerprint movement check
    nudged again here, and that churn is one of the two legs of the over-fire."""
    builtin.TODO_STORE[SESSION_ID] = [
        {"text": "deploy", "status": "blocked", "reason": "waiting on legal"}
    ]
    stream = ScriptedStream(prose_turns(2))
    session = make_session(tmp_path, stream)
    await session.prompt("go")
    assert len(reminders(session._context.messages)) == 1
    # The latch holds while nothing moves — the one-accounting-pass bound.
    assert await session._todo_continuation() == []

    # Status and text unchanged: only the condition the reminder renders moved.
    builtin.TODO_STORE[SESSION_ID][0]["reason"] = "legal cleared it; waiting on finance"

    rendered = session._render_history(session._context.messages)
    expired = not any("<system-reminder>" in message.text for message in rendered)
    assert expired, "the stale reminder asserts the old condition and must expire"
    # A reason-only rewrite is bookkeeping, not a new ask: nothing re-fires.
    assert await session._todo_continuation() == []
    await session.dispose()


@pytest.mark.asyncio
async def test_reason_churn_does_not_re_fire_the_blocked_reconciliation(tmp_path) -> None:
    """The identity-vs-churn discriminator. Status and text stand still and only
    the reason is rewritten — the model updating its own recheck notes. The FULL
    fingerprint (reason included) moved, so the rendered assertion expires; the
    blocked IDENTITY did not, so no reconciliation re-fires where the old
    per-turn re-arm treated the rewrite as movement and nudged again."""
    builtin.TODO_STORE[SESSION_ID] = [
        {"text": "deploy", "status": "blocked", "reason": "waiting on legal"}
    ]
    stream = ScriptedStream(prose_turns(2))
    session = make_session(tmp_path, stream)
    await session.prompt("go")
    assert len(reminders(session._context.messages)) == 1

    builtin.TODO_STORE[SESSION_ID][0]["reason"] = "legal cleared it; waiting on finance"

    assert (
        await session._todo_continuation() == []
    ), "a reason-only rewrite is bookkeeping, not a new ask"
    rendered = session._render_history(session._context.messages)
    assert not any(
        "<system-reminder>" in message.text for message in rendered
    ), "the stale assertion still expires against the full fingerprint"
    await session.dispose()


@pytest.mark.asyncio
async def test_a_re_parked_set_earns_a_new_reconciliation(tmp_path) -> None:
    """A status cycle can't buy a second dispatch in the same logical turn.

    The next turn must still recheck the materially different condition.
    """
    builtin.TODO_STORE[SESSION_ID] = [
        {"text": "deploy", "status": "blocked", "reason": "waiting on legal"}
    ]
    stream = ScriptedStream(prose_turns(4))
    session = make_session(tmp_path, stream)
    await session.prompt("go")  # the initial park earns its single pass
    assert len(reminders(session._context.messages)) == 1
    assert await session._todo_continuation() == []

    # Resolve it to EMPTY: nothing to ask about, but the ledger must move.
    builtin.TODO_STORE[SESSION_ID][0]["status"] = "done"
    builtin.TODO_STORE[SESSION_ID][0].pop("reason", None)
    assert await session._todo_continuation() == []
    assert not session._todo_accounted

    builtin.TODO_STORE[SESSION_ID][0]["status"] = "blocked"
    builtin.TODO_STORE[SESSION_ID][0]["reason"] = "legal review reopened it"
    assert await session._todo_continuation() == []
    await session.prompt("check the new condition")
    assert len(stream.requests) == 4
    assert "legal review reopened it" in stream.requests[3].messages[-1].text
    await session.dispose()


@pytest.mark.asyncio
async def test_unstamped_reminder_expires(tmp_path) -> None:
    """No stamp means the claim cannot be checked, and an unverifiable nudge is
    worth less than one turn without it."""
    builtin.TODO_STORE[SESSION_ID] = [{"text": "ship it", "status": "pending"}]
    stream = ScriptedStream(prose_turns(1))
    session = make_session(tmp_path, stream)

    kept = session._live_todo_reminders(
        [Message.user("go"), _reminder("stamped", (("Todos", "ship it", "pending", ""),))]
    )
    dropped = session._live_todo_reminders([Message.user("go"), _reminder("no stamp")])

    assert len(kept) == 2
    assert len(dropped) == 1
    await session.dispose()


def test_phased_open_todos_flattens_pending_and_excludes_blocked() -> None:
    """``open_todos`` is the PENDING projection across all phases — blocked stays
    out of it (the guardrail draws it separately through ``blocked_todos``, which
    is what keeps the two obligations apart). Both flatten the same phased store
    in phase-then-item order."""
    builtin.TODO_STORE[SESSION_ID] = [
        {
            "name": "A",
            "items": [
                {"text": "one", "status": "pending"},
                {"text": "settled", "status": "done"},
            ],
        },
        {
            "name": "B",
            "items": [
                {"text": "two", "status": "pending"},
                {"text": "held", "status": "blocked", "reason": "waiting"},
            ],
        },
    ]

    assert [item["text"] for item in builtin.open_todos(SESSION_ID)] == ["one", "two"]
    assert [item["text"] for item in builtin.blocked_todos(SESSION_ID)] == ["held"]


# --- the reminder text ------------------------------------------------------


def test_reminder_text_states_each_group_only_when_present() -> None:
    """One text, two groups. Pending rows carry their paragraph; blocked rows
    carry their reason and the reconciliation paragraph. A group with no items
    contributes no paragraph, because an instruction about work that is not on
    the list is noise the model has to reconcile away."""
    pending = [{"text": "add the columns", "status": "pending"}]
    blocked = [{"text": "pick a domain", "status": "blocked", "reason": "needs the user's call"}]

    mixed = _todo_reminder_text(pending, blocked)
    assert mixed.startswith("<system-reminder>") and mixed.endswith("</system-reminder>")
    assert "- add the columns" in mixed
    assert "- pick a domain — blocked: needs the user's call" in mixed
    assert "Do not end the turn while pending items remain" in mixed
    assert "Before you finish, account for each blocked item" in mixed

    pending_only = _todo_reminder_text(pending, [])
    assert "Before you finish, account for each blocked item" not in pending_only
    # The exits the tool actually offers, and the ask clause, stay named.
    assert "`todo block`" in pending_only and "`ask` tool" in pending_only

    blocked_only = _todo_reminder_text([], blocked)
    assert "Do not end the turn while pending items remain" not in blocked_only
    assert "- pick a domain — blocked: needs the user's call" in blocked_only

    # A blocked row with no reason (a hand-edited or pre-``reason`` store) keeps
    # the state and drops the empty tail — the panel's own ``— blocked`` form.
    bare = _todo_reminder_text([], [{"text": "x", "status": "blocked"}])
    assert bare.count("— blocked") == 1
    assert "— blocked:" not in bare


def test_stamped_fingerprint_round_trips_a_four_tuple() -> None:
    """A reminder's stamped fingerprint survives the JSON list round trip and
    compares equal to the live 4-tuple, so an unchanged phased list keeps its
    reminder instead of expiring it (the §5.3 failure mode)."""
    from local_operator.session.session import _stamped_todo_fingerprint

    # JSON turns the nested tuples into lists; the normaliser must still yield a
    # 4-tuple that equals what todo_fingerprint emits.
    details = {"fingerprint": [["Foundation", "decide", "blocked", "needs the user"]]}
    assert _stamped_todo_fingerprint(details) == (
        ("Foundation", "decide", "blocked", "needs the user"),
    )


# --- Pillar 2: Gemini 4+ wire-immutable dispatched todo reminders -----------


GEMINI_4_MODEL = ModelSpec(
    provider="google-vertex",
    model_id="gemini-4-neon",
    context_window=1_000_000,
    reasoning_efforts=("low", "medium", "high", "xhigh"),
    reasoning_effort="xhigh",
)


def _tool_events(call_id: str, name: str, payload: dict[str, object]) -> list[StreamEvent]:
    return [
        StreamToolCallDelta(index=0, id=call_id, name=name),
        StreamToolCallDelta(index=0, argument_delta=json.dumps(payload)),
    ]


def _prose_events(text: str) -> list[StreamEvent]:
    return [StreamTextDelta(delta=text), StreamEndEvent(stop_reason="stop")]


def _reminder_pairs(messages: list[Message]) -> list[tuple[str, str]]:
    return [
        (msg.id, msg.text)
        for msg in messages
        if msg.role == "user" and "<system-reminder>" in msg.text
    ]


@pytest.mark.asyncio
async def test_gemini_4_dispatched_todo_reminders_stay_wire_immutable_across_lifecycle(
    tmp_path,
) -> None:
    """Dispatched todo reminders on Gemini 4+ remain byte-identical across
    ``mark_dispatch`` clearing ``_todo_offer_id``, ``todo(op=done/block)``,
    second nudges, ``no_reply``, and ``_wire_legal_snapshot``."""
    builtin.TODO_STORE[SESSION_ID] = [
        {"text": "step A", "status": "pending"},
        {"text": "step B", "status": "pending"},
    ]
    stream = ScriptedStream(
        [
            # Turn 1, Call 0: prose -> triggers reminder R1 (step A, step B)
            _prose_events("Working on it."),
            # Turn 1, Call 1: sees R1; marks step A done
            _tool_events("c1", "todo", {"op": "done", "items": ["step A"]}),
            # Turn 1, Call 2: sees R1 still pinned; prose -> triggers reminder R2 (step B)
            _prose_events("Finished step A."),
            # Turn 1, Call 3: sees BOTH R1 and R2; blocks step B
            _tool_events(
                "c2",
                "todo",
                {"op": "block", "items": ["step B"], "reason": "waiting on operator"},
            ),
            # Turn 1, Call 4: sees BOTH R1 and R2 still pinned; yields prose -> R3
            _prose_events("Step B is blocked."),
            # Turn 1, Call 5: sees R1, R2, R3; accounts for blocked step B
            _prose_events("Accounted for blocked step B; waiting on operator."),
            # Turn 2 (peer wake), Call 6: calls no_reply cleanly
            _tool_events("c3", "no_reply", {}),
        ]
    )
    ctx = ToolContext(cwd=str(tmp_path), session_id=SESSION_ID)
    tools = create_tools(ctx, ["todo", "no_reply"])
    session = Session(
        model=GEMINI_4_MODEL,
        stream_fn=stream,
        tools=tools,
        transcript=Transcript(tmp_path / "sess"),
        session_id=SESSION_ID,
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable"],
    )
    session.set_tool_deferral(pins={"no_reply"})

    await session.prompt("finish both steps")

    assert len(stream.requests) == 6
    # Call 1 receives R1.
    r1_list = _reminder_pairs(stream.requests[1].messages)
    assert len(r1_list) == 1
    r1 = r1_list[0]
    assert "step A" in r1[1] and "step B" in r1[1]

    # Call 2 (after mark_dispatch cleared _todo_offer_id AND todo op=done) keeps R1 byte-identical!
    assert _reminder_pairs(stream.requests[2].messages) == [r1]

    # Call 3 (second reminder R2 added) keeps R1 AND adds R2 (no eviction).
    r1_r2 = _reminder_pairs(stream.requests[3].messages)
    assert len(r1_r2) == 2
    assert r1_r2[0] == r1
    r2 = r1_r2[1]
    assert "step B" in r2[1] and "step A" not in r2[1]

    # Call 4 (after todo op=block) keeps BOTH R1 and R2 byte-identical.
    assert _reminder_pairs(stream.requests[4].messages) == [r1, r2]

    # Call 5 (reconciliation reminder R3) keeps R1, R2, and R3.
    r1_r2_r3 = _reminder_pairs(stream.requests[5].messages)
    assert len(r1_r2_r3) == 3
    assert r1_r2_r3[:2] == [r1, r2]
    r3 = r1_r2_r3[2]

    # Turn 2: real peer wake settled via no_reply -> all 3 dispatched reminders stay pinned!
    ends: list[AgentEndEvent] = []
    session.subscribe(lambda ev: ends.append(ev) if isinstance(ev, AgentEndEvent) else None)
    await session.receive_peer_message(
        "Synthetic peer check-in.",
        wake=True,
        sender={"pid": 700042, "conversation_name": "synthetic"},
    )
    import asyncio

    async with asyncio.timeout(5):
        while not ends or session._turn_lock.locked():
            await asyncio.sleep(0.005)
    assert ends[-1].quiet_accepted is True
    assert len(stream.requests) == 7
    assert _reminder_pairs(stream.requests[6].messages) == [r1, r2, r3]

    # Even after no_reply settles the turn (and even when _todo_retry_forbidden()
    # is True), read-only wire renders and _wire_legal_snapshot keep all three
    # dispatched reminders byte-identical.
    session._todo_terminal_parked = True
    assert session._todo_retry_forbidden() is True
    snapshot_rendered = session._render_history(session._wire_legal_snapshot(), read_only=True)
    assert _reminder_pairs(snapshot_rendered) == [r1, r2, r3]
    # Prefix through the last dispatched call matches byte-for-byte.
    dispatched_len = len(stream.requests[6].messages)
    assert [(m.id, m.role, m.text) for m in snapshot_rendered[:dispatched_len]] == [
        (m.id, m.role, m.text) for m in stream.requests[6].messages
    ]

    # Transcript never leaks <system-reminder>.
    raw_transcript = (tmp_path / "sess" / "transcript.jsonl").read_text()
    assert "<system-reminder>" not in raw_transcript
    assert TODO_REMINDER_MESSAGE_TYPE not in raw_transcript
    await session.dispose()


@pytest.mark.asyncio
async def test_gemini_4_trimmed_todo_reminder_pins_exact_dispatched_wire_payload(
    tmp_path,
) -> None:
    """When an offered todo reminder is trimmed BEFORE dispatch, pinning records
    the exact trimmed ``(wire_id, wire_text)`` rather than the untrimmed original."""
    builtin.TODO_STORE[SESSION_ID] = [
        {"text": "item A", "status": "pending"},
        {"text": "item B", "status": "pending"},
    ]
    ctx = ToolContext(cwd=str(tmp_path), session_id=SESSION_ID)
    tools = create_tools(ctx, ["todo"])

    stream = ScriptedStream(
        [
            _prose_events("First yield."),
            _tool_events("c1", "todo", {"op": "done", "items": ["item A"]}),
            _prose_events("All done."),
        ]
    )
    session = Session(
        model=GEMINI_4_MODEL,
        stream_fn=stream,
        tools=tools,
        transcript=Transcript(tmp_path / "sess"),
        session_id=SESSION_ID,
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable"],
    )

    # Intercept _todo_continuation so item B settles BEFORE Call 1 renders,
    # forcing _live_todo_reminders to emit a trimmed synthetic reminder.
    orig_cont = session._todo_continuation

    async def _offer_then_settle_b():
        offered = await orig_cont()
        if offered:
            builtin.TODO_STORE[SESSION_ID][1]["status"] = "done"
        return offered

    session._todo_continuation = _offer_then_settle_b  # type: ignore[method-assign]

    await session.prompt("work")

    assert len(stream.requests) == 3
    call1_reminders = _reminder_pairs(stream.requests[1].messages)
    assert len(call1_reminders) == 1
    trimmed_id, trimmed_text = call1_reminders[0]
    assert "item A" in trimmed_text and "item B" not in trimmed_text
    # The live CustomMessage in _context.messages kept its original id and was NOT mutated.
    live_rem = reminders(session._context.messages)[0]
    assert live_rem.id != trimmed_id
    assert "item B" in live_rem.details["text"]
    assert "wire_pinned" not in live_rem.details

    # Call 2 (after item A was marked done) still sends the exact trimmed (wire_id, wire_text).
    assert _reminder_pairs(stream.requests[2].messages) == [(trimmed_id, trimmed_text)]
    await session.dispose()


@pytest.mark.asyncio
async def test_gemini_4_unsent_todo_reminder_still_expires_before_dispatch(tmp_path) -> None:
    """Unsent reminders on Gemini 4+ keep full pre-dispatch expiry semantics."""
    builtin.TODO_STORE[SESSION_ID] = [{"text": "item A", "status": "pending"}]
    session = Session(
        model=GEMINI_4_MODEL,
        stream_fn=ScriptedStream([]),
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        session_id=SESSION_ID,
        system_blocks_provider=lambda: ["stable"],
    )
    offered = await session._todo_continuation()
    assert len(offered) == 1
    session._context.messages.extend([Message.user("go"), Message.assistant("wait"), offered[0]])

    # Before dispatch, resolve the todo -> unsent reminder expires cleanly.
    builtin.TODO_STORE[SESSION_ID][0]["status"] = "done"
    rendered = session._render_history(list(session._context.messages), read_only=True)
    assert _reminder_pairs(rendered) == []
    await session.dispose()


@pytest.mark.asyncio
async def test_gemini_4_compaction_strips_dispatched_reminders_and_prunes_wire_map(
    tmp_path,
) -> None:
    """``_render_for_compaction`` strips dispatched reminders and compaction commit
    prunes ``_dispatched_reminder_wire`` so no reminder leaks into kept history
    or ``transcript.jsonl``."""
    builtin.TODO_STORE[SESSION_ID] = [{"text": "open item", "status": "pending"}]

    class _RepeatingStream:
        def __init__(self) -> None:
            self.requests: list[ChatRequest] = []

        def __call__(self, request: ChatRequest, signal: AbortSignal | None):
            self.requests.append(request)

            async def gen():
                yield StreamTextDelta(delta="detailed reply " * 25)
                yield StreamEndEvent(stop_reason="stop")

            return gen()

    stream = _RepeatingStream()
    session = Session(
        model=GEMINI_4_MODEL,
        stream_fn=stream,
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        session_id=SESSION_ID,
        system_blocks_provider=lambda: ["stable"],
        compaction_settings=CompactionSettings(keep_recent_tokens=40),
    )

    await session.prompt("turn 1 " + "x " * 30)
    await session.prompt("turn 2 " + "y " * 30)
    assert session._dispatched_reminder_wire, "dispatched reminders should be pinned before compact"

    # _render_for_compaction strips all unpersisted reminders even when pinned.
    assert _reminder_pairs(session._render_for_compaction()) == []

    outcome = await session.compact_now()
    assert outcome.ran is True
    assert session._dispatched_reminder_wire == {}
    assert session._todo_render_origins == {}
    assert (
        _reminder_pairs(session._render_history(list(session._context.messages), read_only=True))
        == []
    )
    raw_transcript = (tmp_path / "sess" / "transcript.jsonl").read_text()
    assert "<system-reminder>" not in raw_transcript
    assert TODO_REMINDER_MESSAGE_TYPE not in raw_transcript
    await session.dispose()


@pytest.mark.asyncio
async def test_non_gemini_todo_reminder_keeps_existing_expiry_behavior(tmp_path) -> None:
    """Uncached non-Gemini models (``supports_prompt_cache=False``) expire dispatched reminders."""
    builtin.TODO_STORE[SESSION_ID] = [{"text": "only step", "status": "pending"}]
    ctx = ToolContext(cwd=str(tmp_path), session_id=SESSION_ID)
    tools = create_tools(ctx, ["todo"])
    uncached = ModelSpec(
        provider="anthropic",
        model_id="claude-sonnet-4-6",
        context_window=200_000,
        supports_prompt_cache=False,
    )
    stream = ScriptedStream(
        [
            _prose_events("Yield 1."),
            _tool_events("c1", "todo", {"op": "done", "items": ["only step"]}),
            _prose_events("Finished."),
        ]
    )
    session = Session(
        model=uncached,
        stream_fn=stream,
        tools=tools,
        transcript=Transcript(tmp_path / "sess"),
        session_id=SESSION_ID,
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable"],
    )

    await session.prompt("finish")

    assert len(stream.requests) == 3
    assert len(_reminder_pairs(stream.requests[1].messages)) == 1
    assert _reminder_pairs(stream.requests[2].messages) == []
    assert session._dispatched_reminder_wire == {}

    # Switching onto Gemini 4+ later must NOT resurrect reminders that already
    # expired while serving an uncached route.
    session.set_model(GEMINI_4_MODEL)
    assert (
        _reminder_pairs(session._render_history(list(session._context.messages), read_only=True))
        == []
    )
    await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cached_model",
    [
        ModelSpec(
            provider="anthropic",
            model_id="claude-sonnet-5-5",
            context_window=200_000,
            supports_prompt_cache=True,
        ),
        ModelSpec(
            provider="openai",
            model_id="gpt-6.2-sol",
            context_window=400_000,
            supports_prompt_cache=True,
        ),
    ],
)
async def test_prompt_cached_anthropic_and_openai_routes_pin_dispatched_todo_reminders(
    tmp_path, cached_model: ModelSpec
) -> None:
    """Gen 29 P1.1: Anthropic and OpenAI prompt-cached routes keep dispatched reminders pinned."""
    builtin.TODO_STORE[SESSION_ID] = [{"text": "only step", "status": "pending"}]
    ctx = ToolContext(cwd=str(tmp_path), session_id=SESSION_ID)
    tools = create_tools(ctx, ["todo"])
    stream = ScriptedStream(
        [
            _prose_events("Yield 1."),
            _tool_events("c1", "todo", {"op": "done", "items": ["only step"]}),
            _prose_events("Finished."),
        ]
    )
    session = Session(
        model=cached_model,
        stream_fn=stream,
        tools=tools,
        transcript=Transcript(tmp_path / f"sess_{cached_model.provider}"),
        session_id=SESSION_ID,
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable"],
    )
    assert session._preserves_dispatched_reminders() is True

    await session.prompt("finish")

    assert len(stream.requests) == 3
    r1 = _reminder_pairs(stream.requests[1].messages)
    assert len(r1) == 1
    assert _reminder_pairs(stream.requests[2].messages) == r1
    assert session._dispatched_reminder_wire
    await session.dispose()


@pytest.mark.asyncio
async def test_fallback_route_transitions_toggle_reminder_pinning_and_clear_stale_pins(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_preserves_dispatched_reminders`` follows ``effective_model`` across
    fallback routes, and ``_on_route_settled`` / ``_drop_fallback_pin`` clear
    stale pins whenever the serving model changes."""
    from types import SimpleNamespace

    claude = ModelSpec(provider="anthropic", model_id="claude-sonnet-4-6", context_window=200_000)
    builtin.TODO_STORE[SESSION_ID] = [{"text": "step 1", "status": "pending"}]
    ctx = ToolContext(cwd=str(tmp_path), session_id=SESSION_ID)
    tools = create_tools(ctx, ["todo"])
    stream = ScriptedStream(
        [
            _prose_events("Yield 1."),
            _tool_events("c1", "todo", {"op": "done", "items": ["step 1"]}),
            _prose_events("Finished."),
        ]
    )
    session = Session(
        model=claude,
        stream_fn=stream,
        tools=tools,
        transcript=Transcript(tmp_path / "sess"),
        session_id=SESSION_ID,
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable"],
    )
    assert session._preserves_dispatched_reminders() is False

    # Settle fallback onto Gemini 4+ -> pinning activates on Claude primary!
    monkeypatch.setattr(session, "_spec_for_route", lambda selector, effort: GEMINI_4_MODEL)
    await session._on_route_settled(
        SimpleNamespace(selector="google-vertex/gemini-4-neon", effort=None),
        "quota fallback",
    )
    assert session._preserves_dispatched_reminders() is True

    await session.prompt("finish step 1")
    assert len(stream.requests) == 3
    r1 = _reminder_pairs(stream.requests[1].messages)
    assert len(r1) == 1
    assert _reminder_pairs(stream.requests[2].messages) == r1
    assert session._dispatched_reminder_wire

    # Returning to primary via _on_route_settled(None, ...) clears pins and disables pinning.
    await session._on_route_settled(None, "primary recovered")
    assert session._preserves_dispatched_reminders() is False
    assert session._dispatched_reminder_wire == {}
    assert session._todo_render_origins == {}

    # Re-pin via fallback and verify explicit same-model set_model clears pins.
    await session._on_route_settled(
        SimpleNamespace(selector="google-vertex/gemini-4-neon", effort=None),
        "quota fallback 2",
    )
    session._dispatched_reminder_wire["fake-origin"] = ("fake-wire", "fake-text")
    session._todo_render_origins["fake-trim"] = "fake-origin"
    session.set_model(claude, explicit=True)
    assert session._active_fallback is None
    assert session._dispatched_reminder_wire == {}
    assert session._todo_render_origins == {}

    # Gemini 4+ primary falling back to Claude clears pins and disables pinning.
    session.set_model(GEMINI_4_MODEL, explicit=True)
    session._dispatched_reminder_wire["neon-origin"] = ("neon-wire", "neon-text")
    monkeypatch.setattr(session, "_spec_for_route", lambda selector, effort: claude)
    await session._on_route_settled(
        SimpleNamespace(selector="anthropic/claude-sonnet-4-6", effort=None),
        "vertex 503 fallback",
    )
    assert session._preserves_dispatched_reminders() is False
    assert session._dispatched_reminder_wire == {}
    assert session._todo_render_origins == {}
    await session.dispose()


@pytest.mark.asyncio
async def test_gemini_4_pre_response_provider_error_rolls_back_newly_pinned_reminder(
    tmp_path,
) -> None:
    """When a provider call fails before yielding any response event (HTTP 503 /
    pre-response ``stop_reason="error"``), reminders newly pinned by that failed
    call are rolled back while previously cached reminders remain pinned."""
    builtin.TODO_STORE[SESSION_ID] = [
        {"text": "step A", "status": "pending"},
        {"text": "step B", "status": "pending"},
    ]
    ctx = ToolContext(cwd=str(tmp_path), session_id=SESSION_ID)
    tools = create_tools(ctx, ["todo"])

    # Case 1: Pre-response exception (e.g. HTTP 503) on Call 3 carrying R1 (cached) + R2 (new).
    requests_exc: list[ChatRequest] = []
    scripts_exc: list[list[StreamEvent] | Exception] = [
        _prose_events("Yield 0."),
        _tool_events("c1", "todo", {"op": "done", "items": ["step A"]}),
        _prose_events("Yield 2."),
        RuntimeError("HTTP 503 Service Unavailable"),
    ]

    def stream_exc(request: ChatRequest, signal: AbortSignal | None):
        idx = len(requests_exc)
        requests_exc.append(request)
        outcome = scripts_exc[idx] if idx < len(scripts_exc) else []

        async def gen():
            if isinstance(outcome, BaseException):
                raise outcome
            for ev in outcome:
                yield ev

        return gen()

    sess_exc = Session(
        model=GEMINI_4_MODEL,
        stream_fn=stream_exc,
        tools=tools,
        transcript=Transcript(tmp_path / "sess-exc"),
        session_id=SESSION_ID,
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable"],
    )
    await sess_exc.prompt("work")

    assert len(requests_exc) == 4
    rem_rows = reminders(sess_exc._context.messages)
    assert len(rem_rows) == 2
    r1_row, r2_row = rem_rows
    # R1 succeeded on Call 1 so it stays pinned; R2 failed pre-response on Call 3 so it rolled back!
    assert r1_row.id in sess_exc._dispatched_reminder_wire
    assert r2_row.id not in sess_exc._dispatched_reminder_wire
    # Once step B resolves, R2 expires cleanly while cached R1 stays byte-identical.
    builtin.TODO_STORE[SESSION_ID][1]["status"] = "done"
    rendered = sess_exc._render_history(list(sess_exc._context.messages), read_only=True)
    assert _reminder_pairs(rendered) == _reminder_pairs(requests_exc[1].messages)
    await sess_exc.dispose()

    # Case 2: Pre-response StreamEndEvent(stop_reason="error") also rolls back the new pin.
    builtin.TODO_STORE[SESSION_ID] = [{"text": "only step", "status": "pending"}]
    requests_end: list[ChatRequest] = []
    scripts_end: list[list[StreamEvent]] = [
        _prose_events("Yield 0."),
        [StreamEndEvent(stop_reason="error")],
    ]

    def stream_end(request: ChatRequest, signal: AbortSignal | None):
        idx = len(requests_end)
        requests_end.append(request)
        outcome = scripts_end[idx] if idx < len(scripts_end) else []

        async def gen():
            for ev in outcome:
                yield ev

        return gen()

    sess_end = Session(
        model=GEMINI_4_MODEL,
        stream_fn=stream_end,
        tools=tools,
        transcript=Transcript(tmp_path / "sess-end"),
        session_id=SESSION_ID,
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable"],
    )
    await sess_end.prompt("work 2")

    assert len(requests_end) == 2
    assert sess_end._dispatched_reminder_wire == {}
    builtin.TODO_STORE[SESSION_ID][0]["status"] = "done"
    assert (
        _reminder_pairs(sess_end._render_history(list(sess_end._context.messages), read_only=True))
        == []
    )
    await sess_end.dispose()
