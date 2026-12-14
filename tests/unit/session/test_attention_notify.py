"""§14.6: the origin-aware notify rule — computed once, read by every surface.

WHAT THESE TESTS PIN. One value per run, computed by the session at turn end
from the run's trigger record, stamped on the emitted ``AgentEndEvent`` and
published on the ``completions`` row. The rule's edges are R15a's:

* a user turn notifies, byte for byte today's behaviour (case 1);
* a wake-only / monitor-only run follows its delivery's own ``notify``
  (cases 2-4) — including the delivery's value being OR'd over several;
* user semantics win: a mixed run (a user message consumed OR merely queued
  while a delivery folds in) notifies with EXACTLY one publication — the
  failing assertion is duplication, not presence (cases 4-5);
* errors notify regardless of the parameter (case 6);
* unknown internal inputs keep the loud default (case 8); ask answers, job
  results and known system notices stay quiet unless a user joins, a delivery
  requests notification, or the run errors;
* EXCEPT a peer-only run (the peer-notify policy, 2026-10-10): non-user
  inputs exclusively peer-family — possibly beside quiet wake/monitor
  deliveries — stay SILENT unless a user joins, a delivery asked to notify,
  or the run errors; that includes a peer reply that writes ordinary TEXT
  (case 9);
* a pre-§14 row reads as notify=1 and a write migrates the store (case 7).

THE RIG IS THE REAL ONE: ``ScriptedStream`` + a real ``Session`` + the real
``AttentionStore``; deliveries spawn their turns exactly as in production
(``_deliver_wake``/``_deliver_monitor`` -> ``_prompt_messages``) and the
assertions read the store's state, the ``agent_end`` events the session
emitted, and the session's own trigger record (kept for the assertions only —
the product consumes it at turn end).
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.message_types import SESSION_INCIDENT_MESSAGE_TYPE
from local_operator.harness.types import (
    QUIET_TURN_KEY,
    AgentEndEvent,
    AgentMessage,
    AgentTool,
    CustomMessage,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolResult,
)
from local_operator.harness.wake import DueWake, WakeSchedule
from local_operator.monitors.delivery import MonitorDelivery
from local_operator.providers.failover import ProviderError
from local_operator.session.attention import AttentionStore
from local_operator.session.transcript import Transcript
from local_operator.tools import builtin
from tests.unit.session.test_session import ScriptedStream, make_session, wait_for


def _complete_stream() -> ScriptedStream:
    return ScriptedStream([[StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")]])


async def _wait_published(session: Any, stream: ScriptedStream) -> None:
    """Wait for the spawned turn to have published its completion row.

    Both terms are needed: the request proves the turn RAN, the settled flag
    proves it finished (``_publish_attention_outcome`` is the last step), and
    the token proves the row exists in the store handle the session keeps.
    """
    await wait_for(lambda: bool(stream.requests))
    await wait_for(
        lambda: session._attention_run_settled and bool(session._attention.get("completion_token"))
    )


def _ends(events: list[Any]) -> list[AgentEndEvent]:
    return [event for event in events if getattr(event, "type", None) == "agent_end"]


# ---------------------------------------------------------------------------
# Case 1 — a user turn notifies, byte for byte.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_user_turn_notifies_and_the_value_rides_the_end_and_the_row(
    tmp_path: Path,
    monkeypatch,
) -> None:
    lane = _open_phone_lane(monkeypatch)
    stream = _complete_stream()
    session = make_session(tmp_path, stream)
    events: list[Any] = []
    session.subscribe(events.append)
    try:
        await session.prompt("Work", input_surface="desktop")
        state = await session.refresh_attention()
        assert state["kind"] == "complete"
        assert state["unseen"] is True
        assert state["notify"] is True
        assert session._run_triggers == {"user"}
        human = state["human_unread"]
        assert human["anchor_id"] == state["anchor_id"]
        assert human["completion_token"] == state["completion_token"]
        assert human["at_ms"] > 0
        ends = _ends(events)
        assert len(ends) == 1, "exactly one end per prompt — the ONE value rides it"
        assert ends[0].notify is True
        await _assert_completion_candidates(monkeypatch, session, True, lane=lane, origin="desktop")
    finally:
        await session.dispose()


# The actual producer vocabulary, not display labels such as "background job".
ROUTINE_INPUT_TYPES = (
    "ask_response",
    "job_result",
    "session_incident",
    "session_model_switch",
    "session_credential",
    "session_credential_redaction",
    "session_mcp_recovery",
    "session_mcp_unavailable",
    "session_credential_binding_notice.v1",
    "session_send_notice",
)


def _open_phone_lane(monkeypatch) -> Any:
    """An ARMED production push worker over this test's real attention store.

    WHY a real ``PushWorker`` (built by ``tests.unit.mobile.test_push_worker``'s
    ``Harness``) rather than a bare ``object.__new__`` shell: ADR 0009 (#4145)
    moved candidacy behind origin routing and the per-device preference gate,
    which read injected ``live_devices``/``preferences`` set in ``__init__``. A
    shell skips them, so it would test nothing #4145 ships (and it raised
    ``AttributeError: _preferences`` on main once both PRs landed).

    The lane is the NON-VACUOUS control the routine-silence rule (#4120) needs:
    two live phones, "Agent finished" scope ``all`` (Harness default), desk
    presence AWAY, the master/category switches at their defaults. Under it a
    loud completion of ANY origin reaches the phone, so a routine turn's
    missing emit is the store's ``notify`` stamp at work, never a routing,
    presence or device veto. Armed BEFORE the turn: a worker baselines at
    enablement and never pushes what was already published.
    """
    from tests.unit.mobile.test_push_worker import Harness

    monkeypatch.setattr("local_operator.tui.notify.notifications_enabled", lambda: True)
    monkeypatch.setattr("local_operator.tui.notify.desktop_belongs_to_this_process", lambda: True)
    monkeypatch.setattr(
        "local_operator.session.runtime.serving.session_may_announce", lambda _: True
    )
    lane = Harness(AttentionStore().path.parent)
    assert lane.scope == "all" and lane.devices() and lane.presence() is False
    return lane


def _completion_emits(lane: Any) -> list[dict[str, Any]]:
    return [body for _key, body in lane.plane.calls if body.get("type") == "completion"]


async def _assert_completion_candidates(
    monkeypatch, session, expected: bool, *, lane: Any, origin: str
) -> None:
    """Read real SQLite rows through both production consumers.

    The phone side is the armed worker's real ``tick`` into the in-memory
    control plane (no network); the desktop side is ``DesktopFeed`` with its
    publisher captured. Only host/focus/mock gates and composition are
    replaced, so the loud positive control proves silence was not the test
    host's global veto.
    """
    from local_operator.server.utils.desktop_feed import DesktopFeed
    from local_operator.session.attention import conversation_identity

    store = AttentionStore()
    identity = conversation_identity(session.transcript.directory)
    state = store.state(identity)
    rows = [row for row in store.published_since(0) if row["conversation"] == identity]
    assert rows[-1]["notify"] is expected
    assert state["unseen"] is True
    # The run's ADR 0009 origin rode to the row, so routing is really being
    # asked about a phone- or desktop-started conversation.
    assert state["origin"] == origin

    monkeypatch.setattr(
        "local_operator.server.utils.desktop_feed.session_uses_test_hosting", lambda _: False
    )
    monkeypatch.setattr(
        "local_operator.server.utils.desktop_feed.notification_payload", lambda *a, **kw: {}
    )

    assert lane.worker._is_candidate(identity) is expected
    lane.worker.tick()
    assert bool(_completion_emits(lane)) is expected, lane.plane.calls

    feed = DesktopFeed(lane.root)
    banners = []
    monkeypatch.setattr(feed, "_tick_presence", lambda: None)
    monkeypatch.setattr(feed, "_focus_policy_for", lambda *_: "background")
    monkeypatch.setattr(feed, "_publish", lambda *a, **kw: banners.append(a))
    try:
        await feed._emit_notifications([rows[-1]], {identity: state})
        assert bool(banners) is expected
    finally:
        await feed.close()


class _RoutineFailureStream(ScriptedStream):
    def __call__(self, request, signal):
        self.requests.append(request)

        async def gen():
            raise ProviderError(400, "routine turn provider failed")
            yield  # pragma: no cover — async generator shape

        return gen()


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", ["mobile", "desktop"])
@pytest.mark.parametrize("custom_type", ROUTINE_INPUT_TYPES)
@pytest.mark.parametrize("outcome", ["complete", "error", "awaiting_user", "mixed_user"])
async def test_routine_internal_completion_policy(
    tmp_path: Path, monkeypatch, custom_type: str, outcome: str, origin: str
) -> None:
    """Real session -> finalization -> SQLite -> desktop/phone candidate gates.

    #4120's silence is decided at finalization and stamped as ``notify`` on the
    stored row, BEFORE #4145's origin routing reads it: a routine turn in a
    conversation the phone (``mobile``) or the desktop started stays silent on
    both surfaces, while an error, a waiting user input or a mixed user prompt
    still reaches both under the same routing.
    """
    from local_operator.harness.types import Message
    from local_operator.session.session import INPUT_SURFACE_KEY

    lane = _open_phone_lane(monkeypatch)
    stream = _RoutineFailureStream([]) if outcome == "error" else _complete_stream()
    session = make_session(tmp_path, stream)
    # The conversation's last human driver: a routine input carries no surface
    # of its own, so the run inherits this (``Session._run_origin``).
    session._conversation_driver = origin
    events: list[Any] = []
    session.subscribe(events.append)
    if outcome == "awaiting_user":
        original_emit = session._emit

        async def emit(event):
            # A real unconsumed user input arriving at the finalization seam.
            if isinstance(event, AgentEndEvent):
                session._steering_queue.put_nowait(
                    Message(role="user", content=[TextContent(text="needs me")])
                )
            await original_emit(event)

        monkeypatch.setattr(session, "_emit", emit)
    try:
        messages: list[AgentMessage] = [
            CustomMessage(custom_type=custom_type, attribution="system", details={"text": "done"})
        ]
        if outcome == "mixed_user":
            messages.append(
                Message(
                    role="user",
                    content=[TextContent(text="Work")],
                    provider_payload={INPUT_SURFACE_KEY: origin},
                )
            )
        await session._prompt_messages(messages)
        state = await session.refresh_attention()
        assert bool(state["human_unread"]) is (outcome == "mixed_user")
        expected = outcome != "complete"
        assert state["kind"] == ("error" if outcome == "error" else "complete")
        assert state["notify"] is expected
        assert _ends(events)[-1].notify is expected
        assert session._run_input_types == {custom_type}
        assert ("user" in session._run_triggers) is (outcome == "mixed_user")
        await _assert_completion_candidates(
            monkeypatch, session, expected, lane=lane, origin=origin
        )
    finally:
        await session.dispose()


# ---------------------------------------------------------------------------
# Cases 2-3 — wake-only runs follow the delivery's own notify.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_quiet_wake_turn_is_silent_on_the_event_and_the_row(
    tmp_path: Path,
) -> None:
    stream = _complete_stream()
    session = make_session(tmp_path, stream)
    events: list[Any] = []
    session.subscribe(events.append)
    try:
        schedule = WakeSchedule(id="w1", message="check the build", next_due_at=0, created_at=0)
        assert schedule.notify is False, "the schedule's default is the contract's quiet"
        await session._deliver_wake(
            DueWake(schedule=schedule, occurrence=1, planned_total=1, final=True)
        )
        await _wait_published(session, stream)
        state = await session.refresh_attention()
        assert state["kind"] == "complete"
        assert state["notify"] is False
        assert state["human_unread"] is None
        assert session._run_triggers == {"wake_prompt"}
        assert (
            session._run_input_types == set()
        ), "wake deliveries are not recorded among the raw input types"
        assert session._run_notify_requested is False
        ends = _ends(events)
        assert len(ends) == 1
        assert ends[0].notify is False
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("standalone", [False, True])
async def test_a_discretionary_wake_notifies(tmp_path: Path, standalone: bool) -> None:
    stream = _complete_stream()
    session = make_session(tmp_path, stream)
    session._config_dir = tmp_path / "config"
    if standalone:
        from local_operator.notifications.authority import set_grant
        from local_operator.resume import ORIGIN_AGENT_WORKSTREAM, mark_session_origin

        mark_session_origin(session.transcript.directory, ORIGIN_AGENT_WORKSTREAM)
        set_grant(session.transcript.directory, allow=True, reason="operator request")
    events: list[Any] = []
    session.subscribe(events.append)
    try:
        schedule = WakeSchedule(
            id="w1",
            message="check the build",
            next_due_at=0,
            created_at=0,
            notify=True,
        )
        await session._deliver_wake(
            DueWake(schedule=schedule, occurrence=1, planned_total=1, final=True)
        )
        await _wait_published(session, stream)
        state = await session.refresh_attention()
        assert state["notify"] is True
        assert session._run_triggers == {"wake_prompt"}
        assert session._run_notify_requested is True
        ends = _ends(events)
        assert len(ends) == 1
        assert ends[0].notify is True
        # Message completions live in attention.db (and the session unread badge),
        # never auto-persisted as ``completion:<token>`` rows in notifications.db.
        from local_operator.notifications.store import NotificationStore

        items, _ = NotificationStore(session._config_dir).list_items()
        assert items == []
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_notify_wake_writing_text_emits_attention_only_and_zero_inbox_rows(
    tmp_path: Path,
) -> None:
    """A ``notify=True`` wake writing text publishes to ``attention.db`` with 0 inbox rows."""
    from local_operator.notifications.store import NotificationStore

    stream = ScriptedStream(
        [[StreamTextDelta(delta="Build passed on main."), StreamEndEvent(stop_reason="stop")]]
    )
    session = make_session(tmp_path, stream)
    session._config_dir = tmp_path / "config"
    try:
        schedule = WakeSchedule(id="w1", message="check", next_due_at=0, created_at=0, notify=True)
        await session._deliver_wake(
            DueWake(schedule=schedule, occurrence=1, planned_total=1, final=True)
        )
        await _wait_published(session, stream)
        state = await session.refresh_attention()
        assert state["kind"] == "complete" and state["notify"] is True
        assert NotificationStore(session._config_dir).list_items()[0] == []
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_one_shot_vs_recurring_notify_wake_wordless_stop_recovery(tmp_path: Path) -> None:
    """One-shot ``notify=True`` wakes retain wordless-stop recovery; recurring ones do not."""
    from local_operator.harness.wake import WAKE_PROMPT_MESSAGE_TYPE

    session = make_session(tmp_path, ScriptedStream([]))
    try:
        one_shot = WakeSchedule(
            id="w-once",
            message="remind me",
            next_due_at=0,
            every_ms=None,
            created_at=0,
            notify=True,
        )
        recurring = WakeSchedule(
            id="w-poll",
            message="check status",
            next_due_at=0,
            every_ms=300_000,
            created_at=0,
            notify=True,
        )
        session._run_triggers = set()
        session._run_notify_requested = False
        session._run_one_shot_notify_requested = False
        session._note_run_input(
            CustomMessage(
                custom_type=WAKE_PROMPT_MESSAGE_TYPE,
                attribution="user",
                details={
                    "wake_id": one_shot.id,
                    "notify": True,
                    "one_shot": one_shot.every_ms is None,
                },
            )
        )
        assert await session._quiet_end_refusal() is None
        assert await session._silent_end_is_a_failure() is True

        session._run_triggers = set()
        session._run_notify_requested = False
        session._run_one_shot_notify_requested = False
        session._note_run_input(
            CustomMessage(
                custom_type=WAKE_PROMPT_MESSAGE_TYPE,
                attribution="user",
                details={
                    "wake_id": recurring.id,
                    "notify": True,
                    "one_shot": recurring.every_ms is None,
                },
            )
        )
        assert await session._quiet_end_refusal() is None
        assert await session._silent_end_is_a_failure() is False
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_resume_catchup_stamps_one_shot_notify_for_wordless_stop_recovery(
    tmp_path: Path,
) -> None:
    """MAJOR-3 regression: overdue one-shot ``notify=True`` wake catch-up preserves
    ``one_shot=True`` and wordless-stop recovery; recurring catch-up stamps ``False``."""
    import time

    past_ms = int(time.time() * 1000) - 60_000
    session = make_session(tmp_path, ScriptedStream([]))
    try:
        # 1. Overdue one-shot notify=True wake -> details["one_shot"] is True.
        one_shot = WakeSchedule(
            id="w-once",
            message="remind me about deploy",
            next_due_at=past_ms,
            every_ms=None,
            created_at=past_ms - 60_000,
            notify=True,
        )
        session._wake.load([one_shot])
        session._prepare_missed_wake_catchup()
        session._resume_grace_ends_ms = 0
        msg = session._take_resume_catchup()
        assert msg is not None
        assert msg.details["notify"] is True
        assert msg.details["one_shot"] is True
        assert session._resume_catchup_notify is False
        assert session._resume_catchup_one_shot_notify is False

        session._run_triggers = set()
        session._run_notify_requested = False
        session._run_one_shot_notify_requested = False
        session._note_run_input(msg)
        assert await session._quiet_end_refusal() is None
        assert await session._silent_end_is_a_failure() is True

        # 2. Overdue recurring notify=True wake -> details["one_shot"] is False.
        recurring = WakeSchedule(
            id="w-poll",
            message="poll status",
            next_due_at=past_ms - 600_000,
            every_ms=300_000,
            created_at=past_ms - 900_000,
            notify=True,
        )
        session._resume_catchup_sent = False
        session._wake.load([recurring])
        session._prepare_missed_wake_catchup()
        session._resume_grace_ends_ms = 0
        rec_msg = session._take_resume_catchup()
        assert rec_msg is not None
        assert rec_msg.details["notify"] is True
        assert rec_msg.details["one_shot"] is False

        session._run_triggers = set()
        session._run_notify_requested = False
        session._run_one_shot_notify_requested = False
        session._note_run_input(rec_msg)
        assert await session._quiet_end_refusal() is None
        assert await session._silent_end_is_a_failure() is False

        # 3. Live-row upgrade before take (prepare saw notify=False, live row
        # upgraded to notify=True one-shot before take) still stamps one_shot=True.
        legacy = WakeSchedule(
            id="w-upgrade",
            message="legacy one-shot",
            next_due_at=past_ms,
            every_ms=None,
            created_at=past_ms - 60_000,
            notify=False,
        )
        session._resume_catchup_sent = False
        session._wake.load([legacy])
        session._prepare_missed_wake_catchup()
        session._wake._schedules = [legacy.model_copy(update={"notify": True})]
        session._resume_grace_ends_ms = 0
        up_msg = session._take_resume_catchup()
        assert up_msg is not None
        assert up_msg.details["notify"] is True
        assert up_msg.details["one_shot"] is True
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_explicit_notify_then_no_reply_has_no_completion_fallback(tmp_path: Path) -> None:
    from local_operator.notifications.store import NotificationStore

    stream = ScriptedStream(
        [
            [
                StreamToolCallDelta(
                    index=0,
                    id="n1",
                    name="notify",
                    argument_delta=json.dumps(
                        {"title": "Build result ready", "body": "Build passed", "key": "build"}
                    ),
                ),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [
                StreamToolCallDelta(index=0, id="q1", name="no_reply", argument_delta="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
        ]
    )
    session = _quiet_session(tmp_path, stream)
    session._config_dir = tmp_path / "config"
    try:
        assert any(tool.name == "notify" for tool in session._tools)
        schedule = WakeSchedule(id="w1", message="check", next_due_at=0, created_at=0, notify=True)
        await session._deliver_wake(
            DueWake(schedule=schedule, occurrence=1, planned_total=1, final=True)
        )
        await wait_for(lambda: len(stream.requests) == 2)
        await wait_for(lambda: not session._turn_lock.locked())
        assert session._run_notified is True
        assert session._attention_outcome is None
        items, _ = NotificationStore(session._config_dir).list_items()
        assert len(items) == 1 and items[0]["key"] == "build"
        assert NotificationStore(session._config_dir).session_facts()[1] == {
            session.session_id: items[0]["updated_at"]
        }
        assert session._attention.get("completion_token") is None
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["quiet", "child", "workstream", "explicit", "error"])
async def test_delivery_inbox_does_not_duplicate_or_escalate(tmp_path: Path, case: str) -> None:
    from local_operator.notifications.store import NotificationStore
    from local_operator.resume import ORIGIN_AGENT_WORKSTREAM, mark_session_origin

    stream = _complete_stream()
    if case == "error":

        class FailingStream:
            requests: list[Any]

            def __init__(self) -> None:
                self.requests = []

            def __call__(self, request, signal):
                self.requests.append(request)

                async def fail():
                    raise ProviderError(400, "wake failed")
                    yield  # pragma: no cover — async generator protocol

                return fail()

        stream = FailingStream()
    session = make_session(tmp_path, stream)
    session._config_dir = tmp_path / "config"
    if case == "child":
        session._job_id = "synthetic-child"
    if case == "workstream":
        mark_session_origin(session.transcript.directory, ORIGIN_AGENT_WORKSTREAM)
    original_publish = session._publish_attention_outcome

    async def publish_after_explicit_item() -> None:
        # The production notify door, after the turn has reset its per-run bits.
        if case == "explicit":
            await session._notify_inbox(
                title="Explicit build result",
                body="The requested result",
                priority="normal",
                key="build",
                links=[],
                anchor_id="explicit-anchor",
                raise_banner=False,
            )
        await original_publish()

    session._publish_attention_outcome = publish_after_explicit_item
    try:
        schedule = WakeSchedule(
            id="w1", message="check", next_due_at=0, created_at=0, notify=case != "quiet"
        )
        await session._deliver_wake(
            DueWake(schedule=schedule, occurrence=1, planned_total=1, final=True)
        )
        await wait_for(lambda: bool(stream.requests))
        await wait_for(lambda: not session._turn_lock.locked())
        items, _ = NotificationStore(session._config_dir).list_items()
        assert len(items) == (1 if case == "explicit" else 0)
        if items:
            assert items[0]["key"] == "build"
        if case == "error":
            state = await session.refresh_attention()
            assert state["kind"] == "error" and state["notify"] is True
    finally:
        await session.dispose()


# ---------------------------------------------------------------------------
# Case 4 — a monitor-only run follows the delivery's own notify.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_monitor_turns_follow_the_specs_notify(tmp_path: Path) -> None:
    stream = _complete_stream()
    session = make_session(tmp_path, stream)
    try:
        quiet = MonitorDelivery(
            monitor_id="m1",
            name="pricing page",
            tool="web_fetch",
            changes=2,
            checks=5,
            skipped=0,
            delta_text="- $10\n+ $12",
            at_ms=0,
        )
        assert quiet.notify is False
        await session._deliver_monitor(quiet)
        await _wait_published(session, stream)
        state = await session.refresh_attention()
        assert state["kind"] == "complete"
        assert state["notify"] is False
        assert session._run_triggers == {"monitor_prompt"}
    finally:
        await session.dispose()

    stream = _complete_stream()
    session = make_session(tmp_path, stream)
    try:
        loud = MonitorDelivery(
            monitor_id="m2",
            name="pricing page",
            tool="web_fetch",
            changes=1,
            checks=3,
            skipped=0,
            delta_text="- $10\n+ $11",
            at_ms=0,
            notify=True,
        )
        await session._deliver_monitor(loud)
        await _wait_published(session, stream)
        state = await session.refresh_attention()
        assert state["notify"] is True
        assert session._run_notify_requested is True
    finally:
        await session.dispose()


# ---------------------------------------------------------------------------
# Case 5 — user semantics win, including queued-but-unconsumed (awaiting_user).
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_queued_user_message_makes_a_quiet_wake_notify(tmp_path: Path) -> None:
    session = make_session(tmp_path, _complete_stream())
    try:
        session._run_triggers = {"wake_prompt"}
        session._run_notify_requested = False
        # No user message anywhere yet: the rule's default for a quiet
        # wake-only run holds.
        assert session._finalize_attention_notify(AgentEndEvent(messages=[])) is False
        # A typed message sits in the steering queue, unconsumed: §14.2's
        # `awaiting_user` clause fires, and it fires at OUTCOME time.
        session.steer("actually, also check staging")
        assert session._finalize_attention_notify(AgentEndEvent(messages=[])) is True
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_queued_user_message_makes_a_peer_run_notify(tmp_path: Path) -> None:
    """The peer variant of the cell above: a peer-only run is quiet until a
    person is waiting — a typed message on the steering queue makes the run
    notify, exactly as it does for a quiet wake."""
    session = make_session(tmp_path, _complete_stream())
    try:
        session._run_triggers = {"internal"}
        session._run_input_types = {"peer_message"}
        session._run_notify_requested = False
        assert session._finalize_attention_notify(AgentEndEvent(messages=[])) is False
        session.steer("actually, also check staging")
        assert session._finalize_attention_notify(AgentEndEvent(messages=[])) is True
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_queued_delivery_does_not_count_as_an_awaiting_user(tmp_path: Path) -> None:
    """The queue holds a custom delivery, not a person: no awaiting_user."""
    from local_operator.harness.types import CustomMessage

    session = make_session(tmp_path, _complete_stream())
    try:
        session._steering_queue.put_nowait(
            CustomMessage(
                custom_type="peer_message",
                attribution="user",
                details={"text": "beep"},
            )
        )
        session._run_triggers = {"wake_prompt"}
        session._run_notify_requested = False
        assert session._finalize_attention_notify(AgentEndEvent(messages=[])) is False
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_mixed_user_and_quiet_wake_run_notifies_with_one_publication(
    tmp_path: Path,
) -> None:
    """§14.6.4 driven end to end: a typed prompt in flight, a quiet wake folded
    in mid-turn. The run keeps user semantics AND stays one publication — the
    failing assertion is a second frame/row, not merely presence."""
    tool_started = asyncio.Event()
    release_tool = asyncio.Event()

    async def blocking_execute(tool_call_id, args, signal, on_update, context):
        tool_started.set()
        await release_tool.wait()
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="block",
            content=[TextContent(text="finished")],
        )

    tool = AgentTool(
        name="block",
        parameters={"type": "object", "properties": {}},
        interruptible=True,
        execute=blocking_execute,
    )
    stream = ScriptedStream(
        [
            [
                StreamToolCallDelta(index=0, id="c1", name="block", argument_delta="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="acked"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream, tools=[tool])
    events: list[Any] = []
    session.subscribe(events.append)
    try:
        prompt_task = asyncio.ensure_future(session.prompt("long task"))
        await wait_for(lambda: tool_started.is_set())
        schedule = WakeSchedule(id="w1", message="wake up", next_due_at=0, created_at=0)
        await session._deliver_wake(
            DueWake(schedule=schedule, occurrence=1, planned_total=1, final=True)
        )
        release_tool.set()
        await prompt_task

        state = await session.refresh_attention()
        assert state["kind"] == "complete"
        assert state["notify"] is True, "user semantics win over a quiet delivery"
        assert session._run_triggers == {"user", "wake_prompt"}, (
            "the wake folded into the SAME run — and its quiet flag did not "
            "release user semantics"
        )
        ends = _ends(events)
        assert len(ends) == 1, "one run, one end — a second would double-announce"
        # One publication: the receipt watermark advanced by exactly one row.
        assert state["revision"][0] == 1
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_quiet_wake_folded_into_a_peer_run_stays_quiet(tmp_path: Path) -> None:
    """The invariant the direct-set cells cannot see, pinned where it lives: a
    REAL quiet wake folds into a live peer-woken run mid-tool, and the run is
    still silent — because the wake class never enters ``_run_input_types``
    (the raw-type record is internal-only). If the wake branch of
    ``_note_run_input`` ever started recording its type, a real peer+quiet
    wake run would flip loud while the direct-set cells stayed green; this
    cell is the tripwire for exactly that trap."""
    tool_started = asyncio.Event()
    release_tool = asyncio.Event()

    async def blocking_execute(tool_call_id, args, signal, on_update, context):
        tool_started.set()
        await release_tool.wait()
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="block",
            content=[TextContent(text="finished")],
        )

    tool = AgentTool(
        name="block",
        parameters={"type": "object", "properties": {}},
        interruptible=True,
        execute=blocking_execute,
    )
    stream = ScriptedStream(
        [
            [
                StreamToolCallDelta(index=0, id="c1", name="block", argument_delta="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="peer reply"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream, tools=[tool])
    events: list[Any] = []
    session.subscribe(events.append)
    try:
        peer_task = asyncio.ensure_future(
            session.receive_peer_message(
                "child reporting in",
                mode="mailbox",
                wake=True,
                sender={"pid": 42, "conversation_name": "child"},
            )
        )
        await wait_for(lambda: tool_started.is_set())
        schedule = WakeSchedule(id="w2", message="check the build", next_due_at=0, created_at=0)
        assert schedule.notify is False, "the quiet delivery this fold must not un-quiet"
        await session._deliver_wake(
            DueWake(schedule=schedule, occurrence=1, planned_total=1, final=True)
        )
        release_tool.set()
        await peer_task
        # ``receive_peer_message`` returns at admission, not at the end (the
        # transport's contract); wait for the publication like every peer cell.
        await wait_for(
            lambda: session._attention_run_settled
            and bool(session._attention.get("completion_token"))
        )

        state = await session.refresh_attention()
        assert state["kind"] == "complete"
        assert (
            state["notify"] is False
        ), "a quiet wake folded into a peer run does not release the peer silence"
        assert session._run_triggers == {
            "internal",
            "wake_prompt",
        }, "the wake folded into the SAME run"
        assert session._run_input_types == {
            "peer_message"
        }, "the wake delivery left no raw type behind"
        ends = _ends(events)
        assert len(ends) == 1, "one run, one end"
        assert ends[0].notify is False
    finally:
        await session.dispose()


# ---------------------------------------------------------------------------
# Case 6 — errors notify regardless; interrupted stays formula-quiet.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_errored_quiet_wake_still_notifies(tmp_path: Path) -> None:
    session = make_session(tmp_path, _complete_stream())
    try:
        session._run_triggers = {"wake_prompt"}
        session._run_notify_requested = False
        await session._emit(AgentEndEvent(messages=[], error="provider exploded"))
        assert session._attention_outcome is not None
        assert session._attention_outcome.notify is True, "errors always notify"
        await session._publish_attention_outcome()
        state = await session.refresh_attention()
        assert state["kind"] == "error"
        assert state["notify"] is True
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_an_interrupted_quiet_wake_is_formula_quiet(tmp_path: Path) -> None:
    """`interrupted` is suppressed by the readers' kind filters either way; the
    VALUE still follows the rule (no error clause), which is what the readers'
    filters are layered on."""
    session = make_session(tmp_path, _complete_stream())
    try:
        session._run_triggers = {"wake_prompt"}
        session._run_notify_requested = False
        assert session._finalize_attention_notify(AgentEndEvent(messages=[], aborted=True)) is False
    finally:
        await session.dispose()


# ---------------------------------------------------------------------------
# Case 8 (§14.2 F7, amended by the peer-notify policy) — non-peer internal and
# mixed runs stay loud; only an explicitly quieted class may silence a run.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_quiet_delivery_never_suppresses_unknown_internal_or_mixed_runs(
    tmp_path: Path,
) -> None:
    session = make_session(tmp_path, _complete_stream())
    try:
        # An UNKNOWN internal input (outside the explicitly quiet
        # vocabulary): unchanged — notifies even though every delivery was
        # quiet, because only a class the policy explicitly quieted may
        # silence a run.
        session._run_triggers = {"internal"}
        session._run_input_types = {"unknown_internal"}
        session._run_notify_requested = False
        assert session._finalize_attention_notify(AgentEndEvent(messages=[])) is True

        # An internal row with NO custom type records the empty sentinel: it
        # can never match the peer family, so it keeps the loud default.
        session._run_input_types = {""}
        assert session._finalize_attention_notify(AgentEndEvent(messages=[])) is True

        # A non-peer internal folded beside a quiet wake: still loud.
        session._run_triggers = {"wake_prompt", "internal"}
        session._run_input_types = {"unknown_internal"}
        assert session._finalize_attention_notify(AgentEndEvent(messages=[])) is True

        # The exclusive case, as the control: quiet stays quiet.
        session._run_triggers = {"wake_prompt", "monitor_prompt"}
        session._run_input_types = set()
        assert session._finalize_attention_notify(AgentEndEvent(messages=[])) is False

        # ...until ONE delivery asks: the OR over deliveries wins.
        session._run_notify_requested = True
        assert session._finalize_attention_notify(AgentEndEvent(messages=[])) is True
    finally:
        await session.dispose()


# ---------------------------------------------------------------------------
# Case 9 (peer-notify policy, 2026-10-10) — a peer-only run stays silent by
# default; unknown classes, a person, and the error arm keep it loud.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_peer_only_run_is_silent_by_default(tmp_path: Path) -> None:
    """The policy matrix at the formula boundary. ``_run_input_types`` is set
    directly (as the trigger record is elsewhere in this file) so each row is
    the exact input set the pipeline would have recorded for it."""
    session = make_session(tmp_path, _complete_stream())
    try:
        # peer only → quiet.
        session._run_triggers = {"internal"}
        session._run_input_types = {"peer_message"}
        session._run_notify_requested = False
        assert session._finalize_attention_notify(AgentEndEvent(messages=[])) is False

        # hub_message is a member defensively — it cannot reach the record
        # today (every hub delivery routes through queue_aside) — so a future
        # producer lands quiet rather than loud.
        session._run_input_types = {"hub_message"}
        assert session._finalize_attention_notify(AgentEndEvent(messages=[])) is False

        # peer + quiet wake → quiet. Wake/monitor deliveries are not recorded
        # in _run_input_types; their own notify bit is the only raise.
        session._run_triggers = {"wake_prompt", "internal"}
        session._run_input_types = {"peer_message"}
        assert session._finalize_attention_notify(AgentEndEvent(messages=[])) is False

        # peer + a wake that asked to be told → loud.
        session._run_notify_requested = True
        assert session._finalize_attention_notify(AgentEndEvent(messages=[])) is True
        session._run_notify_requested = False

        # peer + monitor: quiet / notify, same as the wake row.
        session._run_triggers = {"monitor_prompt", "internal"}
        assert session._finalize_attention_notify(AgentEndEvent(messages=[])) is False
        session._run_notify_requested = True
        assert session._finalize_attention_notify(AgentEndEvent(messages=[])) is True
        session._run_notify_requested = False

        # Peer + routine result/answer stays quiet; adding an unknown type
        # still fails loud, rather than letting a quiet input mask it.
        session._run_triggers = {"internal"}
        session._run_input_types = {"peer_message", "job_result"}
        assert session._finalize_attention_notify(AgentEndEvent(messages=[])) is False
        session._run_input_types.add("unknown_internal")
        assert session._finalize_attention_notify(AgentEndEvent(messages=[])) is True

        # An answer is routine; an unanswered timeout is not in that policy
        # and retains its existing loud default.
        session._run_input_types = {"peer_message", "ask_response"}
        assert session._finalize_attention_notify(AgentEndEvent(messages=[])) is False
        session._run_input_types = {"peer_message", "ask_timeout"}
        assert session._finalize_attention_notify(AgentEndEvent(messages=[])) is True

        # peer + a CONSUMED typed user → user semantics win.
        session._run_triggers = {"user", "internal"}
        session._run_input_types = {"peer_message"}
        assert session._finalize_attention_notify(AgentEndEvent(messages=[])) is True

        # peer only + error → the error arm is untouched.
        session._run_triggers = {"internal"}
        session._run_input_types = {"peer_message"}
        assert (
            session._finalize_attention_notify(
                AgentEndEvent(messages=[], error="provider exploded")
            )
            is True
        )
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_peer_message_answered_with_text_stays_quiet(tmp_path: Path) -> None:
    """THE OPERATOR'S REPRO, end to end: a peer message into an idle session
    whose reply is ordinary TEXT (not ``no_reply``) leaves notify=False on the
    end and on the store row. This is the write that used to re-arm the
    banner: before this policy, a text reply to a peer notified a user nobody
    had asked to hear. The row still exists and the session still reads
    unseen — discoverability is deliberately independent of ``notify`` — only
    the announcement is gone."""
    stream = _complete_stream()
    session = make_session(tmp_path, stream)
    events: list[Any] = []
    session.subscribe(events.append)
    try:
        await session.receive_peer_message(
            "child reporting in",
            mode="mailbox",
            wake=True,
            sender={"pid": 42, "conversation_name": "child"},
        )
        await _wait_published(session, stream)
        assert session._run_triggers == {"internal"}, "a peer run is an internal run"
        assert session._run_input_types == {"peer_message"}
        ends = _ends(events)
        assert len(ends) == 1
        assert ends[0].notify is False, "a text reply to a peer does not notify"
        state = await session.refresh_attention()
        assert state["kind"] == "complete"
        assert state["notify"] is False, "the one value every notifier reads"
        assert state["unseen"] is True, "the unread mark stays: read, not announced"
        assert state["human_unread"] is None
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_peer_turn_raising_an_ask_stays_quiet_while_the_ask_surfaces(
    tmp_path: Path,
) -> None:
    """CHANNEL INDEPENDENCE: raising an ask mid-peer-turn surfaces the question
    on the queue's own path (an open record) while the run's completion value
    stays False. The ask's surface is the ask machinery's business — pending
    gate state, the picker, the phone card — and none of it reads §14's value,
    so this suppression cannot touch it.

    The third scripted call is the ask CLEARANCE gate's fork (the default
    ``LOP_ASK_GATE`` arm runs one short check off the main turn); its reply
    carries no ``VERDICT:`` line, so it parses as no-verdict and the question
    enqueues unchanged. With the gate switched off the third turn is simply
    unused — the script must not assume either way."""
    stream = ScriptedStream(
        [
            [
                StreamToolCallDelta(
                    index=0,
                    id="a1",
                    name="ask",
                    argument_delta=json.dumps(
                        {
                            "questions": [
                                {
                                    "id": "q1",
                                    "question": "Which deploy window?",
                                    "options": [
                                        {"label": "now"},
                                        {"label": "later"},
                                    ],
                                }
                            ]
                        }
                    ),
                ),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [
                StreamTextDelta(delta="no structured verdict here"),
                StreamEndEvent(stop_reason="stop"),
            ],
            [StreamTextDelta(delta="the question is queued"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream)

    async def _never_answered(_questions):
        return None  # pragma: no cover — the queued arm enqueues without the hook

    session.set_ask_handler(_never_answered)
    events: list[Any] = []
    session.subscribe(events.append)
    try:
        await session.receive_peer_message(
            "child reporting in",
            mode="mailbox",
            wake=True,
            sender={"pid": 42, "conversation_name": "child"},
        )
        await _wait_published(session, stream)
        assert session._run_input_types == {
            "peer_message"
        }, "tool traffic never joins the input record — the ask call itself is not an input"
        ends = _ends(events)
        assert ends and ends[-1].notify is False
        queue = session.ask_queue()
        assert queue is not None
        open_records = [record for record in queue.open_records() if record["status"] == "open"]
        assert len(open_records) == 1, "the ask is on its own path, unanswered"
        assert open_records[0]["questions"][0]["question"] == "Which deploy window?"
    finally:
        await session.dispose()


# ---------------------------------------------------------------------------
# Case 7 — a pre-§14 row reads as notify=1, and a write migrates the store.
# ---------------------------------------------------------------------------


def test_a_pre_field_row_reads_as_notifying_and_a_write_migrates(tmp_path: Path) -> None:
    path = tmp_path / "attention.db"
    old_token = str(uuid.uuid4())
    store = AttentionStore(path)
    store.publish("session/a", old_token, "completion-old", "complete", notify=True)

    # Simulate a database written before the field existed: drop the column
    # outright, so both read paths face exactly what an old build left behind
    # (not a mocked reader, the real missing-column read).
    with sqlite3.connect(path) as conn:
        conn.execute("ALTER TABLE completions DROP COLUMN notify")

    # READ-ONLY paths must not need the column; the old row reads as
    # notifying, which was its behaviour.
    stored = AttentionStore(path)
    assert stored.state("session/a")["notify"] is True
    assert [row["notify"] for row in stored.published_since(0)] == [True]

    # A WRITE migrates (additive ALTER), backfills the old row with DEFAULT 1,
    # and lands the new explicit value.
    new_token = str(uuid.uuid4())
    migrated = stored.publish("session/a", new_token, "message-new", "complete", notify=False)
    assert migrated["notify"] is False
    with sqlite3.connect(path) as conn:
        old_value = conn.execute(
            "SELECT notify FROM completions WHERE token=?", (old_token,)
        ).fetchone()
        new_value = conn.execute(
            "SELECT notify FROM completions WHERE token=?", (new_token,)
        ).fetchone()
    assert old_value == (1,), "a pre-field row must be backfilled to notify=1"
    assert new_value == (0,)


@pytest.mark.asyncio
async def test_a_notify_false_marker_republishes_verbatim(tmp_path: Path) -> None:
    """The replay half of the policy: ``_republish_journalled_outcome`` reads
    the journal marker's stamped value verbatim, so a quiet run's marker
    (``notify: False``) re-lands as a quiet row — and a pre-field marker with
    the key ABSENT keeps its notify=1 behaviour. The markers are written
    directly (they are the exact shape ``_publish_attention_outcome``
    appends) because this cell pins the REPLAY read; the write half is every
    turn cell above."""
    from local_operator.session.attention import (
        ATTENTION_CUSTOM_TYPE,
        conversation_identity,
    )

    session = make_session(tmp_path, _complete_stream())
    try:
        identity = conversation_identity(session._transcript.directory)
        token = str(uuid.uuid4())
        await session._transcript.append_custom(
            ATTENTION_CUSTOM_TYPE,
            {
                "conversation_id": identity,
                "token": token,
                "anchor": f"completion-{token}",
                "kind": "complete",
                "cause": "",
                "reason": "",
                "notify": False,
            },
        )
        assert await session._republish_journalled_outcome() is True
        state = await session.refresh_attention()
        assert state["completion_token"] == token
        assert state["notify"] is False, "the marker's stamped value replays verbatim"
        assert state["unseen"] is True, "a republished quiet row is still unread"
    finally:
        await session.dispose()

    legacy = make_session(tmp_path / "legacy", _complete_stream())
    try:
        identity = conversation_identity(legacy._transcript.directory)
        token = str(uuid.uuid4())
        await legacy._transcript.append_custom(
            ATTENTION_CUSTOM_TYPE,
            {
                "conversation_id": identity,
                "token": token,
                "anchor": f"completion-{token}",
                "kind": "complete",
            },
        )
        assert await legacy._republish_journalled_outcome() is True
        state = await legacy.refresh_attention()
        assert state["completion_token"] == token
        assert state["notify"] is True, "an absent key keeps its pre-fix notify=1 default"
    finally:
        await legacy.dispose()


# ---------------------------------------------------------------------------
# The quiet turn (docs/design/quiet-turns.md §4): a ``no_reply`` end publishes
# nothing and notifies nobody — and the two arms that must NOT be silenced.
# ---------------------------------------------------------------------------


def _quiet_session(tmp_path, stream, **kwargs) -> Any:
    """A session whose inventory holds the REAL ``no_reply`` tool.

    Mounted by the constructor's own capability merge — NO manual
    ``refresh_tools``: the hand-splice this helper used to carry is what let
    round 1's blocker (the tool absent from every real session) ship, because
    a spliced inventory proves the tool works, never that a session has it.
    """
    session = make_session(tmp_path, stream, **kwargs)
    assert any(tool.name == "no_reply" for tool in session._tools)
    return session


def _rows(directory: Path) -> list[dict[str, Any]]:
    """Every transcript row's payload, in order."""
    path = directory / "transcript.jsonl"
    if not path.exists():
        return []
    return [json.loads(line)["payload"] for line in path.read_text().splitlines() if line]


@pytest.mark.asyncio
async def test_a_peer_only_quiet_run_publishes_nothing(tmp_path: Path) -> None:
    """A peer message answered with ``no_reply``: the end carries notify=False
    and the store gets NO completion row at all — hence no unread mark, no
    banner and no notifier call — while the transcript still holds the pair
    (the assistant call and its stamped result), which is what a viewer needs
    and what a replay must find wire-legal."""
    stream = ScriptedStream(
        [
            [
                StreamToolCallDelta(index=0, id="q1", name="no_reply", argument_delta="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ]
        ]
    )
    session = _quiet_session(tmp_path, stream)
    events: list[Any] = []
    session.subscribe(events.append)
    try:
        await session.receive_peer_message(
            "child reporting in",
            mode="mailbox",
            wake=True,
            sender={"pid": 42, "conversation_name": "child"},
        )
        await wait_for(lambda: bool(stream.requests))
        await wait_for(lambda: session._attention_run_settled)
        await wait_for(lambda: not session.is_streaming and not session._turn_lock.locked())

        assert session._run_triggers == {"internal"}, "a peer run is an internal run"
        assert session._run_input_types == {"peer_message"}, "the raw input type rides beside it"
        ends = _ends(events)
        assert len(ends) == 1
        assert ends[0].notify is False, "the one value every notifier reads"
        assert ends[0].quiet_requested and ends[0].quiet_accepted

        state = await session.refresh_attention()
        assert state["completion_token"] is None, "no completion row was published"
        assert state["unseen"] is False

        payloads = _rows(tmp_path / "sess")
        assert any(
            call.get("name") == "no_reply"
            for payload in payloads
            for call in (payload.get("tool_calls") or ())
        ), "the assistant call is persisted"
        assert any(
            ((payload.get("provider_payload") or {}).get("details") or {}).get(QUIET_TURN_KEY)
            is True
            for payload in payloads
            if payload.get("role") == "tool"
        ), "and so is its stamped result"
        marker = Transcript(tmp_path / "sess").latest_custom("completion_attention")
        assert (
            marker is not None and marker["eligible"] is False
        ), "the journal holds the eligible:false marker (what a republish boots from)"
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_user_turn_refuses_the_quiet_call_and_answers_in_text(tmp_path: Path) -> None:
    """R15a: user semantics win. The quiet call comes back as an ``is_error``
    result carrying the refusal sentence, the model writes the answer on the
    next call, and the turn notifies as any user turn does."""
    stream = ScriptedStream(
        [
            [
                StreamToolCallDelta(index=0, id="q1", name="no_reply", argument_delta="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="All good here."), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = _quiet_session(tmp_path, stream)
    events: list[Any] = []
    session.subscribe(events.append)
    try:
        await session.prompt("how are you?")

        assert len(stream.requests) == 2, "the refusal bought the answer call"
        results = [
            message
            for message in session._context.messages
            if getattr(message, "role", None) == "tool"
        ]
        assert results and results[-1].is_error
        assert "A person asked this turn" in results[-1].text
        # ``details`` is None on a plain error result, so the read must sink
        # through it rather than iterate it.
        assert QUIET_TURN_KEY not in ((results[-1].provider_payload or {}).get("details") or {})
        state = await session.refresh_attention()
        assert state["kind"] == "complete" and state["notify"] is True
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_notify_requested_wake_accepts_deliberate_no_reply_silently(
    tmp_path: Path,
) -> None:
    """Deliberate ``no_reply()`` on a ``notify=True`` wake succeeds silently with
    ``notify=False``, 0 ``attention.db`` rows, and 0 ``notifications.db`` rows."""
    from local_operator.notifications.store import NotificationStore

    stream = ScriptedStream(
        [
            [
                StreamToolCallDelta(index=0, id="q1", name="no_reply", argument_delta="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ]
        ]
    )
    session = _quiet_session(tmp_path, stream)
    session._config_dir = tmp_path / "config"
    events: list[Any] = []
    session.subscribe(events.append)
    try:
        schedule = WakeSchedule(
            id="w-notify",
            message="check build",
            next_due_at=0,
            every_ms=300_000,
            created_at=0,
            notify=True,
        )
        await session._deliver_wake(
            DueWake(schedule=schedule, occurrence=1, planned_total=1, final=False)
        )
        await wait_for(lambda: bool(stream.requests))
        await wait_for(lambda: session._attention_run_settled)

        assert len(stream.requests) == 1
        results = [
            message
            for message in session._context.messages
            if getattr(message, "role", None) == "tool"
        ]
        assert results and not results[-1].is_error
        ends = _ends(events)
        assert ends and ends[-1].notify is False
        state = await session.refresh_attention()
        assert state["completion_token"] is None
        assert NotificationStore(session._config_dir).list_items()[0] == []
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_the_refusal_rule_is_the_denylist(tmp_path: Path) -> None:
    """R4, pinned at the seam that decides it: refuse iff a person asked or an
    active runtime goal requires work — wakes (including ``notify=True``) and
    ``internal`` runs may end quietly via deliberate ``no_reply()``."""
    session = make_session(tmp_path, ScriptedStream([[StreamEndEvent(stop_reason="stop")]]))
    try:
        session._run_triggers = {"internal"}
        assert await session._quiet_end_refusal() is None

        session._run_triggers = {"user"}
        assert await session._quiet_end_refusal() == (
            "A person asked this turn; answer them in one line."
        )

        session._run_triggers = {"wake_prompt"}
        session._run_notify_requested = True
        assert await session._quiet_end_refusal() is None
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_queued_user_message_refuses_the_quiet_end(tmp_path: Path) -> None:
    """``awaiting_user`` counts too: a typed message sitting on the steering
    queue is a person waiting for an answer, and the runner must not end the
    turn silently underneath it."""
    session = make_session(tmp_path, ScriptedStream([[StreamEndEvent(stop_reason="stop")]]))
    try:
        session._run_triggers = {"wake_prompt"}
        session.steer("actually, also check staging")
        assert await session._quiet_end_refusal() == (
            "A person asked this turn; answer them in one line."
        )
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_an_incident_notice_run_may_end_quietly(tmp_path: Path) -> None:
    """R4's reach: a run opened by a ``session_incident`` notice is ``internal``
    and may end quietly — the incident's operator-visible row is already
    published, so silence about it loses nothing. This is the denylist working
    as designed, not an accident: the same call in a user run is refused."""
    stream = ScriptedStream(
        [
            [
                StreamToolCallDelta(index=0, id="q1", name="no_reply", argument_delta="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ]
        ]
    )
    session = _quiet_session(tmp_path, stream)
    events: list[Any] = []
    session.subscribe(events.append)
    try:
        await session._prompt_messages(
            [
                CustomMessage(
                    custom_type=SESSION_INCIDENT_MESSAGE_TYPE,
                    attribution="system",
                    details={"text": "[session incident] provider hiccup"},
                )
            ]
        )
        await wait_for(lambda: session._attention_run_settled)

        assert session._run_triggers == {"internal"}
        ends = _ends(events)
        assert ends and ends[-1].notify is False
        state = await session.refresh_attention()
        assert state["completion_token"] is None
    finally:
        await session.dispose()


class _FailingSecondCall(ScriptedStream):
    """The first call answers the quiet batch; every call after it fails."""

    def __call__(self, request, signal):
        if self.requests:
            self.requests.append(request)

            async def gen():
                raise ProviderError(400, "the re-entry failed")
                yield  # pragma: no cover — generator shape only

            return gen()
        return super().__call__(request, signal)


@pytest.mark.asyncio
async def test_a_quiet_batch_whose_re_entry_errors_still_notifies(tmp_path: Path) -> None:
    """REVIEW R3: the notify force is skipped for the error arm, and the case
    is reachable — a quiet batch, a todo reminder at the yield boundary
    re-enters the loop, and the re-entry's provider call fails. The run then
    ends as an error with the quiet marker still the last tool result, and
    "an error always notifies, whatever the origins were" must not be silenced
    by the earlier quiet call."""
    session_id = "quiet-reentry"
    builtin.TODO_STORE[session_id] = [{"text": "ship it", "status": "pending"}]
    stream = _FailingSecondCall(
        [
            [
                StreamToolCallDelta(index=0, id="q1", name="no_reply", argument_delta="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ]
        ]
    )
    session = _quiet_session(tmp_path, stream, session_id=session_id)
    events: list[Any] = []
    session.subscribe(events.append)
    try:
        schedule = WakeSchedule(
            id="w-quiet", message="check the build", next_due_at=0, created_at=0
        )
        await session._deliver_wake(
            DueWake(schedule=schedule, occurrence=1, planned_total=1, final=True)
        )
        await wait_for(lambda: len(stream.requests) >= 2)
        await wait_for(lambda: session._attention_run_settled)

        ends = _ends(events)
        assert ends, "the run still ends with an end event"
        end = ends[-1]
        assert (
            session._run_ended_quiet(end) is False
        ), "a retained child request marker must never override the owning error"
        assert end.quiet_accepted is False
        assert end.notify is True, "the error arm always notifies"
        state = await session.refresh_attention()
        assert state["kind"] == "error"
        assert state["notify"] is True
    finally:
        builtin.TODO_STORE.pop(session_id, None)
        await session.dispose()


@pytest.mark.asyncio
async def test_a_bridge_card_wake_ending_in_no_reply_publishes_nothing(tmp_path: Path) -> None:
    """Wake contract (2026-10-30): an agent member is woken for EVERY message
    in its conversations, and an unmentioned card tells it to end with
    ``no_reply`` when nothing is needed. That wake must raise no human
    notification. It arrives exactly as the connector delivers it — a mailbox
    peer delivery stamped ``team_bridge_message`` — so this pins that the
    peer-family quiet rule covers the bridge kind end to end, not only the
    formula."""

    from local_operator.harness.message_types import TEAM_BRIDGE_MESSAGE_TYPE

    stream = ScriptedStream(
        [
            [
                StreamToolCallDelta(index=0, id="q1", name="no_reply", argument_delta="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ]
        ]
    )
    session = _quiet_session(tmp_path, stream)
    events: list[Any] = []
    session.subscribe(events.append)
    try:
        await session.receive_peer_message(
            "Channel message · #agents · from Ada (human, same tenant)\nmention: no\n"
            "expect: weigh relevance; no_reply if nothing is needed",
            mode="mailbox",
            wake=True,
            sender={"account_id": "acc_1", "source": TEAM_BRIDGE_MESSAGE_TYPE},
            custom_type=TEAM_BRIDGE_MESSAGE_TYPE,
        )
        await wait_for(lambda: bool(stream.requests))
        await wait_for(lambda: session._attention_run_settled)
        await wait_for(lambda: not session.is_streaming and not session._turn_lock.locked())

        assert session._run_input_types == {TEAM_BRIDGE_MESSAGE_TYPE}
        ends = _ends(events)
        assert len(ends) == 1
        assert ends[0].notify is False
        state = await session.refresh_attention()
        assert state["completion_token"] is None, "no completion row, so no banner"
        assert state["unseen"] is False
    finally:
        await session.dispose()


# ---------------------------------------------------------------------------
# Case 10 — harness-injected turns (goal continuations, spooled owner chrome)
# classify as ``injected`` and stay silent by default across all surfaces.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", ["mobile", "desktop"])
async def test_goal_continuation_injected_prompt_stays_quiet_across_surfaces(
    tmp_path: Path, monkeypatch, origin: str
) -> None:
    """Routine goal continuations (``harness_injected=True``) stay silent on
    both desktop and phone regardless of which surface started the session."""
    from local_operator.session.goal_judge import goal_continuation_prompt

    lane = _open_phone_lane(monkeypatch)
    stream = _complete_stream()
    session = make_session(tmp_path, stream)
    session._conversation_driver = origin
    events: list[Any] = []
    session.subscribe(events.append)
    try:
        await session.prompt(
            goal_continuation_prompt("Review AWS cost increase"),
            harness_injected=True,
        )
        state = await session.refresh_attention()
        assert state["kind"] == "complete"
        assert state["unseen"] is True
        assert state["notify"] is False
        assert state["human_unread"] is None
        assert session._run_triggers == {"injected"}
        ends = _ends(events)
        assert len(ends) == 1
        assert ends[0].notify is False
        await _assert_completion_candidates(monkeypatch, session, False, lane=lane, origin=origin)
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("quiet_wake", False),
        ("loud_wake", True),
        ("job_result", False),
        ("peer_message", False),
        ("unknown_internal", True),
        ("untyped_internal", True),
        ("consumed_user", True),
        ("awaiting_user", True),
        ("provider_error", True),
    ],
)
async def test_injected_run_mixed_inputs_and_errors(
    tmp_path: Path, monkeypatch, case: str, expected: bool
) -> None:
    """Mixed runs with ``harness_injected=True`` preserve every notify invariant:
    quiet wakes and peer/routine internals stay quiet; loud wakes, unknown
    internals (fail-loud), real users (consumed or queued), and errors notify."""
    from local_operator.harness.types import Message
    from local_operator.harness.wake import WAKE_PROMPT_MESSAGE_TYPE
    from local_operator.session.goal_judge import goal_continuation_prompt
    from local_operator.session.session import INPUT_SURFACE_KEY

    lane = _open_phone_lane(monkeypatch)
    stream = _RoutineFailureStream([]) if case == "provider_error" else _complete_stream()
    session = make_session(tmp_path, stream)
    session._conversation_driver = "desktop"
    events: list[Any] = []
    session.subscribe(events.append)
    if case == "awaiting_user":
        original_emit = session._emit

        async def emit(event):
            if isinstance(event, AgentEndEvent):
                session._steering_queue.put_nowait(
                    Message(role="user", content=[TextContent(text="actually check us-east-1")])
                )
            await original_emit(event)

        monkeypatch.setattr(session, "_emit", emit)
    try:
        injected_msg = Message(
            role="user",
            content=[TextContent(text=goal_continuation_prompt("Review AWS cost increase"))],
            provider_payload={"harness_injected": True},
        )
        messages: list[AgentMessage] = [injected_msg]
        if case == "quiet_wake":
            messages.append(
                CustomMessage(
                    custom_type=WAKE_PROMPT_MESSAGE_TYPE,
                    attribution="user",
                    details={"wake_id": "w-quiet", "notify": False, "text": "check status"},
                )
            )
        elif case == "loud_wake":
            messages.append(
                CustomMessage(
                    custom_type=WAKE_PROMPT_MESSAGE_TYPE,
                    attribution="user",
                    details={"wake_id": "w-loud", "notify": True, "text": "alert me"},
                )
            )
        elif case in {"job_result", "peer_message", "unknown_internal"}:
            messages.append(
                CustomMessage(
                    custom_type=case,
                    attribution="system",
                    details={"text": "update"},
                )
            )
        elif case == "untyped_internal":
            # A non-user row with custom_type=None records the "" sentinel and fails loud.
            messages.append(Message(role="assistant", content=[TextContent(text="untyped")]))
        elif case == "consumed_user":
            messages.append(
                Message(
                    role="user",
                    content=[TextContent(text="check us-east-1 now")],
                    provider_payload={INPUT_SURFACE_KEY: "desktop"},
                )
            )

        await session._prompt_messages(messages)
        state = await session.refresh_attention()
        assert state["kind"] == ("error" if case == "provider_error" else "complete")
        assert state["unseen"] is True
        assert state["notify"] is expected
        assert bool(state["human_unread"]) is (case == "consumed_user")
        assert "injected" in session._run_triggers
        assert ("user" in session._run_triggers) is (case == "consumed_user")
        ends = _ends(events)
        assert len(ends) == 1
        assert ends[0].notify is expected
        await _assert_completion_candidates(
            monkeypatch, session, expected, lane=lane, origin="desktop"
        )
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_injected_run_opening_an_ask_stays_quiet_while_needs_user_is_routable(
    tmp_path: Path,
) -> None:
    """An ``ask(...)`` opened during a goal continuation keeps completion
    ``notify=False`` while stamping ``needs_user=True`` so routing still surfaces it."""
    from local_operator.notifications.routing import row_is_routable
    from local_operator.session.goal_judge import goal_continuation_prompt

    stream = ScriptedStream(
        [
            [
                StreamToolCallDelta(
                    index=0,
                    id="a1",
                    name="ask",
                    argument_delta=json.dumps(
                        {
                            "questions": [
                                {
                                    "id": "q1",
                                    "question": "Approve NAT gateway cleanup?",
                                    "options": [
                                        {"label": "yes"},
                                        {"label": "no"},
                                    ],
                                }
                            ]
                        }
                    ),
                ),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [
                StreamTextDelta(delta="no structured verdict here"),
                StreamEndEvent(stop_reason="stop"),
            ],
            [
                StreamTextDelta(delta="waiting on approval"),
                StreamEndEvent(stop_reason="stop"),
            ],
        ]
    )
    session = make_session(tmp_path, stream)

    async def _never_answered(_questions):
        return None  # pragma: no cover — queued arm enqueues without the hook

    session.set_ask_handler(_never_answered)
    events: list[Any] = []
    session.subscribe(events.append)
    try:
        await session.prompt(
            goal_continuation_prompt("Review AWS cost increase"),
            harness_injected=True,
        )
        assert session._run_triggers == {"injected"}
        ends = _ends(events)
        assert len(ends) == 1
        assert ends[0].notify is False
        assert ends[0].needs_user is True
        state = await session.refresh_attention()
        assert state["unseen"] is True
        assert state["notify"] is False
        assert state["needs_user"] is True
        assert state["human_unread"] is None
        assert row_is_routable(state) is True
        queue = session.ask_queue()
        assert queue is not None
        open_records = [record for record in queue.open_records() if record["status"] == "open"]
        assert len(open_records) == 1
        assert open_records[0]["questions"][0]["question"] == "Approve NAT gateway cleanup?"
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_injected_run_high_priority_notify_persists_inbox_while_completion_stays_quiet(
    tmp_path: Path,
) -> None:
    """Explicit ``notify(priority='high')`` during a goal continuation persists
    the inbox item on its independent path while the completion row keeps ``notify=False``."""
    from local_operator.notifications.store import NotificationStore
    from local_operator.session.goal_judge import goal_continuation_prompt

    stream = ScriptedStream(
        [
            [
                StreamToolCallDelta(
                    index=0,
                    id="n1",
                    name="notify",
                    argument_delta=json.dumps(
                        {
                            "title": "AWS cost spike identified",
                            "body": "NAT gateway spend increased 4x in us-east-1.",
                            "priority": "high",
                            "key": "aws-cost-spike",
                        }
                    ),
                ),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [
                StreamTextDelta(delta="Alerted operator about NAT gateway spike."),
                StreamEndEvent(stop_reason="stop"),
            ],
        ]
    )
    session = _quiet_session(tmp_path, stream)
    session._config_dir = tmp_path / "config"
    events: list[Any] = []
    session.subscribe(events.append)
    try:
        assert any(tool.name == "notify" for tool in session._tools)
        await session.prompt(
            goal_continuation_prompt("Review AWS cost increase"),
            harness_injected=True,
        )
        assert session._run_triggers == {"injected"}
        assert session._run_notified is True
        items, _ = NotificationStore(session._config_dir).list_items()
        assert len(items) == 1
        assert items[0]["key"] == "aws-cost-spike"
        assert items[0]["priority"] == "high"
        ends = _ends(events)
        assert len(ends) == 1
        assert ends[0].notify is False
        state = await session.refresh_attention()
        assert state["kind"] == "complete"
        assert state["unseen"] is True
        assert state["notify"] is False
        assert state["human_unread"] is None
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_queued_harness_injected_steer_never_counts_as_awaiting_user(
    tmp_path: Path, monkeypatch
) -> None:
    """A queued ``steer(..., harness_injected=True)`` is not a waiting person
    and must not flip a quiet wake, peer, or injected turn loud."""
    from local_operator.session.goal_judge import goal_continuation_prompt

    session = make_session(tmp_path, _complete_stream())
    try:
        session.steer(
            goal_continuation_prompt("Review AWS cost increase"),
            harness_injected=True,
        )
        assert session._has_awaiting_user() is False

        # Quiet wake + queued injected steer -> silent.
        session._run_triggers = {"wake_prompt"}
        session._run_input_types = set()
        session._run_notify_requested = False
        assert session._finalize_attention_notify(AgentEndEvent(messages=[])) is False

        # Peer turn + queued injected steer -> silent.
        session._run_triggers = {"internal"}
        session._run_input_types = {"peer_message"}
        assert session._finalize_attention_notify(AgentEndEvent(messages=[])) is False

        # Injected turn + queued injected steer -> silent.
        session._run_triggers = {"injected"}
        session._run_input_types = set()
        assert session._finalize_attention_notify(AgentEndEvent(messages=[])) is False

        # A real human steer queued alongside it still counts as awaiting_user.
        session.steer("actually pause and summarize")
        assert session._has_awaiting_user() is True
        assert session._finalize_attention_notify(AgentEndEvent(messages=[])) is True
    finally:
        await session.dispose()

    # End-to-end: an injected steer queued at the finalization seam stays silent.
    stream = _complete_stream()
    live = make_session(tmp_path / "live", stream)
    events: list[Any] = []
    live.subscribe(events.append)
    original_emit = live._emit

    async def emit_with_injected_steer(event):
        if isinstance(event, AgentEndEvent):
            live.steer(
                goal_continuation_prompt("Review AWS cost increase"),
                harness_injected=True,
            )
        await original_emit(event)

    monkeypatch.setattr(live, "_emit", emit_with_injected_steer)
    try:
        await live.prompt(
            goal_continuation_prompt("Review AWS cost increase"),
            harness_injected=True,
        )
        assert live._has_awaiting_user() is False
        ends = _ends(events)
        assert len(ends) == 1
        assert ends[0].notify is False
        state = await live.refresh_attention()
        assert state["notify"] is False
    finally:
        await live.dispose()


@pytest.mark.asyncio
async def test_active_goal_with_injected_prompt_uses_goal_refusal_and_keeps_wordless_stop_recovery(
    tmp_path: Path,
) -> None:
    """An active standing goal + ``harness_injected=True`` refuses ``no_reply``
    with the active-goal sentence (not the person-asked sentence), retains
    wordless-stop recovery, and still stamps ``notify=False`` on completion."""
    from local_operator.session.goal_judge import goal_continuation_prompt

    stream = ScriptedStream(
        [
            [
                StreamToolCallDelta(index=0, id="q1", name="no_reply", argument_delta="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [
                StreamTextDelta(delta="Still investigating NAT gateway logs."),
                StreamEndEvent(stop_reason="stop"),
            ],
        ]
    )
    session = _quiet_session(tmp_path, stream)
    session.arm_goal("Review AWS cost increase")
    events: list[Any] = []
    session.subscribe(events.append)
    try:
        await session.prompt(
            goal_continuation_prompt("Review AWS cost increase"),
            harness_injected=True,
        )
        assert session._run_triggers == {"injected"}
        refusal = await session._quiet_end_refusal()
        assert (
            refusal == "The active runtime goal still requires work; continue or settle that goal."
        )
        assert "A person asked this turn" not in refusal
        assert await session._silent_end_is_a_failure() is True

        # Verify the refusal actually reached the model and bought the text turn.
        assert len(stream.requests) == 2
        tool_results = [
            msg for msg in session._context.messages if getattr(msg, "role", None) == "tool"
        ]
        assert tool_results and tool_results[-1].is_error
        assert "active runtime goal" in tool_results[-1].text
        assert "A person asked this turn" not in tool_results[-1].text

        ends = _ends(events)
        assert len(ends) == 1
        assert ends[0].notify is False
        state = await session.refresh_attention()
        assert state["kind"] == "complete"
        assert state["unseen"] is True
        assert state["notify"] is False
        assert state["human_unread"] is None

        # Once the goal settles, the injected run is no longer held by a fake "user" trigger.
        session.mark_goal_done()
        assert await session._quiet_end_refusal() is None
        assert await session._silent_end_is_a_failure() is False
    finally:
        await session.dispose()
