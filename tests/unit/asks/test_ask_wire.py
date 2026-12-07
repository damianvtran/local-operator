"""The A2 WIRE: presence, the fold's rows, the legacy mirror, the aggregate view.

Design ``docs/design/ask-nonblocking.md`` §4 (the frozen wire and the N2/N3
rules) and §7's A2 cell. The property every test here defends is the same one
stated twice in the design: **presence is the capability proxy**. While
``asks.policy.NONBLOCKING_ASK`` is off, the ask fields must be ABSENT from the
frontend state, the projection and the list rows — exactly as an old core omits
them — because a client that saw the field would take the queued path against a
backend that still blocks.

The queue itself is faked only where the wire meets it (a session exposing
``ask_queue()``), and the queue in those fakes is the REAL ``AskQueue``: the
fold, the cap and the ordering under test are A1's, and a stub that reimplemented
them would test the stub.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from starlette.testclient import TestClient

from local_operator.asks import policy, store
from local_operator.asks.queue import AskQueue
from local_operator.asks.render import mirror_card
from local_operator.mobile.projection import ProjectionFold, fold_messages_to_entries
from local_operator.mobile.types import (
    PendingAskWire,
    SessionProjection,
    _projection_from_json,
    ask_mirror_request,
)
from local_operator.session.frontend_state import (
    FrontendSessionState,
    PendingAskState,
    ask_wire,
)

BASE = 1_700_000_000_000


class FakeTranscript:
    def __init__(self) -> None:
        self.ids: set[str] = set()

    def has_entry(self, entry_id: str) -> bool:
        return entry_id in self.ids


class FakeSession:
    """A session double exposing exactly what the wire path reads.

    ``ask_queue`` is a CALLABLE returning the real queue — the same shape
    ``Session.ask_queue`` has — so the flag gate and the "no host" gate are
    exercised as the production code spells them.
    """

    def __init__(self, queue: AskQueue | None) -> None:
        self.transcript = FakeTranscript()
        self._queue = queue
        self.batches: list[list[Any]] = []
        self.state: list[tuple[Any, Any]] = []
        self.spawned: list[Any] = []

    def ask_queue(self) -> AskQueue | None:
        return self._queue

    def ask_reach(self) -> list[str]:
        return []

    def publish_ask_state(self) -> None:
        self.state.append(ask_wire(self))

    def _spawn_background(self, coro: Any) -> Any:
        """Record-and-close, rather than schedule.

        The queue schedules a reconcile on every terminal transition; a double
        that really ran it would leave a live task behind on the loop the test
        then closes (and a warning at interpreter shutdown that the next reader
        has to explain). The mirror test drives ``reconcile_asks`` itself, so
        nothing here depends on the scheduled copy having run.
        """
        self.spawned.append(coro)
        close = getattr(coro, "close", None)
        if callable(close):
            close()
        return None

    async def deliver_ask_messages(self, messages: Any) -> None:
        self.batches.append(list(messages))
        for message in messages:
            self.transcript.ids.add(message.id)


def _questions(
    count: int = 1, *, text: str = "Which one?", secret: bool = False
) -> list[dict[str, Any]]:
    return [
        {
            "id": f"key-{index}" if secret else f"q{index}",
            "question": f"{text} ({index})" if count > 1 else text,
            "options": [] if secret else [{"label": "yes"}, {"label": "no"}],
            "multi": False,
            "secret": secret,
            "persist": False,
            "recommended": None,
        }
        for index in range(count)
    ]


def _queue(tmp_path: Path, session: FakeSession, now: int = BASE) -> AskQueue:
    return AskQueue(session, config_dir=tmp_path, session_id="s1", clock=lambda: now)


def _live_session(tmp_path: Path, now: int = BASE) -> tuple[FakeSession, AskQueue]:
    """A session with a real queue that samples the clock the test moves."""
    clock = {"now": now}
    session = FakeSession(None)
    queue = AskQueue(session, config_dir=tmp_path, session_id="s1", clock=lambda: clock["now"])
    session._queue = queue
    setattr(queue, "_test_clock", clock)
    return session, queue


# ---------------------------------------------------------------------------
# N2 — presence is the capability proxy
# ---------------------------------------------------------------------------


def test_the_frontend_state_omits_the_ask_fields_while_dark() -> None:
    """Flag off ⇒ the keys are ABSENT from the serialized state, not empty.

    The whole A2→F rollout rests on this: the field would otherwise ship while
    the server default was still blocking, and a new client would take the
    queued path against a blocking backend. All THREE keys go together — the
    rows, the tally and the truncation flag — because the pair's presence is
    the capability read (the WIRE FIX).
    """
    state = FrontendSessionState(session_id="s1", epoch="e")
    payload = state.model_dump(mode="json")
    assert "asks" not in payload
    assert "asks_open" not in payload
    assert "asks_truncated" not in payload


def test_the_frontend_state_publishes_a_live_empty_tally() -> None:
    """Live-but-empty ⇒ ``asks_open: 0`` present, rows absent (the WIRE FIX).

    The desktop live-trace companion (local-operator-ui#860) reads exactly this
    shape: the tally's presence is how a surface tells a live queued engine
    from a blocking one when there is nothing waiting to show.
    """
    state = FrontendSessionState(session_id="s1", epoch="e", asks_open=0)
    payload = state.model_dump(mode="json")
    assert "asks" not in payload
    assert payload["asks_open"] == 0
    assert "asks_truncated" not in payload


def test_the_frontend_state_publishes_them_once_live() -> None:
    state = FrontendSessionState(
        session_id="s1",
        epoch="e",
        asks=[PendingAskState(ask_id="a-1", status="open")],
        asks_open=1,
    )
    payload = state.model_dump(mode="json")
    assert payload["asks"][0]["ask_id"] == "a-1"
    assert payload["asks_open"] == 1


def test_the_projection_omits_them_while_dark_and_publishes_when_live() -> None:
    projection = SessionProjection(session_id="s1", pid=1, kind="daemon")
    assert "asks" not in projection.to_json()
    assert "asks_open" not in projection.to_json()
    projection.asks = [PendingAskWire(ask_id="a-1", status="open")]
    projection.asks_open = 1
    payload = projection.to_json()
    assert payload["asks"][0]["ask_id"] == "a-1"
    assert payload["asks_open"] == 1


def test_ask_wire_is_absence_without_a_queue(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No queue (flag off, or a host with no ask surface) ⇒ ``(None, None)``."""
    monkeypatch.setattr(policy, "NONBLOCKING_ASK", True)
    assert ask_wire(FakeSession(None)) == (None, None)

    monkeypatch.setattr(policy, "NONBLOCKING_ASK", False)
    session, _queue_ = _live_session(tmp_path)
    assert ask_wire(session) == (None, None)


def test_ask_wire_reports_the_fold_and_the_outstanding_count(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(policy, "NONBLOCKING_ASK", True)
    session, queue = _live_session(tmp_path)
    queue.enqueue(_questions(), 600)
    queue.enqueue(_questions(text="Another?"), 600)
    rows, outstanding = ask_wire(session)
    assert rows is not None and outstanding == 2
    assert [row["status"] for row in rows] == ["open", "open"]
    assert all("ask_id" in row for row in rows)
    # The full question rides (options and flags included), because a surface
    # that can only see an id cannot draw a picker.
    assert rows[0]["questions"][0]["options"][0]["label"] == "yes"


def test_native_bridge_requests_stay_in_the_inbox_not_the_conversation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from local_operator.browser_bridge.site_approval import site_ask_question
    from local_operator.team_bridge.approvals import bridge_asks_by_message
    from local_operator.team_bridge.ask_issuance import bridge_scope_digest
    from local_operator.team_bridge.asks_bridge import enqueue_bridge_request_ask

    monkeypatch.setattr(policy, "NONBLOCKING_ASK", True)
    session, queue = _live_session(tmp_path, now=store.now_ms())
    message_id = "bmsg_screened"
    scope = {"kind": "bridge", "message_id": message_id, "delivery_ref": "dref_screened"}
    receipt = enqueue_bridge_request_ask(
        queue,
        message_id=message_id,
        sender="Teammate",
        excerpt="Please review this request",
        scope=scope,
        issuance_key="iss_screened",
        fingerprint=bridge_scope_digest(scope),
    )
    assert receipt["ok"], receipt
    inbox = bridge_asks_by_message(tmp_path)[message_id]
    assert inbox.status == "open"
    assert [row["ask_id"] for row in queue.projection()] == [inbox.ask_id]
    projection = SessionProjection(session_id="s1", pid=1, kind="daemon")
    fold = ProjectionFold(projection)
    fold.set_asks(*ask_wire(session))
    assert projection.asks is None and projection.asks_open == 0
    assert projection.pending is None

    ordinary = queue.enqueue(_questions(), 600)
    assert ordinary["ok"], ordinary
    fold.set_asks(*ask_wire(session))
    assert projection.asks_open == 1
    assert projection.pending is not None
    ordinary_id = ordinary["details"]["ask_id"]
    assert projection.pending.request_id == store.mirror_request_id(ordinary_id, 0)

    site_question = site_ask_question(
        origin="https://example.com",
        node_name="QA node",
        node_device_id="node_qa",
        entry_id="site_qa",
    )
    site = queue.enqueue([site_question], 600)
    assert site["ok"], site
    # The bridge request was inserted first at the same clock tick and would
    # displace a conversation row if excluded only after the cap.
    monkeypatch.setattr(policy, "PROJECTION_CAP", 2)
    assert queue.projection()[0]["ask_id"] == inbox.ask_id
    rows, outstanding = ask_wire(session)
    assert rows is not None and outstanding == 2
    assert [row["ask_id"] for row in rows] == [
        ordinary_id,
        site["details"]["ask_id"],
    ]
    assert rows[1]["questions"][0]["question_id"] == site_question["question_id"]
    fold.set_asks(rows, outstanding)
    assert projection.asks_open == 2
    queue.decline(ordinary_id, by="test")
    fold.set_asks(*ask_wire(session))
    assert projection.asks_open == 1
    assert projection.pending is not None
    assert projection.pending.request_id == store.mirror_request_id(site["details"]["ask_id"], 0)
    assert bridge_asks_by_message(tmp_path)[message_id] == inbox


def test_ask_wire_preserves_legacy_projection_keywords(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class LegacyQueue:
        def lapsed_visible_ms(self) -> int:
            return 1

        def projection(
            self, *, drafts: bool = False, lapsed_visible_ms: int = store.DEFAULT_LAPSED_VISIBLE_MS
        ) -> list[dict[str, Any]]:
            assert (drafts, lapsed_visible_ms) == (True, 1)
            return [
                {"ask_id": "a-ordinary", "status": store.STATUS_OPEN},
                {
                    "ask_id": "a-bridge",
                    "status": store.STATUS_OPEN,
                    "questions": [{"question_id": "bmsg_test", "bridge": {"kind": "bridge"}}],
                },
            ]

    monkeypatch.setattr(policy, "NONBLOCKING_ASK", True)
    rows, outstanding = ask_wire(SimpleNamespace(ask_queue=LegacyQueue))
    assert rows == [{"ask_id": "a-ordinary", "status": store.STATUS_OPEN}]
    assert outstanding == 1


def test_ask_wire_on_a_live_empty_queue_publishes_only_the_tally(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Live-but-empty ⇒ ``(None, 0)`` — rows absent, the tally present.

    THE WIRE FIX (cross-repo contract with the desktop live-trace companion):
    the capability proxy is the presence of ``asks`` OR ``asks_open``, so a live
    queued engine with nothing to fold publishes a present ``0`` rather than the
    dark runtime's ``(None, None)``. The rows stay absent — old clients read
    only ``asks`` and keep seeing today's view.
    """
    monkeypatch.setattr(policy, "NONBLOCKING_ASK", True)
    session, _queue_ = _live_session(tmp_path)
    assert ask_wire(session) == (None, 0)

    # And the settled-row fold keeps the rows arm: one declined ask means a list
    # is carried (with a tally of 0 outstanding), not the empty shape.
    session, queue = _live_session(tmp_path)
    outcome = queue.enqueue(_questions(), None)
    queue.decline(str(outcome["details"]["ask_id"]), by="test")
    rows, outstanding = ask_wire(session)
    assert rows is not None and outstanding == 0


async def _noop_hook(questions: list[Any]) -> dict[str, list[str]] | None:
    return {questions[0].id: ["Ship it"]}


def test_the_real_publish_path_carries_a_live_empty_tally(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The FULL publisher: a real Session's ``publish_ask_state`` rides the
    WIRE FIX through the store's own ``mutate`` — no hand-setting of the field,
    so a serializer or validation regression cannot hide behind the fake.

    The queue is real (built by ``Session.ask_queue`` under the isolated
    config dir); the session's ``frontend_state`` is what every wire surface
    reads off the store, and it must carry a present ``asks_open: 0`` with no
    rows."""
    from tests.unit.session.test_aside import RecordingStream, make_session

    monkeypatch.setattr(policy, "NONBLOCKING_ASK", True)
    session = make_session(tmp_path, RecordingStream())
    session.set_ask_handler(_noop_hook)  # type: ignore[arg-type]

    async def _drive() -> dict[str, Any]:
        try:
            assert session.ask_queue() is not None
            session.publish_ask_state()
            return session.frontend_state.model_dump(mode="json")
        finally:
            await session.dispose()

    payload = asyncio.run(_drive())
    assert "asks" not in payload
    assert payload["asks_open"] == 0


def test_a_timed_out_ask_leaves_the_tally_and_still_takes_a_late_answer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """#2388: a timed-out ask is SETTLED — the agent was told and moved on.

    The row stays on the wire (a settled receipt the user can dismiss) with its
    timeout notice delivered, but ``asks_open`` no longer counts it, so no
    surface says a question is waiting. The queue still takes a late answer and
    attributes it (``late``); no surface offers one (D10, #2481).
    """
    monkeypatch.setattr(policy, "NONBLOCKING_ASK", True)
    clock = {"now": BASE}
    session = FakeSession(None)
    queue = AskQueue(session, config_dir=tmp_path, session_id="s1", clock=lambda: clock["now"])
    session._queue = queue
    ask_id = queue.enqueue(_questions(), 600)["details"]["ask_id"]

    clock["now"] += 600_001  # past the deadline, inside the 7-day late window
    # Settling it must not cost the agent its notice: reconcile still writes the
    # deadline row, and that row is the only one the status requires.
    assert asyncio.run(queue.reconcile(clock["now"])) == [store.timeout_row_id(ask_id)]
    record = queue.find(ask_id)
    assert record is not None
    assert store.expected_row_ids(record) == [store.timeout_row_id(ask_id)]
    rows, outstanding = ask_wire(session)
    assert rows is not None
    assert [row["status"] for row in rows] == ["timed_out"]
    assert rows[0]["delivered"] is True
    assert outstanding == 0, "a timed-out ask is settled, not waiting on the user"

    assert queue.respond(ask_id, {"q0": ["late answer"]}, by="phone")["ok"] is True
    rows, outstanding = ask_wire(session)
    assert rows is not None
    assert outstanding == 0, "an answered-late ask is settled"
    assert [row["status"] for row in rows] == ["late"]


def test_the_queue_publishes_through_the_session_on_every_change(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The queue's own change path is what makes the wire move without a refresh."""
    monkeypatch.setattr(policy, "NONBLOCKING_ASK", True)
    session, queue = _live_session(tmp_path)
    outcome = queue.enqueue(_questions(), None)
    assert outcome["ok"] is True
    assert session.state, "enqueue must publish the ask state"
    rows, opens = session.state[-1]
    assert opens == 1
    queue.decline(str(outcome["details"]["ask_id"]), by="test")
    rows, opens = session.state[-1]
    assert opens == 0 and rows[0]["status"] == "declined"


# ---------------------------------------------------------------------------
# the fold's ordering and cap (the frozen wire shape's own rules)
# ---------------------------------------------------------------------------


def test_open_asks_come_first_and_newest_first(tmp_path: Path) -> None:
    session, queue = _live_session(tmp_path)
    clock = getattr(queue, "_test_clock")
    first = queue.enqueue(_questions(text="first"), None)["details"]["ask_id"]
    clock["now"] += 1000
    second = queue.enqueue(_questions(text="second"), None)["details"]["ask_id"]
    clock["now"] += 1000
    queue.decline(first, by="test")
    rows = queue.projection()
    # The OPEN one leads, even though the declined one is older; among equals
    # (and within each status) the newest leads.
    assert [row["ask_id"] for row in rows] == [second, first]


def test_the_projection_is_capped_at_the_frozen_twenty(tmp_path: Path) -> None:
    """The wire list is ``PROJECTION_CAP`` rows, newest first, open ones in front.

    Written straight to the LOG rather than through ``enqueue``: the enqueue path
    refuses past ``OPEN_ASK_CAP`` (8) opens, so a 20-row list is only reachable
    once earlier asks have settled — which is exactly the state the cap exists
    for (a week of questions, most of them answered).
    """
    session, queue = _live_session(tmp_path)
    session._queue = queue
    for index in range(policy.PROJECTION_CAP + 5):
        ask_id = f"a-{index:02d}"
        at = BASE + index * 1000
        store.append_event(
            queue.session_dir,
            {
                "v": store.EVENT_SCHEMA,
                "kind": store.EVENT_QUEUED,
                "at": at,
                "ask_id": ask_id,
                "created_at": at,
                "expires_at": at + 3_600_000,
                "timeout_s": 3600,
                "urgent": False,
                "questions": _questions(text=f"ask {index}"),
            },
        )
        store.append_event(
            queue.session_dir,
            {
                "v": store.EVENT_SCHEMA,
                "kind": store.EVENT_DECLINED,
                "at": at + 10,
                "ask_id": ask_id,
                "by": {"surface": "test"},
            },
        )
    # One OPEN ask, the OLDEST of the settled batch: it must lead the list even
    # though it is the least recent, because "open first" is the ordering rule.
    store.append_event(
        queue.session_dir,
        {
            "v": store.EVENT_SCHEMA,
            "kind": store.EVENT_QUEUED,
            "at": BASE + 900,
            "ask_id": "a-open",
            "created_at": BASE + 900,
            "expires_at": BASE + 3_600_000,
            "timeout_s": 3600,
            "urgent": False,
            "questions": _questions(text="still open"),
        },
    )
    rows = queue.projection()
    assert len(rows) == policy.PROJECTION_CAP
    assert rows[0]["ask_id"] == "a-open" and rows[0]["status"] == "open"
    assert [row["ask_id"] for row in rows[1:4]] == ["a-24", "a-23", "a-22"]


# ---------------------------------------------------------------------------
# the legacy mirror (§4): one card, three publishers, one spelling
# ---------------------------------------------------------------------------


def test_the_mirror_card_is_the_oldest_open_ask(tmp_path: Path) -> None:
    session, queue = _live_session(tmp_path)
    clock = getattr(queue, "_test_clock")
    first = queue.enqueue(_questions(text="oldest"), None)["details"]["ask_id"]
    clock["now"] += 1000
    queue.enqueue(_questions(text="newest"), None)
    card = mirror_card(queue.projection())
    assert card is not None
    assert card["ask_id"] == first
    assert card["request_id"] == store.mirror_request_id(first, 0)
    assert card["title"] == "oldest"


def test_the_mirror_card_is_none_when_nothing_is_open(tmp_path: Path) -> None:
    session, queue = _live_session(tmp_path)
    ask_id = queue.enqueue(_questions(), None)["details"]["ask_id"]
    queue.decline(ask_id, by="test")
    assert mirror_card(queue.projection()) is None


def test_the_fold_fronts_the_mirrored_card_and_keeps_pending_count_approvals(
    tmp_path: Path,
) -> None:
    """Publisher 3 (``_sync_pending``): the phone's card, and the count rule."""
    projection = SessionProjection(session_id="s1", pid=1, kind="daemon")
    fold = ProjectionFold(projection)
    fold.set_asks(
        [
            {
                "ask_id": "a-9",
                "status": "open",
                "created_at": 5,
                "questions": [
                    {"id": "q0", "question": "Which env?", "options": [{"label": "stg"}]}
                ],
            }
        ],
        1,
    )
    assert projection.pending is not None
    assert projection.pending.request_id == "a-9.0"
    assert projection.pending.kind == "ask"
    assert projection.pending.title == "Which env?"
    assert projection.pending.question_total == 1
    # ``pending_count`` stays the APPROVAL queue's length: an open ask is not a
    # blocking gate, and a badge that counted it would tell the user an approval
    # was waiting when the agent had merely asked.
    assert projection.pending_count == 0
    assert projection.asks_open == 1


def test_a_dismissed_row_keeps_its_reason_on_the_phone_wire() -> None:
    """SA-D8 (design §17): the projection filters a row against its dataclass.

    ``ProjectionFold.set_asks`` keeps only the keys ``PendingAskWire`` declares,
    so a field missing from that model is a field the phone never receives,
    whatever the runtime published. The pair is on a DISMISSED row and nowhere
    else, which is what keeps the change additive.
    """
    projection = SessionProjection(session_id="s1", pid=1, kind="daemon")
    fold = ProjectionFold(projection)
    fold.set_asks(
        [
            {
                "ask_id": "a-9",
                "status": "dismissed",
                "created_at": 5,
                "expires_at": 10,
                "questions": [],
                "dismissed_at": 123,
                "dismissed_reason": "answered_in_chat",
            }
        ],
        0,
    )
    rows = projection.asks
    assert rows is not None
    (row,) = rows
    assert row.to_json()["dismissed_at"] == 123
    assert row.to_json()["dismissed_reason"] == "answered_in_chat"
    # A settled ask offers nothing to answer, so the legacy mirror stays clear.
    assert projection.pending is None
    assert projection.asks_open == 0

    fold.set_asks([{"ask_id": "a-9", "status": "open", "created_at": 5, "questions": []}], 1)
    open_rows = projection.asks
    assert open_rows is not None
    open_row = open_rows[0].to_json()
    assert "dismissed_at" not in open_row
    assert "dismissed_reason" not in open_row


def test_the_mirror_ignores_a_timed_out_ask(tmp_path: Path) -> None:
    """A dead ask must not be painted as "waiting for you" (§4)."""
    projection = SessionProjection(session_id="s1", pid=1, kind="daemon")
    fold = ProjectionFold(projection)
    fold.set_asks([{"ask_id": "a-9", "status": "timed_out", "created_at": 5, "questions": []}], 0)
    assert projection.pending is None


def test_absence_clears_the_mirror_without_a_false_count() -> None:
    projection = SessionProjection(session_id="s1", pid=1, kind="daemon")
    fold = ProjectionFold(projection)
    fold.set_asks([{"ask_id": "a-9", "status": "open", "created_at": 5, "questions": []}], 1)
    fold.set_asks(None, None)
    assert projection.asks is None and projection.asks_open is None
    assert projection.pending is None


def test_a_live_empty_queue_keeps_the_tally_and_clears_the_mirror() -> None:
    """``(None, 0)`` is LIVE-but-empty (the WIRE FIX): the tally rides as the
    capability signal and the legacy mirror clears; only ``(None, None)`` — a
    runtime that cannot say — clears the tally too, which the sibling above
    pins."""
    projection = SessionProjection(session_id="s1", pid=1, kind="daemon")
    fold = ProjectionFold(projection)
    fold.set_asks([{"ask_id": "a-9", "status": "open", "created_at": 5, "questions": []}], 1)
    fold.set_asks(None, 0)
    assert projection.asks is None
    assert projection.asks_open == 0, "a live empty queue keeps its tally"
    assert projection.pending is None
    payload = projection.to_json()
    assert "asks" not in payload
    assert payload["asks_open"] == 0, "0 is a value, and it survives to_json"


def test_the_mirrored_request_id_maps_back_to_the_queue() -> None:
    """The one spelling, both directions — a drift here loses old clients' taps."""
    assert store.parse_mirror_request_id(store.mirror_request_id("a-3f9c", 2)) == ("a-3f9c", 2)
    # Everything that is NOT a mirrored id, including a live picker's hex token
    # and an approval's id, must fall through to the blocking path.
    assert store.parse_mirror_request_id("9f1c2ab3") is None
    assert store.parse_mirror_request_id("a-3f9c") is None
    assert store.parse_mirror_request_id("a-3f9c.x") is None
    assert store.parse_mirror_request_id("") is None


def test_the_mirror_helper_builds_the_card_the_old_client_answers() -> None:
    card = mirror_card(
        [
            {
                "ask_id": "a-3f9c",
                "status": "open",
                "created_at": 7,
                "questions": [
                    {
                        "id": "q0",
                        "question": "Deploy where?",
                        "options": [{"label": "stg"}, {"label": "prod", "description": "careful"}],
                    }
                ],
            }
        ]
    )
    request = ask_mirror_request(card or {})
    assert request.request_id == "a-3f9c.0"
    assert request.kind == "ask"
    assert [option.label for option in request.options] == ["stg", "prod"]
    assert request.options[1].description == "careful"


# ---------------------------------------------------------------------------
# the skew matrix (§4/§7) — both directions, exercised for real
# ---------------------------------------------------------------------------


def test_an_old_core_gives_a_new_client_nothing_to_render() -> None:
    """old core + new client: no ``asks`` key ⇒ absence ⇒ today's view."""
    projection = _projection_from_json(
        {"session_id": "s1", "pid": 0, "kind": "daemon", "pending_kind": "approval"},
        _record(),
    )
    assert projection.asks is None
    assert projection.asks_open is None
    assert "asks" not in projection.to_json()


def test_a_new_core_reaches_an_old_client_through_the_mirror() -> None:
    """new core + old client: the legacy ``pending`` card still answers."""
    projection = SessionProjection(session_id="s1", pid=1, kind="daemon")
    ProjectionFold(projection).set_asks(
        [{"ask_id": "a-1", "status": "open", "created_at": 1, "questions": _questions()}], 1
    )
    payload = projection.to_json()
    assert payload["pending"]["kind"] == "ask"
    assert payload["pending"]["request_id"] == "a-1.0"
    # The old client's answer path reads ``pending.request_id`` and sends
    # ``ask_answer``; the synthetic id is what the runtime maps onto the queue.
    assert store.parse_mirror_request_id(payload["pending"]["request_id"]) == ("a-1", 0)


def test_the_mirrored_answer_resolves_onto_the_queue(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The runtime's ``ask_answer`` half of the skew matrix, exercised for real.

    ``ServingSessionHandle._mirror_ask_answer`` is called with a session double
    that owns a REAL queue: the mapped answer must land as an ``answered`` event
    on the log, under the QUESTION id the harness asked with rather than the
    synthetic request id the old client echoed back.
    """
    from local_operator.session.runtime.serving import ServingSessionHandle

    monkeypatch.setattr(policy, "NONBLOCKING_ASK", True)
    session, queue = _live_session(tmp_path)
    outcome = queue.enqueue(_questions(text="Deploy where?"), None)
    ask_id = outcome["details"]["ask_id"]

    def _respond(ask: str, answers: Any, by: str = "unknown") -> Any:
        return queue.respond(ask, answers, by=by)

    def _decline(ask: str, by: str = "unknown") -> Any:
        return queue.decline(ask, by=by)

    def _answer_one(ask: str, key: str, values: Any, by: str = "unknown") -> Any:
        return queue.answer_one(ask, key, values, by=by)

    session.respond_ask = _respond  # type: ignore[attr-defined]
    session.decline_ask = _decline  # type: ignore[attr-defined]
    session.answer_ask_question = _answer_one  # type: ignore[attr-defined]

    class _Handle:
        _session = session

    async def _reconcile(now: int | None = None) -> None:
        await queue.reconcile(now)

    session.reconcile_asks = _reconcile  # type: ignore[attr-defined]

    async def _drive() -> str | None:
        detail = await ServingSessionHandle._mirror_ask_answer(
            cast(Any, _Handle()), store.mirror_request_id(ask_id, 0), "yes"
        )
        return detail

    detail = asyncio.run(_drive())
    assert detail == "answered"
    events = store.read_events(queue.session_dir)
    answered = [event for event in events if event["kind"] == store.EVENT_ANSWERED]
    assert len(answered) == 1
    assert answered[0]["answers"] == {"q0": ["yes"]}
    record = queue.find(ask_id)
    assert record is not None and record["status"] == "answered"


def test_a_non_mirrored_request_id_is_left_to_the_blocking_path() -> None:
    """``None`` ⇒ the caller's picker/approval logic runs, untouched."""
    from local_operator.session.runtime.serving import ServingSessionHandle

    class _Handle:
        _session = None  # type: ignore[assignment]

    assert (
        asyncio.run(
            ServingSessionHandle._mirror_ask_answer(cast(Any, _Handle()), "not-an-ask", "yes")
        )
        is None
    )


# ---------------------------------------------------------------------------
# the fold's rows (§4: EntryKind ask_response / ask_timeout)
# ---------------------------------------------------------------------------


def test_the_timeout_row_carries_the_frozen_details() -> None:
    from local_operator.harness.message_types import ASK_TIMEOUT_MESSAGE_TYPE
    from local_operator.harness.types import CustomMessage

    message = CustomMessage(
        custom_type=ASK_TIMEOUT_MESSAGE_TYPE,
        id="ask-timeout-a-1",
        details={
            "ask_id": "a-1",
            "status": "timed_out",
            "waited_s": 600,
            "urgent": True,
            "lapsed_while_stopped": True,
            "questions": _questions(text="Which region?"),
            "text": "the model's own notice",
        },
    )
    rows = fold_messages_to_entries([message])
    assert len(rows) == 1
    assert rows[0].kind == "ask_timeout"
    assert rows[0].details["ask_id"] == "a-1"
    assert rows[0].details["status"] == "timed_out"
    assert rows[0].details["waited_s"] == 600
    assert rows[0].details["urgent"] is True
    assert rows[0].details["lapsed_while_stopped"] is True
    assert rows[0].details["questions"] == [{"question": "Which region?"}]
    assert rows[0].details["severity"] == "warning"
    assert rows[0].details["text"] == "the model's own notice"

    # Legacy timeout rows without `questions` or `lapsed_while_stopped` default cleanly.
    legacy = CustomMessage(
        custom_type=ASK_TIMEOUT_MESSAGE_TYPE,
        id="ask-timeout-a-2",
        details={
            "ask_id": "a-2",
            "status": "timed_out",
            "waited_s": 300,
            "urgent": False,
            "text": "legacy timeout",
        },
    )
    legacy_rows = fold_messages_to_entries([legacy])
    assert len(legacy_rows) == 1
    assert legacy_rows[0].details["questions"] == []
    assert legacy_rows[0].details["lapsed_while_stopped"] is False


@pytest.mark.parametrize("case", ["public", "secret-first", "secret-last", "bridge", "site"])
def test_the_real_deadline_projects_only_display_safe_questions(case: str) -> None:
    from local_operator.browser_bridge.site_approval import site_ask_question
    from local_operator.harness.rows import is_bridge_ask_question
    from local_operator.harness.types import (
        Content,
        Message,
        TextContent,
        ToolCall,
        ToolExecutionEndEvent,
        ToolExecutionStartEvent,
        ToolResult,
    )
    from local_operator.mobile.daemon import MobileDaemon, build_app
    from local_operator.paths import config_dir
    from local_operator.session.transcript import TRANSCRIPT_FILENAME, Transcript
    from local_operator.team_bridge.asks_bridge import enqueue_bridge_request_ask

    # The queue, durable journal and authenticated Relay read are real. Only
    # delivery to a provider is doubled; the timeout content comes from reconcile.
    root = config_dir()
    session, queue = _live_session(root)
    call_id = "call-test-deadline"
    public = _questions(text="Which QA region?")[0]
    hidden_markers: list[str] = []
    if case == "bridge":
        hidden_markers = ["Synthetic external words", "test-scope-generation"]
        result = enqueue_bridge_request_ask(
            queue,
            message_id="test-bridge-request",
            sender="Synthetic reviewer (Fixture Org)",
            excerpt=hidden_markers[0],
            scope={"generation": hidden_markers[1]},
            timeout_raw="2m",
        )
    else:
        questions = [public]
        if case.startswith("secret-"):
            secret = _questions(text="Synthetic secret prompt", secret=True)[0]
            questions.insert(0 if case == "secret-first" else 1, secret)
            hidden_markers = [public["question"], secret["question"]]
        elif case == "site":
            questions = [
                site_ask_question(
                    origin="https://fixture.example",
                    node_name="Synthetic runner",
                    node_device_id="test-node",
                    entry_id="test-site-entry",
                )
            ]
        result = queue.enqueue(questions, "2m", tool_call_id=call_id)
    assert result["ok"]
    ask_id = result["details"]["ask_id"]
    record = queue.find(ask_id)
    assert record is not None
    clock = getattr(queue, "_test_clock")
    clock["now"] = record["expires_at"] + 1

    directory = root / "sessions" / "s1"
    transcript = Transcript(directory)
    # Exercise the matching receipt projection too, including when an older
    # producer put a structured Bridge or site question on an Ask tool call.
    call_args = {
        "questions": [
            {key: q[key] for key in ("id", "question", "secret", "question_id") if q.get(key)}
            for q in record["questions"]
        ]
    }
    output: list[Content] = [TextContent(text="Queued QA ask.")]

    async def persist() -> None:
        assert await queue.reconcile() == [store.timeout_row_id(ask_id)]
        assert await queue.reconcile() == []
        (batch,) = session.batches
        await transcript.append_messages(
            [
                Message.user("Synthetic request"),
                Message.assistant(
                    tool_calls=[ToolCall(id=call_id, name="ask", arguments=call_args)],
                    stop_reason="toolUse",
                ),
                Message(role="tool", tool_call_id=call_id, tool_name="ask", content=output),
            ]
        )
        await transcript.append_messages(batch)
        await transcript.append_message(Message.assistant("Moving on.", stop_reason="stop"))

    try:
        asyncio.run(persist())
    finally:
        transcript.close()

    (timeout,) = session.batches[0]
    journal = [
        json.loads(line) for line in (directory / TRANSCRIPT_FILENAME).read_text().splitlines()
    ]
    (saved,) = [entry["payload"]["details"] for entry in journal if entry["id"] == timeout.id]
    assert saved["questions"] == record["questions"] and saved["questions"]
    assert is_bridge_ask_question(saved["questions"][0]) is (case == "bridge")
    if case == "site":
        assert saved["questions"][0]["site"]["origin"] == "https://fixture.example"
    if case == "bridge":
        assert saved["questions"][0]["bridge"]["generation"] == hidden_markers[1]

    app = build_app(MobileDaemon(port=0, password="test-only"))
    with TestClient(app, follow_redirects=False) as client:
        route = "/api/sessions/s1/history"
        assert client.get(route).status_code == 401
        assert client.post("/login", data={"password": "test-only"}).status_code in (200, 303)
        response = client.get(route)
        assert response.status_code == 200
    entries = response.json()["entries"]
    (wire,) = [entry for entry in entries if entry["id"] == timeout.id]
    assert wire["kind"] == "ask_timeout"
    assert wire["details"]["severity"] == "warning"
    assert wire["details"]["text"] == saved["text"]
    assert wire["details"]["lapsed_while_stopped"] is False
    assert all(marker not in json.dumps(wire) for marker in hidden_markers)
    expected = [] if hidden_markers else [{"question": saved["questions"][0]["question"]}]
    assert wire["details"]["questions"] == expected
    fold = ProjectionFold(SessionProjection(session_id="s1", pid=1))
    fold.fold_history([timeout])
    assert fold.projection.transcript[0].to_json() == wire
    assert [entry["kind"] for entry in entries] == ["user", "tool", "ask_timeout", "assistant"]
    call = entries[1]
    assert call["tool_state"] == "done"
    summary = "ask" if hidden_markers else "Which QA region?"
    if case == "site":
        summary = "Allow https://fixture.example on Synthetic runner? An agent there asked to open…"
    assert call["summary"] == summary
    assert call["ask_caption_safe"] is (not hidden_markers)
    if case == "public":
        assert (
            call["details"]["args"]["questions"] == "[{'id': 'q0', 'question': 'Which QA region?'}]"
        )
    for queued in (False, True):
        live = ProjectionFold(SessionProjection(session_id="s1", pid=1), queued_engine=queued)
        live.fold_event(
            ToolExecutionStartEvent(tool_call_id=call_id, tool_name="ask", args=call_args)
        )
        if queued:
            assert live.projection.transcript == []
        else:
            (running,) = live.projection.transcript
            assert running.summary == summary
            assert running.ask_caption_safe is (not hidden_markers)
        live.fold_event(
            ToolExecutionEndEvent(
                tool_call_id=call_id,
                tool_name="ask",
                result=ToolResult(tool_call_id=call_id, tool_name="ask", content=output),
            )
        )
        (settled,) = live.projection.transcript
        assert settled.summary == summary
        assert settled.ask_caption_safe is (not hidden_markers)
        assert settled.details["args"] == call["details"]["args"]


def test_the_response_row_carries_the_answer_payload() -> None:
    from local_operator.harness.message_types import ASK_RESPONSE_MESSAGE_TYPE
    from local_operator.harness.types import CustomMessage

    message = CustomMessage(
        custom_type=ASK_RESPONSE_MESSAGE_TYPE,
        id="ask-response-a-1",
        details={
            "ask_id": "a-1",
            "status": "late",
            "questions": _questions(),
            "answers": {"q0": ["yes"]},
            "at": BASE,
            "text": "the answer",
        },
    )
    rows = fold_messages_to_entries([message])
    assert rows[0].kind == "ask_response"
    assert rows[0].details["status"] == "late"
    assert rows[0].details["answers"] == {"q0": ["yes"]}
    assert rows[0].details["questions"][0]["id"] == "q0"


# ---------------------------------------------------------------------------
# the aggregate view (§4: GET /api/asks, GET /v1/desktop/asks)
# ---------------------------------------------------------------------------


def test_the_aggregate_read_is_index_backed_and_names_its_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(policy, "NONBLOCKING_ASK", True)
    session, queue = _live_session(tmp_path)
    queue.enqueue(_questions(text="Where?"), None)
    # ``now`` is the test clock, not the wall clock: the aggregate read applies
    # the SAME 7-day horizon the writer does, so a 2023-dated fixture read at
    # 2026's real time would be swept as expired — which is the rule working.
    rows = store.index_asks(tmp_path, now=BASE)
    assert len(rows) == 1
    assert rows[0]["session_id"] == "s1"
    assert rows[0]["status"] == "open"
    # No session object, no runtime: the index alone answers, which is the whole
    # reason the aggregate view can be served from a cold process.
    assert store.index_asks(tmp_path / "nothing-here", now=BASE) == []


def test_the_aggregate_read_puts_open_asks_first_across_sessions(tmp_path: Path) -> None:
    settled = store.pending_row(
        {
            "ask_id": "a-settled",
            "created_at": BASE - 1000,
            "expires_at": BASE,
            "status": store.STATUS_DECLINED,
            "questions": [],
        }
    )
    open_row = store.pending_row(
        {
            "ask_id": "a-open",
            "created_at": BASE - 5000,
            "expires_at": BASE + 10_000,
            "status": store.STATUS_OPEN,
            "questions": [],
        }
    )
    for session_id in ("s-settled", "s-open"):
        # The session DIRECTORY is what keeps an entry alive: an entry whose
        # session dir is gone is an orphan and the reader sweeps it (the TTL rule
        # the index owns, and the reason the aggregate read cannot invent rows).
        (tmp_path / store.SESSIONS_DIRNAME / session_id).mkdir(parents=True)
    store.write_entry(tmp_path, "s-settled", cwd="/tmp/one", asks=[settled])
    store.write_entry(tmp_path, "s-open", cwd="/tmp/two", asks=[open_row])
    rows = store.index_asks(tmp_path, now=BASE)
    assert [row["ask_id"] for row in rows] == ["a-open", "a-settled"]
    assert {row["session_id"] for row in rows} == {"s-open", "s-settled"}
    assert {row["cwd"] for row in rows} == {"/tmp/one", "/tmp/two"}


def test_the_aggregate_read_applies_the_one_horizon(tmp_path: Path) -> None:
    """Past ``expires_at + 7 d`` the row is gone from every reader, not just this one."""
    stale = store.pending_row(
        {
            "ask_id": "a-old",
            "created_at": BASE - 100_000_000,
            "expires_at": BASE - (store.LATE_WINDOW_S * 1000) - 1000,
            "status": store.STATUS_ANSWERED,
            "questions": [],
        }
    )
    (tmp_path / store.SESSIONS_DIRNAME / "s1").mkdir(parents=True)
    store.write_entry(tmp_path, "s1", cwd="/tmp", asks=[stale])
    assert store.index_asks(tmp_path, now=BASE) == []


def _record() -> Any:
    """A minimal ``SessionRecord`` stand-in for the wire rebuild."""
    from local_operator.session.runtime.types import SessionRecord

    return SessionRecord(
        session_id="s1",
        pid=1,
        kind="daemon",
        conversation_name="",
        cwd="/tmp",
        model_label="",
        control_port=0,
        control_key="",
    )


# ---------------------------------------------------------------------------
# the desktop answer body (§4: the additive fields on POST .../answers)
# ---------------------------------------------------------------------------


def test_the_answers_body_accepts_all_three_shapes() -> None:
    """The gate shapes are unchanged; the queued-ask shape needs no epoch."""
    from local_operator.server.routes.desktop_sessions import Answer

    approval = Answer(epoch="e1", request_id="r1", approved=True)
    assert approval.approved is True and approval.ask_id is None

    picker = Answer(epoch="e1", request_id="r1", value="yes", question_index=0)
    assert picker.value == "yes" and picker.question_index == 0

    # No epoch: an ask outlives the owner that queued it, so its answer cannot
    # be required to name one.
    queued = Answer(ask_id="a-1", answers={"q0": ["yes"]})
    assert queued.epoch == "" and queued.answers == {"q0": ["yes"]}

    declined = Answer(ask_id="a-1", decline=True)
    assert declined.decline is True


def test_the_answers_body_refuses_the_shapes_that_mix_rules() -> None:
    from pydantic import ValidationError

    from local_operator.server.routes.desktop_sessions import Answer

    # A gate answer still needs both identity fields: the queued-ask shape
    # loosened nothing about the two blocking ones.
    bodies: tuple[dict[str, Any], ...] = (
        {"request_id": "r1", "approved": True},
        {"epoch": "e1", "approved": True},
        {"epoch": "e1", "request_id": "r1"},
        {"epoch": "e1", "request_id": "r1", "value": "x"},
        {"epoch": "e1", "request_id": "r1", "approved": True, "question_index": 0},
        {"ask_id": "a-1"},
        {"ask_id": "a-1", "answers": {}},
        {"ask_id": "a-1", "answers": {"q0": "yes"}},
        {"ask_id": "a-1", "answers": {"q0": ["yes"]}, "decline": True},
    )
    for body in bodies:
        with pytest.raises(ValidationError):
            Answer(**body)


# ---------------------------------------------------------------------------
# the legacy path is INCREMENTAL, the new ops stay ATOMIC (§4 A2 addendum)
# ---------------------------------------------------------------------------


def _multi_question_ask(queue: Any, count: int = 2) -> str:
    outcome = queue.enqueue(_questions(count, text="Which one?"), None)
    assert outcome["ok"] is True
    return str(outcome["details"]["ask_id"])


def _status(queue: Any, ask_id: str) -> str:
    """The ask's folded status, with a missing record as the assertion itself.

    ``AskQueue.find`` returns ``None`` for an id the log no longer holds, so a
    bare ``queue.find(id)["status"]`` is a subscript on an optional — and a
    silently-missing record would raise a ``TypeError`` the test reads as a
    crash rather than as the wrong outcome it is.
    """
    record = queue.find(ask_id)
    assert record is not None, f"{ask_id} is not on this queue"
    return str(record["status"])


def test_the_legacy_path_settles_a_multi_question_ask_one_tap_at_a_time(tmp_path: Path) -> None:
    """The review round 1 blocker: the mirror could SEE multi-question asks and
    never settle one, because every tap was a partial map for an atomic op."""
    session, queue = _live_session(tmp_path)
    ask_id = _multi_question_ask(queue)

    first = queue.answer_one(ask_id, "q0", ["yes"], by="mirror")
    assert first == {"ok": True, "settled": False, "waiting": ["q1"]}
    assert _status(queue, ask_id) == "open", "a partial must not settle the ask"
    assert (
        store.read_events(queue.session_dir)[-1]["kind"] == store.EVENT_QUEUED
    ), "nothing durable yet"

    second = queue.answer_one(ask_id, "q1", ["no"], by="mirror")
    assert second["ok"] is True and second["settled"] is True
    record = queue.find(ask_id)
    assert record is not None and record["status"] == "answered"
    answered = [
        e for e in store.read_events(queue.session_dir) if e["kind"] == store.EVENT_ANSWERED
    ]
    # ONE atomic write, carrying BOTH cells: the log never holds a partial.
    assert len(answered) == 1
    assert answered[0]["answers"] == {"q0": ["yes"], "q1": ["no"]}


def test_a_repeat_tap_on_the_same_question_is_refused(tmp_path: Path) -> None:
    session, queue = _live_session(tmp_path)
    ask_id = _multi_question_ask(queue)
    assert queue.answer_one(ask_id, "q0", ["yes"], by="mirror")["ok"] is True
    again = queue.answer_one(ask_id, "q0", ["no"], by="mirror")
    assert again["ok"] is False and "already answered" in again["error"]
    assert _status(queue, ask_id) == "open"


def test_an_unknown_question_id_is_refused_by_name(tmp_path: Path) -> None:
    session, queue = _live_session(tmp_path)
    ask_id = _multi_question_ask(queue)
    outcome = queue.answer_one(ask_id, "nope", ["yes"], by="mirror")
    assert outcome["ok"] is False and "not a question" in outcome["error"]


def test_the_partial_rides_the_published_rows_so_the_card_advances(tmp_path: Path) -> None:
    """The mirrored card must move off the question the old client just tapped."""
    session, queue = _live_session(tmp_path)
    ask_id = _multi_question_ask(queue)
    before = mirror_card(queue.projection(drafts=True))
    assert before is not None and before["request_id"] == f"{ask_id}.0"
    queue.answer_one(ask_id, "q0", ["yes"], by="mirror")
    after = mirror_card(queue.projection(drafts=True))
    assert after is not None and after["request_id"] == f"{ask_id}.1"
    assert after["title"].endswith("(1)")
    # ...and the DURABLE index never sees the draft: an answer a runtime death
    # would erase must not be presented as a settled one to a cross-session view.
    index_rows = store.index_asks(tmp_path, now=BASE)
    assert index_rows and "draft_question_ids" not in index_rows[0]
    assert "answers" not in index_rows[0]


def test_the_new_ops_still_refuse_a_partial_map(tmp_path: Path) -> None:
    """The atomic contract is unchanged: only the mirror's bridge is incremental."""
    session, queue = _live_session(tmp_path)
    ask_id = _multi_question_ask(queue)
    outcome = queue.respond(ask_id, {"q0": ["yes"]}, by="desktop")
    assert outcome["ok"] is False and "has no entry" in outcome["error"]
    assert _status(queue, ask_id) == "open"


def test_a_declined_ask_drops_its_draft(tmp_path: Path) -> None:
    session, queue = _live_session(tmp_path)
    ask_id = _multi_question_ask(queue)
    queue.answer_one(ask_id, "q0", ["yes"], by="mirror")
    assert queue.decline(ask_id, by="mirror")["ok"] is True
    assert queue.draft_question_ids(ask_id) == []


def test_a_deadline_reclaims_the_partial_and_the_closed_row_carries_no_draft(
    tmp_path: Path,
) -> None:
    """Review round 2's one new minor: the timed-out transition is DERIVED in the
    fold, so it never passes through ``_settled`` — the tap had to be reclaimed
    where the deadline is observed, and a closed ask's row must never state it."""
    session, queue = _live_session(tmp_path)
    clock = getattr(queue, "_test_clock")
    ask_id = _multi_question_ask(queue)
    queue.answer_one(ask_id, "q0", ["yes"], by="mirror")

    # While the ask is OPEN the tap rides the rows — that is what advances the
    # mirrored card — so this cell discriminates rather than asserting absence
    # against a field that is never there.
    open_row = next(row for row in queue.projection(drafts=True) if row["ask_id"] == ask_id)
    assert open_row["draft_question_ids"] == ["q0"]

    # Let the deadline elapse WITHOUT a reconcile first: this is the window the
    # review measured, where the fold already says ``timed_out`` (it reads the
    # clock) while the tap is still in memory, and a publish in it folds the
    # clock rather than waiting for the tick.
    record = queue.find(ask_id)
    assert record is not None
    clock["now"] = int(record["expires_at"]) + 1
    late_row = next(row for row in queue.projection(drafts=True) if row["ask_id"] == ask_id)
    assert late_row["status"] == store.STATUS_TIMED_OUT
    assert "draft_question_ids" not in late_row

    # ...and the live reconcile (the armed ``ask_timeout`` wake, and the boot
    # drain) RECLAIMS the entry rather than leaving it to the runtime's lifetime.
    asyncio.run(queue.reconcile(clock["now"]))
    assert queue.draft_question_ids(ask_id) == []


def test_the_session_bridge_stores_a_secret_at_the_tap_and_keeps_the_key(tmp_path: Path) -> None:
    """The legacy path must not put a secret value anywhere durable, not even in
    a draft held across taps."""
    session, queue = _live_session(tmp_path)
    outcome = queue.enqueue(_questions(1, secret=True), None)
    assert outcome["ok"] is True
    ask_id = str(outcome["details"]["ask_id"])
    stored: dict[str, list[str]] = {}

    class _Variables:
        def store(self, name: str, value: str) -> None:  # pragma: no cover - shape only
            stored[name] = [value]

    class _Session(FakeSession):
        _variables = _Variables()

        def journal_credential_change(self, *args: Any, **kwargs: Any) -> None:
            return None

    # ``answer_ask_question`` needs the real substitution hop, so it is exercised
    # through a small stand-in session rather than the module-level double.
    from local_operator.session.session import Session

    holder = _Session(queue)
    holder._queue = queue
    monkey = Session.answer_ask_question
    outcome = monkey(cast(Any, holder), ask_id, "key-0", ["sk-live-value"], by="mirror")
    assert outcome["ok"] is True and outcome["settled"] is True
    events = store.read_events(queue.session_dir)
    answers = [e for e in events if e["kind"] == store.EVENT_ANSWERED][0]["answers"]
    assert answers == {"key-0": ["key-0"]} or "sk-live-value" not in json.dumps(events)
    assert "sk-live-value" not in json.dumps(events)


# ---------------------------------------------------------------------------
# the wire bound (§4 A2 addendum; review round 1 findings 2/4/5/8)
# ---------------------------------------------------------------------------


def _ask_row(index: int, *, questions: int = 1, text: str = "Which one?") -> dict[str, Any]:
    return {
        "ask_id": f"a-{index:04x}",
        "created_at": BASE + index,
        "expires_at": BASE + 3_600_000,
        "timeout_s": 3600,
        "urgent": False,
        "status": "open",
        "delivered": False,
        "questions": [
            {
                "id": f"q{question}",
                "question": f"{text} {question}",
                "options": [{"label": "yes", "description": ""}],
                "multi": False,
                "secret": False,
                "persist": False,
                "recommended": None,
            }
            for question in range(questions)
        ],
    }


def test_the_bound_keeps_a_row_whole_and_never_cuts_text() -> None:
    """A shipped row carries every question, every option and every string.

    The first revision clipped every question to 200 characters, each option
    label to 60 and each description to 80. A label is the ANSWER the surface
    submits verbatim, so that cap corrupted answers (see
    ``test_a_long_option_label_reaches_the_ledger_whole``). The next revision
    capped question and option COUNTS instead, which corrupted the answer a
    different way: ``AskQueue.respond`` refuses a partial answer, so a card
    shown 12 of 16 questions could never submit (see
    ``test_a_sixteen_question_ask_is_answerable_from_the_wire``). A bound may
    drop whole ROWS; it never trims part of one.
    """
    from local_operator.session.frontend_state import bound_ask_rows

    row = _ask_row(0, questions=400, text="x" * 500)
    row["questions"][0]["options"] = [
        {"label": "y" * 300, "description": "z" * 300} for _ in range(200)
    ]
    kept, dropped = bound_ask_rows([row])
    questions = kept[0]["questions"]
    assert len(questions) == 400
    assert [question["id"] for question in questions] == [f"q{index}" for index in range(400)]
    for question in questions:
        # Whole, not clipped: the text is exactly what ``_ask_row`` wrote.
        assert question["question"] == f"{'x' * 500} {int(question['id'][1:])}"
        assert not question["question"].endswith("…")
    assert len(questions[0]["options"]) == 200
    # Every option keeps its FULL label and description.
    for option in questions[0]["options"]:
        assert option["label"] == "y" * 300
        assert option["description"] == "z" * 300
    assert dropped is False, "the head row rides whole, so nothing was left out"


def test_a_sixteen_question_head_row_rides_with_every_question_and_option() -> None:
    """The live failure's shape: 16 questions, the first with 14 options.

    The count caps shipped 12 questions and 10 options, and the card answered
    the 12 it was shown — which ``AskQueue.respond`` refuses atomically.
    """
    from local_operator.session.frontend_state import bound_ask_rows

    row = _ask_row(0, questions=16)
    row["questions"][0]["options"] = [
        {"label": f"option {index}", "description": ""} for index in range(14)
    ]
    kept, dropped = bound_ask_rows([row])
    questions = kept[0]["questions"]
    assert [question["id"] for question in questions] == [f"q{index}" for index in range(16)]
    assert [option["label"] for option in questions[0]["options"]] == [
        f"option {index}" for index in range(14)
    ]
    assert dropped is False


def test_a_sixteen_question_ask_is_answerable_from_the_wire(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """enqueue → ``ask_wire`` → ``bound_ask_rows`` → answer what rode → ``respond``.

    The surface can only answer the questions the wire carried, and the queue
    refuses an answer that leaves any question out. Seen live on a 16-question
    ask: "every question must be answered at once: … has no entry".
    """
    monkeypatch.setattr(policy, "NONBLOCKING_ASK", True)
    session, queue = _live_session(tmp_path)
    from local_operator.session.frontend_state import bound_ask_rows

    questions = _questions(16)
    questions[0]["options"] = [{"label": f"option {index}"} for index in range(14)]
    outcome = queue.enqueue(questions, None)
    assert outcome["ok"] is True, outcome
    ask_id = outcome["details"]["ask_id"]

    rows, _outstanding = ask_wire(session)
    assert rows, "a live session publishes its queued ask"
    kept, dropped = bound_ask_rows(rows)
    # Checked before ``respond`` so a reintroduced cap fails here, at the bound,
    # rather than as the queue's refusal string further down.
    assert dropped is False
    shown = kept[0]["questions"]
    # The card answers every question it was shown, with the LAST option it was
    # shown — so a clipped option list would surface as a wrong answer too.
    answers = {question["id"]: [question["options"][-1]["label"]] for question in shown}
    result = queue.respond(ask_id, answers)
    assert result.get("ok") is True, result
    answered = [
        event
        for event in store.read_events(queue.session_dir)
        if event["kind"] == store.EVENT_ANSWERED
    ]
    assert len(answered) == 1
    assert answered[0]["answers"]["q0"] == ["option 13"]
    assert sorted(answered[0]["answers"]) == sorted(f"q{index}" for index in range(16))


def test_the_first_row_rides_whole_when_it_exceeds_the_budget() -> None:
    """The head ask must be answerable, and answerable INTACT.

    The old behaviour clipped the head row's text until the field fit a 1,000
    character budget. That kept the frame small but handed the reader (and the
    answer key) a fragment, so the fix keeps the row whole and lets the budget
    govern only the tail.
    """
    from local_operator.session.frontend_state import bound_ask_rows

    row = _ask_row(0, questions=6, text="q" * 5_000)
    kept, _dropped = bound_ask_rows([row], budget=1_000)
    questions = kept[0]["questions"]
    assert len(questions) == 6, "the head row's questions all ride"
    for question in questions:
        assert question["question"] == f"{'q' * 5_000} {int(question['id'][1:])}"
        assert not question["question"].endswith("…")


def test_an_over_budget_head_row_does_not_starve_the_tail() -> None:
    """The head-row exemption must not spend the tail's allowance.

    ``bound_ask_rows`` exempts the first row so the ask the user must answer
    always rides. Charging its bytes into ``spent`` anyway left the field
    already past budget, so EVERY later row was dropped — a 16.5 KB head ask
    silently took three small outstanding asks off the wire, which is the
    opposite of what the exemption is for (review round 1, MAJOR-1).
    """
    from local_operator.session.frontend_state import bound_ask_rows

    head = _ask_row(0, questions=3, text="c" * 5_500)  # charge 16,515 > the budget
    # Each tail row charges 15: a 12-character question ("Which one? 0") plus the
    # 3-character "yes" label. Budget-bisected: 15 keeps the row, 14 drops it.
    tail = [_ask_row(index) for index in (1, 2, 3)]
    kept, dropped = bound_ask_rows([head, *tail], budget=6_000)
    assert [row["ask_id"] for row in kept] == ["a-0000", "a-0001", "a-0002", "a-0003"]
    assert dropped is False
    # The head row still rides whole.
    assert kept[0]["questions"][0]["question"] == f"{'c' * 5_500} 0"


def test_a_long_option_label_reaches_the_ledger_whole(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The round trip the wire clip corrupted, driven end to end.

    The answering surface submits the label the wire showed it, and the ledger
    records that string verbatim. The wire used to clip labels to 60 characters,
    so a long label became a long ANSWER — measured on the operator's own store
    (``sessions/439818272d84/asks.jsonl``), where the label "Amend the clause:
    grade on client latency, record depth beside it" was recorded as
    ``label[:60] + "…"``. This drives the real path — enqueue → ``ask_wire`` →
    ``bound_ask_rows`` → answer → log — and asserts the recorded answer is the
    whole label. It FAILS on the clipping behaviour and passes on the fix.
    """
    monkeypatch.setattr(policy, "NONBLOCKING_ASK", True)
    session, queue = _live_session(tmp_path)
    from local_operator.session.frontend_state import bound_ask_rows

    label = "Amend the clause: grade on client latency, record depth beside it"
    assert len(label) > 60, "the fixture must exceed the old 60-character label cap"
    outcome = queue.enqueue(
        [
            {
                "id": "q0",
                "question": "Which reading of the clause?",
                "options": [{"label": label}, {"label": "Keep it as written"}],
                "multi": False,
                "secret": False,
                "persist": False,
                "recommended": None,
            }
        ],
        None,
    )
    assert outcome["ok"] is True, outcome
    ask_id = outcome["details"]["ask_id"]

    rows, _outstanding = ask_wire(session)
    assert rows, "a live session publishes its queued ask"
    kept, _dropped = bound_ask_rows(rows)
    shown = kept[0]["questions"][0]["options"][0]["label"]
    assert shown == label, "the wire must carry the label whole, not label[:60] + '…'"

    # The surface answers with the label it was shown — the clip is what chose
    # the answer before, because the answer IS the label.
    result = queue.respond(ask_id, {"q0": [shown]})
    assert result.get("ok") is True, result
    events = store.read_events(queue.session_dir)
    answered = [event for event in events if event["kind"] == store.EVENT_ANSWERED]
    assert len(answered) == 1
    assert answered[0]["answers"] == {"q0": [label]}, answered[0]["answers"]
    assert not answered[0]["answers"]["q0"][0].endswith("…")


def test_the_snapshot_marks_a_clipped_list_rather_than_shipping_a_bare_count() -> None:
    """QA round 1 Q2: 20 long asks shipped as 9 rows beside ``asks_open: 20``."""
    from local_operator.session.frontend_state import (
        FrontendStateStore,
        sync_wire_payload,
    )

    state = FrontendSessionState(
        session_id="s1",
        epoch="e",
        asks=[
            PendingAskState(**row)  # type: ignore[arg-type]
            for row in [_ask_row(i, questions=3, text="q" * 400) for i in range(20)]
        ],
        asks_open=20,
    )
    store = FrontendStateStore(state)
    payload = sync_wire_payload(store.subscribe(lambda _u: None).sync)
    snapshot = payload["snapshot"]
    assert len(snapshot["asks"]) < 20, "the bound must have dropped something"
    assert snapshot["asks_truncated"] is True
    # The count keeps its meaning (the session's open asks); the flag is what
    # stops a client drawing a prefix as if it were the whole list.
    assert snapshot["asks_open"] == 20


def test_a_complete_list_carries_no_truncation_flag() -> None:
    from local_operator.session.frontend_state import (
        FrontendStateStore,
        sync_wire_payload,
    )

    state = FrontendSessionState(
        session_id="s1",
        epoch="e",
        asks=[  # type: ignore[arg-type]
            PendingAskState(**_ask_row(0)),
            PendingAskState(**_ask_row(1)),
        ],
        asks_open=2,
    )
    payload = sync_wire_payload(FrontendStateStore(state).subscribe(lambda _u: None).sync)
    assert "asks_truncated" not in payload["snapshot"]


def test_the_delta_route_is_bounded_too() -> None:
    """The queue's own change path drives ``mutate``, so a snapshot-only bound
    would hold for the first frame and leak on every one after it."""
    from local_operator.session.frontend_state import FrontendStateStore

    store = FrontendStateStore(FrontendSessionState(session_id="s1", epoch="e"))
    update = store.mutate(
        asks=[_ask_row(i, questions=3, text="q" * 400) for i in range(20)], asks_open=20
    )
    assert update is not None
    assert len(update.changes["asks"]) < 20
    assert update.changes["asks_truncated"] is True


def test_a_rows_yield_keeps_the_live_tally() -> None:
    """The WIRE FIX's rows-yield arm: when NO row survives the bound the ROW key
    goes absent but ``asks_open`` stays — it is the live-engine signal a
    renderer reads, and only the last-resort frame yield may drop it (see
    ``_yield_asks_when_the_frame_has_no_room``). The truncation flag goes with
    the rows it describes."""
    from local_operator.session import frontend_state as fs

    snapshot: dict[str, object] = {"asks": [], "asks_open": 0, "asks_truncated": True}
    fs._bound_asks_in_place(snapshot)
    assert "asks" not in snapshot
    assert "asks_open" in snapshot and snapshot["asks_open"] == 0
    assert "asks_truncated" not in snapshot


def test_the_yield_measures_the_real_payload_not_a_rebuilt_envelope() -> None:
    """Review round 1 finding 2: the first revision rebuilt a push-shaped envelope
    from the snapshot, omitting ``epoch``/``sequence``/``live_cursor`` and using
    the wrong frame shape — ~220 B under against ~110 B of slack, so the branch
    could fail to fire and the whole frame would degrade instead."""
    from local_operator.session import frontend_state as fs

    state = FrontendSessionState(
        session_id="s1",
        epoch="e",
        asks=[PendingAskState(**_ask_row(0))],  # type: ignore[arg-type]
        asks_open=1,
    )
    payload = fs.sync_wire_payload(fs.FrontendStateStore(state).subscribe(lambda _u: None).sync)
    snapshot = payload["snapshot"]
    limit = fs._MODEL_CATALOGUE_LINE_LIMIT

    # Park the REAL frame just under the line...
    snapshot["cwd"] = "x" * max(0, limit - fs._frame_line_bytes(payload) - 40)
    assert fs._frame_line_bytes(payload) <= limit
    fs._yield_asks_when_the_frame_has_no_room(snapshot, payload)
    assert snapshot.get("asks"), "an under-line frame keeps its asks"

    # ...then push it over, by less than the envelope delta the old measurement
    # got wrong: the row must give way (the old shape would have kept it). The
    # overage is smaller than the row, so the yield stops at step 2 and the
    # tally — the capability signal — rides (it used to be dropped with the
    # rows even when the row alone paid for the overage).
    snapshot = payload["snapshot"]
    snapshot["cwd"] += "x" * 200
    assert fs._frame_line_bytes(payload) > limit
    fs._yield_asks_when_the_frame_has_no_room(snapshot, payload)
    assert "asks" not in snapshot and snapshot.get("asks_open") == 1
    assert "asks_truncated" not in snapshot, "the flag goes with the rows it describes"
    assert fs._frame_line_bytes(payload) <= limit


def test_the_tally_yields_only_when_the_rows_alone_cannot_pay() -> None:
    """Step 3, the documented residual: a frame still over once every row is
    gone drops ``asks_open`` too, and still never claims a clip."""
    from local_operator.session import frontend_state as fs

    state = FrontendSessionState(
        session_id="s1",
        epoch="e",
        asks=[PendingAskState(**_ask_row(0))],  # type: ignore[arg-type]
        asks_open=1,
    )
    payload = fs.sync_wire_payload(fs.FrontendStateStore(state).subscribe(lambda _u: None).sync)
    snapshot = payload["snapshot"]
    limit = fs._MODEL_CATALOGUE_LINE_LIMIT
    # Over by more than the row AND the tally together.
    snapshot["cwd"] = "x" * (limit - fs._frame_line_bytes(payload) + 4_000)
    fs._yield_asks_when_the_frame_has_no_room(snapshot, payload)
    assert not {"asks", "asks_open", "asks_truncated"} & set(snapshot)


def test_the_head_ask_outlives_the_tail_when_the_frame_is_full() -> None:
    """Step 1: an overage the tail can pay for keeps the HEAD row whole, flags
    the prefix, and keeps the tally — rather than dropping every ask at once."""
    from local_operator.session import frontend_state as fs

    rows = [_ask_row(i, questions=2, text="q" * 300) for i in range(3)]
    state = FrontendSessionState(
        session_id="s1",
        epoch="e",
        asks=[PendingAskState(**row) for row in rows],  # type: ignore[arg-type]
        asks_open=3,
    )
    payload = fs.sync_wire_payload(fs.FrontendStateStore(state).subscribe(lambda _u: None).sync)
    snapshot = payload["snapshot"]
    assert len(snapshot["asks"]) == 3
    limit = fs._MODEL_CATALOGUE_LINE_LIMIT
    snapshot["cwd"] = "x" * (limit - fs._frame_line_bytes(payload) + 200)
    fs._yield_asks_when_the_frame_has_no_room(snapshot, payload)
    assert [row["ask_id"] for row in snapshot["asks"]] == ["a-0000"]
    assert len(snapshot["asks"][0]["questions"]) == 2, "the head row is never cut inside"
    assert snapshot["asks_truncated"] is True and snapshot["asks_open"] == 3
    assert fs._frame_line_bytes(payload) <= limit


def _crowded_mirror_state(*, receipts: int, cwd: int = 0) -> FrontendSessionState:
    """One open ask, its legacy ``pending_gate`` mirror, and a receipt tail."""
    from local_operator.asks.render import mirror_card
    from local_operator.session.frontend_state import FrontendUsage, PendingGateState

    row = _ask_row(0, text="Ship the release?")
    card = mirror_card([row])
    assert card is not None
    return FrontendSessionState(
        session_id="s1",
        epoch="e",
        cwd="x" * cwd,
        asks=[PendingAskState(**row)],  # type: ignore[arg-type]
        asks_open=1,
        pending_gate=PendingGateState(
            kind="ask",
            request_id=card["request_id"],
            title=card["title"],
            options=card["options"],
        ),
        usage_components=[FrontendUsage(input_tokens=index + 1) for index in range(receipts)],
    )


def test_the_receipt_tail_gives_way_before_the_ask_the_user_must_answer() -> None:
    """The remote-ask regression: a busy owner's frame over the line by less
    than its diagnostic receipt tail shipped with ``asks``/``asks_open``
    yielded beside the ask-kind ``pending_gate`` mirror, so the desktop drew
    the legacy dock for a remote ask instead of the Asks panel. The receipt
    trim ran AFTER the ask yield (#3251), so the ask was dropped to save bytes
    the tail then gave up anyway. The invariant: while a frame carries an
    ask-kind mirror and the receipts can still pay, the ask rows ride."""
    from local_operator.session import frontend_state as fs

    limit = fs._MODEL_CATALOGUE_LINE_LIMIT
    probe = fs.sync_wire_payload(
        fs.FrontendStateStore(_crowded_mirror_state(receipts=150)).subscribe(lambda _u: None).sync
    )
    receipt_bytes = len(json.dumps(probe["snapshot"]["usage_components"]))
    # Over the line by ~4 KB: far less than the 150-receipt tail, more than
    # the one ask row.
    filler = limit - fs._frame_line_bytes(probe) + 4_000
    assert 4_000 < receipt_bytes // 2
    payload = fs.sync_wire_payload(
        fs.FrontendStateStore(_crowded_mirror_state(receipts=150, cwd=filler))
        .subscribe(lambda _u: None)
        .sync
    )
    snapshot = payload["snapshot"]
    assert fs._frame_line_bytes(payload) <= limit
    assert snapshot["pending_gate"]["kind"] == "ask"
    assert [row["ask_id"] for row in snapshot["asks"]] == ["a-0000"]
    assert snapshot["asks_open"] == 1
    assert "asks_truncated" not in snapshot
    # The receipts paid instead, oldest first.
    assert 0 < len(snapshot["usage_components"]) < 150
    assert snapshot["usage_components"][-1]["input_tokens"] == 150


# ---------------------------------------------------------------------------
# Image answers: refs on the wire row, absent for a text-only ask
# ---------------------------------------------------------------------------


def test_the_wire_row_omits_attachments_while_none_and_publishes_refs_once_present(
    tmp_path: Path,
) -> None:
    from local_operator.harness.types import ImageContent

    _session, queue = _live_session(tmp_path)
    ask_id = queue.enqueue(
        [
            {
                "id": "q1",
                "question": "Which?",
                "options": [],
                "multi": False,
                "secret": False,
                "persist": False,
                "recommended": None,
            }
        ],
        600,
    )["details"]["ask_id"]
    (open_row,) = queue.projection(BASE)
    assert "attachments" not in open_row

    image = ImageContent(data=base64.b64encode(os.urandom(2048)).decode(), mime_type="image/png")
    assert queue.respond(ask_id, {"q1": ["see this"]}, attachments={"q1": [image]})["ok"]

    (answered_row,) = queue.projection(BASE)
    refs = answered_row["attachments"]["q1"]
    assert len(refs) == 1 and set(refs[0]) == {"attachment", "mime_type", "bytes"}
    assert refs[0]["bytes"] == 2048
    # Refs ride every wire model without loss, and a text-only row still validates.
    assert PendingAskState(**answered_row).attachments == {"q1": refs}
    assert PendingAskWire(**answered_row).to_json()["attachments"] == {"q1": refs}
    assert "attachments" not in PendingAskWire(**open_row).to_json()
    # NEVER the bytes: the whole published row is small however large the image was.
    assert len(json.dumps(answered_row)) < 1500


# ---------------------------------------------------------------------------
# `asks.lapsed_visible_for` on the wire (decisions D8/D9)
# ---------------------------------------------------------------------------


def _write_config(config_dir: Path, choice: str) -> None:
    from local_operator import settings_io
    from local_operator.config import ConfigManager

    settings_io._store(
        ConfigManager(config_dir), settings_io.BY_KEY["asks.lapsed_visible_for"].path, choice
    )


def test_ask_wire_drops_a_hidden_lapsed_row_from_rows_and_tally(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The setting reaches the live wire: under ``1h`` a timed-out ask is gone
    from BOTH the rows and ``asks_open`` once its window passes, so no surface
    counts a question it no longer shows."""
    from local_operator.config_watch import process_watcher

    monkeypatch.setattr(policy, "NONBLOCKING_ASK", True)
    # The queue's own config directory is where its window is read from.
    config_dir = tmp_path
    session, queue = _live_session(tmp_path)
    clock = getattr(queue, "_test_clock")
    queue.enqueue(_questions(), 600)
    clock["now"] = BASE + 600_000 + 3_600_000 + 1  # 1 h + 1 ms past the deadline

    rows, outstanding = ask_wire(session)
    assert rows is not None and [r["status"] for r in rows] == ["timed_out"]
    # #2388: shown under the 7 d default, but settled — the tally never counted it.
    assert outstanding == 0

    _write_config(config_dir, "1h")
    process_watcher(config_dir).poll_now()
    rows, outstanding = ask_wire(session)
    assert rows is None and outstanding == 0


def test_a_running_session_republishes_when_the_window_changes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """D9 (i): a ``config.yml`` edit from ANOTHER process hides a lapsed row on
    a running session's wire at once, through the real
    ``Session._apply_config_change`` listener — no new turn."""
    from local_operator.config_watch import process_watcher
    from local_operator.paths import config_dir
    from tests.unit.session.test_aside import RecordingStream, make_session

    monkeypatch.setattr(policy, "NONBLOCKING_ASK", True)
    session = make_session(tmp_path, RecordingStream())
    session.set_ask_handler(_noop_hook)  # type: ignore[arg-type]

    async def _drive() -> tuple[dict[str, Any], dict[str, Any]]:
        try:
            queue = session.ask_queue()
            assert queue is not None
            root = config_dir()
            watcher = process_watcher(root)
            session.add_dispose_hook(watcher.subscribe(session._apply_config_change))
            # A real ask whose deadline passed 2 h ago (the log is written with
            # the queue's clock, then the clock moves on).
            queue._now = lambda: store.now_ms() - 2 * 3_600_000 - 120_000
            queue.enqueue(_questions(), 120)
            queue._now = store.now_ms
            session.publish_ask_state()
            before = session.frontend_state.model_dump(mode="json")
            _write_config(root, "1h")
            change = watcher.poll_now()
            assert change is not None and "asks.lapsed_visible_for" in change.changed_keys
            after = session.frontend_state.model_dump(mode="json")
            return before, after
        finally:
            await session.dispose()

    before, after = asyncio.run(_drive())
    assert [row["status"] for row in before["asks"]] == ["timed_out"]
    assert before["asks_open"] == 0  # #2388: shown, but settled
    assert "asks" not in after
    assert after["asks_open"] == 0


# ---------------------------------------------------------------------------
# suggested terminal commands (`AskQuestion.command`) on the wire
# ---------------------------------------------------------------------------


def _command_row(command: str | None) -> dict[str, Any]:
    question: dict[str, Any] = {
        "id": "q0",
        "question": "Sign in to GitLab first?",
        "options": [{"label": "Done"}, {"label": "Skip"}],
    }
    if command is not None:
        question["command"] = command
        question["command_target"] = "agent"
    return {"ask_id": "a-cmd", "status": "open", "created_at": 1, "questions": [question]}


def test_the_legacy_mirror_title_carries_the_command_so_old_clients_keep_it() -> None:
    card = mirror_card([_command_row("glab auth login")])
    assert card is not None and card["command"] == "glab auth login"
    request = ask_mirror_request(card)
    assert request.title == "Sign in to GitLab first?\n\nglab auth login"
    # Through the real fold, as an old client's `pending` card sees it.
    projection = SessionProjection(session_id="s1", pid=1, kind="daemon")
    ProjectionFold(projection).set_asks([_command_row("glab auth login")], 1)
    assert projection.to_json()["pending"]["title"].endswith("\n\nglab auth login")


def test_a_mirror_card_without_a_command_keeps_its_exact_prior_keys() -> None:
    card = mirror_card([_command_row(None)])
    assert card is not None and "command" not in card
    assert ask_mirror_request(card).title == "Sign in to GitLab first?"


def test_the_row_budget_charges_the_command() -> None:
    from local_operator.session.frontend_state import bound_ask_rows

    # The head row is exempt; the second row's charge decides whether it rides.
    head = _command_row(None)
    question_len = len("Sign in to GitLab first?") + len("Done") + len("Skip")
    command = "x" * 300
    tail = {**_command_row(command), "ask_id": "a-tail"}
    # A budget the tail fits WITHOUT its command but not WITH it: the command
    # must be what tips it over, so an uncharged field would let it through.
    budget = question_len + 100
    kept, dropped = bound_ask_rows([head, tail], budget=budget)
    assert [row["ask_id"] for row in kept] == ["a-cmd"] and dropped
    kept, dropped = bound_ask_rows([head, tail], budget=question_len + len(command))
    assert len(kept) == 2 and not dropped
    # And the command rides the frame dict unchanged.
    assert kept[1]["questions"][0]["command"] == command
    assert kept[1]["questions"][0]["command_target"] == "agent"
