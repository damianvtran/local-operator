"""A turn a person's message entered must not end without a text reply to it.

Drives the REAL :class:`Session` and :class:`AgentLoop` against a scripted
provider. The shapes are the measured Dec 15-18 failures: the model ran
``wait``/``hub``/``jobs`` after her message, wrote a status or housekeeping
line ("Idle until the job settles.", "Records current.") or "Sorry — my last
reply to you was buried in tool work.", and the turn ended unanswered.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from local_operator import loaded_tree
from local_operator.harness.jobs import JOB_RESULT_MESSAGE_TYPE
from local_operator.harness.message_types import (
    OWED_REPLY_REMINDER_MESSAGE_TYPE,
    SESSION_INCIDENT_MESSAGE_TYPE,
)
from local_operator.harness.types import (
    AbortSignal,
    AgentTool,
    ChatRequest,
    CustomMessage,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolResult,
)
from local_operator.harness.wake import WAKE_PROMPT_MESSAGE_TYPE
from local_operator.session import owed_reply as owed
from local_operator.session.runtime import build_skew
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript

MODEL = ModelSpec(provider="test", model_id="m", context_window=100_000)

ANSWER = (
    "The migration finished: 7 of 7 shards are reindexed, the error rate stayed at 0, "
    "and the only follow-up is the stale alias on shard 4, which I will drop after you "
    "confirm. Nothing else changed in QA, and the read-only port-forwards are closed now "
    "so nothing of mine is still touching the cluster."
)
assert len(ANSWER) >= owed.OWED_REPLY_NARRATION_MIN_CHARS


class Stream:
    """One scripted turn per request; an entry may carry a ``steer`` callable."""

    def __init__(self, turns: list[dict[str, Any]]) -> None:
        self.turns = turns
        self.requests: list[ChatRequest] = []

    def __call__(self, request: ChatRequest, signal: AbortSignal | None):
        self.requests.append(request)
        index = len(self.requests) - 1
        turn = self.turns[index] if index < len(self.turns) else text("(script ran out)")
        steer: Callable[[], None] | None = turn.get("steer")
        if steer is not None:
            steer()

        async def gen():
            for event in turn["events"]:
                yield event

        return gen()

    def texts(self, index: int) -> str:
        return "\n".join(
            block.text
            for message in self.requests[index].messages
            for block in message.content
            if isinstance(block, TextContent)
        )


def text(body: str, **extra: Any) -> dict[str, Any]:
    return {"events": [StreamTextDelta(delta=body), StreamEndEvent(stop_reason="stop")], **extra}


def calls(*specs: tuple[str, dict[str, Any]], narration: str = "", **extra: Any) -> dict[str, Any]:
    events: list[StreamEvent] = []
    if narration:
        events.append(StreamTextDelta(delta=narration))
    for index, (name, args) in enumerate(specs):
        call_id = f"c{index}-{name}-{abs(hash(json.dumps(args, sort_keys=True))) % 10_000}"
        events.append(StreamToolCallDelta(index=index, id=call_id, name=name))
        events.append(StreamToolCallDelta(index=index, argument_delta=json.dumps(args)))
    return {"events": events, **extra}


def fake_tool(name: str, executed: list[str]) -> AgentTool:
    async def execute(tool_call_id, args, signal, on_update, context):
        executed.append(name)
        return ToolResult(
            tool_call_id=tool_call_id, tool_name=name, content=[TextContent(text=f"{name} ok")]
        )

    return AgentTool(
        name=name,
        parameters={"type": "object", "properties": {}, "additionalProperties": True},
        execute=execute,
    )


def make(tmp_path: Path, stream: Stream, **kwargs: Any) -> tuple[Session, list[str]]:
    executed: list[str] = []
    tools = [fake_tool(n, executed) for n in ("wait", "jobs", "hub", "bash", "task")]
    session = Session(
        model=MODEL,
        stream_fn=stream,
        tools=tools,
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: ["stable"],
        **kwargs,
    )
    return session, executed


def tool_results(session: Session, name: str) -> list[Message]:
    return [
        m
        for m in session._context.messages
        if isinstance(m, Message) and m.role == "tool" and m.tool_name == name
    ]


def owed_refused(result: Message) -> bool:
    return result.text.startswith("Refused: the operator is waiting")


def ran(session: Session) -> list[str]:
    """Tool names that RAN (session-native ``wait``/``jobs``/``task`` included).

    The session serves those three itself, so a fake of the same name never
    executes; what counts is whether the owed-reply gate refused the call.
    """
    return [
        str(m.tool_name)
        for m in session._context.messages
        if isinstance(m, Message) and m.role == "tool" and not owed_refused(m)
    ]


def incidents(session: Session) -> list[str]:
    return [
        str(m.details.get("text", ""))
        for m in session._context.messages
        if isinstance(m, CustomMessage) and m.custom_type == SESSION_INCIDENT_MESSAGE_TYPE
    ]


@pytest.fixture(autouse=True)
def _no_skew_report(monkeypatch):
    # The install-skew check reads this interpreter's real site-packages; the
    # cases below are about the reply, so pin it quiet (case f drives it).
    monkeypatch.setattr(build_skew, "check_install_skew", lambda prefix=None: None)


# -- a/b/c: the measured failure shapes -------------------------------------


@pytest.mark.asyncio
async def test_a_wait_is_refused_then_a_status_line_ending_is_forced_to_answer(tmp_path):
    stream = Stream(
        [
            calls(("wait", {"job_id": "j1"})),
            calls(("jobs", {"op": "list"})),
            text("Idle until the job settles."),
            text(ANSWER),
        ]
    )
    session, executed = make(tmp_path, stream)
    await session.prompt("is the reindex done?")

    assert len(stream.requests) == 4
    refused = tool_results(session, "wait")
    assert refused and refused[0].is_error and owed_refused(refused[0])
    assert "is the reindex done?" in refused[0].text
    assert ran(session) == ["jobs"]
    forced = stream.texts(3)
    assert "<owed-operator-message" in forced and "is the reindex done?" in forced
    assert session._owed_reply == []
    raw = (tmp_path / "sess" / "transcript.jsonl").read_text()
    assert OWED_REPLY_REMINDER_MESSAGE_TYPE not in raw, "the force is never persisted"
    await session.dispose()


@pytest.mark.asyncio
async def test_b_a_buried_apology_does_not_count_as_a_reply(tmp_path):
    stream = Stream(
        [text("Sorry — my last reply to you was buried in tool work."), text("Yes, it shipped.")]
    )
    session, _ = make(tmp_path, stream)
    await session.prompt("did it ship?")
    assert len(stream.requests) == 2
    assert "did it ship?" in stream.texts(1)
    await session.dispose()


@pytest.mark.asyncio
async def test_c_a_steer_mid_batch_is_quoted_when_the_turn_ends_on_bookkeeping(tmp_path):
    session: Session | None = None

    def steer() -> None:
        assert session is not None
        session.steer("what is the ETA on shard 5?")

    stream = Stream(
        [
            calls(("jobs", {"op": "list"}), steer=steer),
            calls(("jobs", {"op": "peek"}), narration="Checking the job."),
            text("Records current."),
            text("Shard 5 finishes in about 12 minutes."),
        ]
    )
    session, _ = make(tmp_path, stream)
    await session.prompt("start the reindex", harness_injected=True)

    assert len(stream.requests) == 4
    assert "what is the ETA on shard 5?" in stream.texts(3)
    await session.dispose()


@pytest.mark.asyncio
async def test_c2_a_steer_folded_with_a_child_report_still_refuses_the_wait(tmp_path):
    session: Session | None = None

    def steer() -> None:
        assert session is not None
        session.steer("status?")

    stream = Stream(
        [
            calls(("task", {"agent": "coder"}), steer=steer),
            calls(("task", {"agent": "reviewer"}), ("wait", {"job_id": "j2"})),
            text(ANSWER),
        ]
    )
    session, executed = make(tmp_path, stream)
    await session.prompt("checker run", harness_injected=True)
    assert owed_refused(tool_results(session, "wait")[0])
    assert '"status?"' in tool_results(session, "wait")[0].text
    assert ran(session) == ["task", "task"]
    assert len(stream.requests) == 3
    await session.dispose()


# -- d: what must stay unaffected --------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs", [{"harness_injected": True}, {"machine_input": True}], ids=["injected", "machine"]
)
async def test_d1_a_run_no_person_opened_ends_on_its_status_line(tmp_path, kwargs):
    stream = Stream([calls(("wait", {"job_id": "j"})), text("Idle until the job settles.")])
    session, executed = make(tmp_path, stream)
    await session.prompt("wake: check the job", **kwargs)
    assert len(stream.requests) == 2
    assert ran(session) == ["wait"]
    await session.dispose()


@pytest.mark.parametrize(
    "row",
    [
        CustomMessage(custom_type=WAKE_PROMPT_MESSAGE_TYPE, attribution="user", details={}),
        CustomMessage(custom_type=JOB_RESULT_MESSAGE_TYPE, attribution="system", details={}),
        CustomMessage(custom_type="peer_message", attribution="agent", details={"text": "hi"}),
    ],
    ids=["wake", "job_result", "peer"],
)
def test_d1_deliveries_never_create_a_debt(tmp_path, row):
    session, _ = make(tmp_path, Stream([]))
    session._note_run_input(row)
    assert session._owed_reply == []


@pytest.mark.asyncio
async def test_d1_a_parent_message_into_a_child_owes_nothing(tmp_path):
    session, _ = make(tmp_path, Stream([]), parent_session_id="parent")
    session._note_run_input(Message.user("<parent-message>go</parent-message>"))
    assert session._owed_reply == []


@pytest.mark.asyncio
async def test_d2_a_real_one_line_answer_spends_exactly_one_request(tmp_path):
    stream = Stream([text("Yes.")])
    session, _ = make(tmp_path, stream)
    await session.prompt("are you there?")
    assert len(stream.requests) == 1
    assert session._owed_reply == []
    await session.dispose()


@pytest.mark.asyncio
async def test_d3_endless_bookkeeping_is_bounded_and_ends_on_a_visible_incident(tmp_path):
    stream = Stream([text("Records current.") for _ in range(6)])
    session, _ = make(tmp_path, stream)
    await session.prompt("status?")
    assert len(stream.requests) == 1 + owed.MAX_OWED_REPLY_RECOVERIES
    found = incidents(session)
    assert any("turn ended without answering the operator's message" in t for t in found)
    assert session._owed_reply == []
    raw = (tmp_path / "sess" / "transcript.jsonl").read_text()
    assert "turn ended without answering" in raw, "journalled, not just live"
    await session.dispose()


@pytest.mark.asyncio
async def test_d4_a_headless_run_is_unaffected(tmp_path):
    stream = Stream([calls(("wait", {"job_id": "j"})), text("Idle until done.")])
    session, executed = make(tmp_path, stream)
    session.declare_headless_host()
    await session.prompt("go")
    assert ran(session) == ["wait"] and len(stream.requests) == 2
    await session.dispose()


@pytest.mark.asyncio
async def test_d4_an_output_contract_run_is_not_forced(tmp_path):
    session, _ = make(tmp_path, Stream([]))
    session._note_run_input(Message.user("give me json"))
    assert session._owed_reply
    session._output_contract = object()  # type: ignore[assignment]
    assert await session._owed_reply_continuation() == []
    assert session._owed_reply_tool_refusal("wait", {}) is None


def test_d4_the_operators_own_row_into_a_child_is_enforced(tmp_path):
    from local_operator.harness.comms import OPERATOR_ACTOR
    from local_operator.harness.hub_receipts import HUB_RECEIPT_MARKER_KEY

    session, _ = make(tmp_path, Stream([]), parent_session_id="parent")
    row = Message.user(
        "child, what are you doing?",
        provider_payload={HUB_RECEIPT_MARKER_KEY: {"actor": OPERATOR_ACTOR}},
    )
    session._note_run_input(row)
    assert [item.text for item in session._owed_reply] == ["child, what are you doing?"]


@pytest.mark.asyncio
async def test_d5_a_real_answer_in_the_same_batch_lets_the_wait_through(tmp_path):
    stream = Stream([calls(("wait", {"job_id": "j"}), narration=ANSWER), text("Done.")])
    session, executed = make(tmp_path, stream)
    await session.prompt("status, then wait for the job")
    assert ran(session) == ["wait"]
    assert len(stream.requests) == 2
    await session.dispose()


@pytest.mark.parametrize(
    "line",
    [
        "Idle until the job settles.",
        # M1: ``for`` no longer qualifies ("Still waiting for CI on PR 5474"
        # is a status); the measured idle shape is ``until``.
        "Standing by until the reviewer posts.",
        "Records current.",
        "Record is up to date.",
        "I will report back when CI is green.",
        "Report delivered.",
        "Sorry — my last reply to you was buried in tool work.",
        "Nothing further is needed.",
        "All seven rows hold as verified.",
        "No changes.",
        "Nothing new.",
    ],
)
def test_d6_each_bookkeeping_shape_does_not_count(line):
    assert not owed.answers_operator(line, has_tool_calls=False)


@pytest.mark.parametrize(
    "line",
    ["still running: 3/7 shards done, ETA 9 min", "Yes.", "No changes were needed to the parser."],
)
def test_d6_false_positive_controls_count_as_answers(line):
    assert owed.answers_operator(line, has_tool_calls=False)


def test_d6_short_narration_on_tool_calls_does_not_count():
    assert not owed.answers_operator("Checking the job now.", has_tool_calls=True)
    assert owed.answers_operator(ANSWER, has_tool_calls=True)


@pytest.mark.parametrize(
    ("name", "args", "blocks"),
    [
        ("wait", {"job_id": "j"}, True),
        ("hub", {"op": "ask", "to": ["j"]}, True),
        ("hub", {"op": "peek", "to": ["j"]}, False),
        ("hub", {"op": "send"}, False),
        ("jobs", {"op": "list"}, False),
        ("bash", {"command": "sleep 30; tail log"}, True),
        ("bash", {"command": "sleep 2 && ls"}, False),
        ("bash", {"command": "sleep 900", "background": True}, False),
        ("bash", {"command": "make test", "timeout": 600}, True),
        ("eval", {"code": "x", "timeout": 300}, True),
        ("eval", {"code": "x"}, False),
        ("read", {"path": "x"}, False),
    ],
)
def test_blocking_call_classification(name, args, blocks):
    assert owed.blocking_call(name, args) is blocks


@pytest.mark.asyncio
async def test_abort_withdraws_the_debt(tmp_path):
    session, _ = make(tmp_path, Stream([]))
    session._note_run_input(Message.user("hello?"))
    session.abort()
    assert session._owed_reply == []


# -- e: silent failed turns --------------------------------------------------


@pytest.mark.asyncio
async def test_e_a_guard_store_refusal_at_turn_setup_no_longer_kills_the_turn(
    tmp_path, monkeypatch
):
    from local_operator.guard import work_runtime
    from local_operator.guard.consent import GuardConsentRefused

    def refuse(**_kwargs):
        raise GuardConsentRefused(
            "store_damaged", "the Guard consent store has an unknown schema generation"
        )

    monkeypatch.setattr(work_runtime, "begin_active_trace", refuse)
    stream = Stream([text("Here is the answer.")])
    session, _ = make(tmp_path, stream)
    await session.prompt("hello?")
    assert len(stream.requests) == 1, "the turn ran and answered"
    assert any("older lop build" in t and "restart the thread" in t for t in incidents(session))
    await session.dispose()


@pytest.mark.asyncio
async def test_e_a_turn_that_dies_journals_an_incident_and_the_successor_answers(tmp_path):
    session, _ = make(tmp_path, Stream([]))
    session._note_run_input(Message.user("where are we on ENG-1?"))
    assert await session.journal_turn_failure(RuntimeError("boom"))
    assert any("failed before the model answered" in t for t in incidents(session))
    raw = (tmp_path / "sess" / "transcript.jsonl").read_text()
    assert "failed before the model answered" in raw
    assert owed.OWED_REPLY_MARKER_TYPE in raw
    await session.dispose()

    # A respawned runtime on the same transcript rebuilds the debt, and its
    # next successful turn -- even one no person opened -- is made to answer.
    stream = Stream([text("Idle until the job settles."), text("ENG-1 is merged.")])
    successor, _ = make(tmp_path, stream)
    await successor.prompt("wake", harness_injected=True)
    assert len(stream.requests) == 2
    assert "where are we on ENG-1?" in stream.texts(1)
    assert successor._owed_reply == []
    await successor.dispose()

    third, _ = make(tmp_path, Stream([text("Idle until the job settles.")]))
    await third.prompt("wake again", harness_injected=True)
    assert third._owed_reply == [], "the closed marker is not rebuilt again"
    await third.dispose()


@pytest.mark.asyncio
async def test_e_a_turn_that_dies_of_a_gone_install_still_persists_the_owed_reply(tmp_path):
    """F4 (review round 1): the LoadedTreeGone early return skipped the marker.

    That branch publishes a retirement rather than an incident, but the debt is
    rebuilt by a respawned runtime from this transcript marker alone; without it
    the answer a person was owed died with the removed install.
    """
    session, _ = make(tmp_path, Stream([]))
    session._note_run_input(Message.user("where are we on ENG-1?"))
    gone = loaded_tree.LoadedTreeGone(
        "local_operator.providers.recovery_probe", "This session is moving.", moving=True
    )
    assert await session.journal_turn_failure(gone)
    raw = (tmp_path / "sess" / "transcript.jsonl").read_text()
    assert owed.OWED_REPLY_MARKER_TYPE in raw and "where are we on ENG-1?" in raw
    await session.dispose()


@pytest.mark.asyncio
async def test_e_a_prompt_that_raises_after_admission_journals_a_visible_incident(tmp_path):
    """The serving drain's 'prompt failed after admission' arm: no error event is
    emitted for a turn that RAISES, so the incident row is the only trace."""
    import asyncio

    from local_operator.session.runtime.serving import ServingSessionHandle

    session, _ = make(tmp_path, Stream([]))

    async def failing_prompt(text, *args, **kwargs):
        session._note_run_input(Message.user(text))
        raise RuntimeError("turn setup exploded")

    session.prompt = failing_prompt  # type: ignore[method-assign]
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    try:
        assert await asyncio.wait_for(handle.run_headless_prompt("status?"), 10) is False
        assert any("turn setup exploded" in t for t in incidents(session))
        raw = (tmp_path / "sess" / "transcript.jsonl").read_text()
        assert owed.OWED_REPLY_MARKER_TYPE in raw and "status?" in raw
    finally:
        await handle.dispose()


@pytest.mark.asyncio
async def test_e_the_same_failure_is_journalled_once(tmp_path):
    session, _ = make(tmp_path, Stream([]))
    exc = RuntimeError("boom")
    assert await session.journal_turn_failure(exc)
    assert not await session.journal_turn_failure(exc)
    assert len([t for t in incidents(session) if "boom" in t]) == 1
    await session.dispose()


# -- f: build skew -----------------------------------------------------------


def test_f_an_install_newer_than_the_loaded_build_is_reported_once(tmp_path, monkeypatch):
    site = tmp_path / "lib" / "python3.13" / "site-packages"
    (site / "local_operator-0.127.15.dist-info").mkdir(parents=True)
    monkeypatch.undo()  # drop the autouse quiet patch for the real helper
    monkeypatch.setattr(build_skew, "loaded_version", lambda: "0.127.14")
    build_skew._reset_for_tests()
    try:
        first = build_skew.check_install_skew(str(tmp_path))
        assert first is not None
        assert "older lop build (0.127.14)" in first and "(0.127.15)" in first
        assert "restart the thread" in first
        assert build_skew.check_install_skew(str(tmp_path)) is None, "once per runtime"
    finally:
        build_skew._reset_for_tests()


def test_f_a_matching_install_reports_nothing(tmp_path, monkeypatch):
    site = tmp_path / "lib" / "python3.13" / "site-packages"
    (site / "local_operator-0.127.15.dist-info").mkdir(parents=True)
    monkeypatch.undo()
    monkeypatch.setattr(build_skew, "loaded_version", lambda: "0.127.15")
    build_skew._reset_for_tests()
    try:
        assert build_skew.check_install_skew(str(tmp_path)) is None
    finally:
        build_skew._reset_for_tests()


def test_f_store_refusals_map_to_the_restart_advice():
    from local_operator.guard._sqlite import GuardStoreRefused

    exc = GuardStoreRefused("store_damaged", "outbox.db has an unknown schema generation")
    assert build_skew.is_store_skew(exc)
    assert "restart the thread" in build_skew.store_skew_text(exc)
    assert not build_skew.is_store_skew(RuntimeError("boom"))


# -- review round 1 regressions ----------------------------------------------


@pytest.mark.parametrize(
    "line",
    [
        "I'm waiting for your go on the prod flag change.",
        "Standing by for your call on the merge.",
        "Still waiting for CI on PR 5474.",
        "The records are now updated for all 12 PEPs.",
        "Report sent to #qa-coordination.",
        # Deliberate (owed_reply.OWED_REPLY_BOOKKEEPING): states what runs and
        # when it ends, which answers a status question.
        "The watch is still running (ends ~3 PM); I'll bring the DONE and numbers "
        "here when it lands.",
    ],
)
def test_m1_short_real_answers_count(line):
    assert owed.answers_operator(line, has_tool_calls=False)


@pytest.mark.parametrize(
    "line",
    [
        "Idle until the job settles.",
        "Records current.",
        'Records current; tonight\'s window and your "stored" are the next receipts.',
        "Will report when it lands.",
        "Sorry — my last reply to you was buried in tool work.",
        "All five open items hold as verified; the 20:45Z window is the next receipt. "
        "Nothing further is needed now.",
    ],
)
def test_m1_measured_bookkeeping_still_does_not_count(line):
    assert not owed.answers_operator(line, has_tool_calls=False)


def _marker_open(tmp_path: Path) -> bool:
    rows = [
        json.loads(line)
        for line in (tmp_path / "sess" / "transcript.jsonl").read_text().splitlines()
        if line.strip()
    ]
    markers = [r for r in rows if owed.OWED_REPLY_MARKER_TYPE in json.dumps(r)]
    return (
        bool(markers)
        and owed.OWED_REPLY_MARKER_TYPE in json.dumps(markers[-1])
        and bool((markers[-1].get("data") or markers[-1].get("details") or {}).get("messages"))
    )


@pytest.mark.asyncio
async def test_m2_an_answer_beside_a_wait_closes_the_marker_before_a_respawn(tmp_path):
    session, _ = make(tmp_path, Stream([]))
    session._note_run_input(Message.user("where are we on ENG-2?"))
    assert await session.journal_turn_failure(RuntimeError("boom"))
    await session.dispose()

    stream = Stream([calls(("wait", {"job_id": "j"}), narration=ANSWER), text("Done.")])
    second, _ = make(tmp_path, stream)
    await second.prompt("hello again")
    assert ran(second) == ["wait"], "the answer rode the wait: the gate settled the debt"
    assert second._owed_reply == []
    assert second._owed_reply_marker_open is False
    await second.dispose()

    wake = Stream([text("Idle until the job settles.")])
    third, _ = make(tmp_path, wake)
    await third.prompt("wake", harness_injected=True)
    assert len(wake.requests) == 1, "no forced step for an answered debt"
    assert third._owed_reply == []
    await third.dispose()


@pytest.mark.asyncio
async def test_m2_abort_closes_the_persisted_marker(tmp_path):
    import asyncio

    session, _ = make(tmp_path, Stream([]))
    session._note_run_input(Message.user("where are we on ENG-3?"))
    assert await session.journal_turn_failure(RuntimeError("boom"))
    assert session._owed_reply_marker_open
    session.abort()
    for _ in range(20):
        if not session._owed_reply_marker_open:
            break
        await asyncio.sleep(0.01)
    assert session._owed_reply_marker_open is False
    await session.dispose()

    wake = Stream([text("Idle until the job settles.")])
    successor, _ = make(tmp_path, wake)
    await successor.prompt("wake", harness_injected=True)
    assert len(wake.requests) == 1 and successor._owed_reply == []
    await successor.dispose()


@pytest.mark.asyncio
async def test_m3_a_turn_that_dies_publishes_an_error_attention_outcome(tmp_path):
    from local_operator.session.attention import ATTENTION_CUSTOM_TYPE

    session, _ = make(tmp_path, Stream([]))

    async def die(*_args, **_kwargs):
        raise RuntimeError("turn setup exploded")

    session._run_turn = die  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        await session.prompt("status?")
    assert await session.journal_turn_failure(RuntimeError("turn setup exploded"))
    rows = [
        json.loads(line)
        for line in (tmp_path / "sess" / "transcript.jsonl").read_text().splitlines()
        if line.strip()
    ]
    outcomes = [r for r in rows if ATTENTION_CUSTOM_TYPE in json.dumps(r)]
    assert outcomes, "the dead run is settled, not left open"
    last = json.dumps(outcomes[-1])
    assert '"error"' in last and "turn setup exploded" in last
    await session.dispose()


@pytest.mark.asyncio
async def test_m1_minor_the_unanswered_incident_follows_the_assistant_rows(tmp_path):
    stream = Stream([text("Records current.") for _ in range(6)])
    session, _ = make(tmp_path, stream)
    await session.prompt("status?")
    order = []
    for line in (tmp_path / "sess" / "transcript.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        blob = json.dumps(json.loads(line))
        if "turn ended without answering" in blob:
            order.append("incident")
        elif '"role": "assistant"' in blob:
            order.append("assistant")
        elif '"role": "user"' in blob and "status?" in blob:
            order.append("user")
    assert order[0] == "user"
    assert order[-1] == "incident" and order.count("assistant") == 3, order
    await session.dispose()


@pytest.mark.asyncio
async def test_m3_minor_every_run_turn_caller_resets_the_run_budget(tmp_path):
    session, _ = make(tmp_path, Stream([text("Yes.")]))
    session._owed_reply_forced_this_run = owed.MAX_OWED_REPLY_FORCED_STEPS_PER_RUN
    session._continuation_queue.append(Message.user("continue"))
    seen: list[int] = []

    async def record(*_args, **_kwargs):
        seen.append(session._owed_reply_forced_this_run)

    session._run_turn = record  # type: ignore[method-assign]
    await session._drain_continuation()
    assert seen == [0]
    await session.dispose()
