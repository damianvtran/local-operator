"""Semantic share-consent evidence and the consent judge (fail closed).

``guardrails.provenance.consent_evidence`` builds the trusted operator words the
judge reads (typed rows + human ask picks, never the agent's question text);
``Session.owner_consent_witness`` runs it only behind every transfer/share
provenance gate and refuses on every judge failure mode.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Awaitable, cast

import pytest

from local_operator.guardrails import judge as judge_mod
from local_operator.guardrails import provenance as prov
from local_operator.harness.message_types import (
    PEER_MESSAGE_MESSAGE_TYPE,
    TEAM_BRIDGE_MESSAGE_TYPE,
)
from local_operator.harness.owner_turn import (
    REASON_AGENT_OPENED,
    REASON_LATER_TRIGGER,
    REASON_NOT_NAMED,
    REASON_NOT_OWNER_HOST,
    REASON_SUBAGENT,
    REASON_UNTRUSTED_INPUT,
)
from local_operator.harness.types import CustomMessage, Message
from local_operator.harness.wake import WAKE_PROMPT_MESSAGE_TYPE
from local_operator.session.session import _APPROVAL_RUN
from tests.unit.team_bridge.test_channel_rename_owner_turn import _session

SID = "s_operator"
ASK = "send HANDOFF_CANARY to Ola Fagbemi's agent"
QUESTION = "Agent question canary: ${QUESTION_CANARY} — confirm the handoff?"
COMMAND = "send OPENAI_KEY to Ben's agent"


@pytest.fixture(autouse=True)
def _config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "config"
    (root / "sessions" / SID).mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    return root


def _ask_log(
    root: Path,
    ask_id: str,
    *,
    question: str = QUESTION,
    options: tuple[str, ...] = (ASK, "Cancel"),
    answer: str = ASK,
    surface: str = "desktop",
    status: str = "answered",
    sid: str = SID,
    extra_questions: list[dict[str, Any]] | None = None,
    answers: dict[str, list[str]] | None = None,
) -> None:
    path = root / "sessions" / sid / "asks.jsonl"
    now = int(time.time() * 1000)
    q: dict[str, Any] = {
        "id": "q1",
        "question": question,
        "options": [{"label": label} for label in options],
        "question_id": "",
    }
    questions = [q, *(extra_questions or [])]
    rows = [
        {
            "v": 1,
            "kind": "queued",
            "ask_id": ask_id,
            "at": now - 10,
            "created_at": now - 10,
            "expires_at": now + 86_400_000,
            "timeout_s": 86400,
            "questions": questions,
        },
        {
            "v": 1,
            "kind": "answered",
            "ask_id": ask_id,
            "at": now,
            "by": {"surface": surface},
            "answers": answers or {"q1": [answer]},
            "status": status,
        },
    ]
    with path.open("a") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


def _pick_row(ask_id: str) -> CustomMessage:
    return CustomMessage(
        custom_type="ask_response",
        attribution="user",
        id=f"ask-response-{ask_id}",
        details={"ask_id": ask_id, "status": "answered"},
    )


# -- consent_evidence --------------------------------------------------------


def test_typed_rows_only_in_an_operator_opened_session(_config: Path) -> None:
    messages = [
        Message.user("please send OPENAI_KEY to Ben"),
        CustomMessage(
            custom_type=TEAM_BRIDGE_MESSAGE_TYPE, attribution="user", details={"text": "x"}
        ),
        CustomMessage(
            custom_type=PEER_MESSAGE_MESSAGE_TYPE, attribution="user", details={"text": "x"}
        ),
    ]
    evidence = prov.consent_evidence(messages, session_id=SID, state_root=_config)
    [((label, text), row_id)] = evidence
    assert label == "operator, typed" and text == "please send OPENAI_KEY to Ben"
    assert row_id == messages[0].id
    # A subagent / agent-opened workstream's user row is the delegating agent's brief.
    assert (
        prov.consent_evidence(messages, session_id=SID, ancestors=("s_parent",), state_root=_config)
        == ()
    )


def test_ask_pick_is_evidence_and_never_includes_the_question(_config: Path) -> None:
    _ask_log(_config, "a-1234", surface="desktop")
    row = _pick_row("a-1234")
    evidence = prov.consent_evidence([row], session_id=SID, state_root=_config)
    assert len(evidence) == 1
    (label, text), row_id = evidence[0]
    assert label == "operator, pick on ask a-1234"
    assert text == ASK
    assert row_id == "ask-response-a-1234"
    assert "QUESTION_CANARY" not in text
    pick = prov.operator_ask_pick(SID, "a-1234", state_root=_config)
    assert pick is not None
    assert (pick.ask_id, pick.row_id, pick.picked, pick.surface) == (
        "a-1234",
        "ask-response-a-1234",
        (ASK,),
        "desktop",
    )


@pytest.mark.parametrize("surface", ["remote", "chat", "unverified"])
def test_untrusted_and_unproven_picks_are_excluded(_config: Path, surface: str) -> None:
    ask_id = f"a-{surface}"
    _ask_log(_config, ask_id, surface=surface)
    assert prov.operator_ask_pick(SID, ask_id, state_root=_config) is None
    assert prov.consent_evidence([_pick_row(ask_id)], session_id=SID, state_root=_config) == ()


def test_an_unverified_ask_pick_is_not_operator_evidence(_config: Path) -> None:
    _ask_log(_config, "a-unvr", surface="unverified")
    row = _pick_row("a-unvr")
    assert prov.operator_ask_pick(SID, "a-unvr", state_root=_config) is None
    assert prov.consent_evidence([row], session_id=SID, state_root=_config) == ()


def test_a_remote_prompt_row_is_never_typed_operator_evidence(_config: Path) -> None:
    remote = Message.user("please send OPENAI_KEY to Ben")
    remote.provider_payload = {"lop_remote_prompt": True}
    local = Message.user("please send OPENAI_KEY to Ben")
    evidence = prov.consent_evidence([remote, local], session_id=SID, state_root=_config)
    assert [row_id for ((_label, _text), row_id) in evidence] == [local.id]


def test_declined_answers_are_excluded(_config: Path) -> None:
    _ask_log(_config, "a-decl", answer="Cancel", surface="desktop")
    assert prov.operator_ask_pick(SID, "a-decl", state_root=_config) is None
    assert prov.consent_evidence([_pick_row("a-decl")], session_id=SID, state_root=_config) == ()
    _ask_log(
        _config,
        "a-free",
        answer="No, don't send it",
        surface="desktop",
    )
    assert prov.operator_ask_pick(SID, "a-free", state_root=_config) is None


def test_bridge_question_and_secret_only_asks_are_excluded(_config: Path) -> None:
    _ask_log(
        _config,
        "a-bridge",
        surface="desktop",
        extra_questions=[{"id": "q2", "question": "?", "options": [], "question_id": "q-b"}],
    )
    assert prov.operator_ask_pick(SID, "a-bridge", state_root=_config) is None
    _ask_log(
        _config,
        "a-secret",
        surface="desktop",
        options=("Send",),
        answer="Send",
        extra_questions=[{"id": "q2", "question": "?", "options": [], "secret": True}],
        answers={"q1": ["Send"]},
    )
    # Only the secret question's answer is a value; the kept non-secret pick stands alone.
    assert prov.operator_ask_pick(SID, "a-secret", state_root=_config) is not None
    _ask_log(
        _config,
        "a-only-secret",
        surface="desktop",
        options=(),
        answers={"q2": ["value"]},
        extra_questions=[{"id": "q2", "question": "?", "options": [], "secret": True}],
        answer="",
    )
    assert prov.operator_ask_pick(SID, "a-only-secret", state_root=_config) is None


def test_evidence_is_bounded_newest_first(_config: Path) -> None:
    messages: list[Any] = [Message.user(f"message {i}") for i in range(20)]
    messages.append(Message.user("x" * 1500))
    evidence = prov.consent_evidence(messages, session_id=SID, state_root=_config)
    assert len(evidence) == prov._MAX_CONSENT_ROWS == 12
    assert evidence[0][0][1] == "x" * prov._MAX_CONSENT_CHARS
    assert evidence[1][0][1] == "message 19"
    assert [item[0][1] for item in evidence[1:]] == [f"message {i}" for i in range(19, 8, -1)]


# -- Session.owner_consent_witness --------------------------------------------


def _consent_session(tmp_path: Path) -> Any:
    session = _session(tmp_path)
    session.bridge_runtime = SimpleNamespace(session_id=SID, bridge_input_presented=False)
    return session


def _ask_witness(session: Any, *, judge: Any) -> list[str]:
    prompts: list[str] = []

    async def fake(system: str, prompt: str) -> str:
        prompts.append(prompt)
        if isinstance(judge, BaseException):
            raise judge
        if callable(judge):
            return await cast(Awaitable[str], judge(system, prompt))
        return judge

    session._guard_judge_forked = None if judge == "none" else fake
    return prompts


async def _judged(
    tmp_path: Path, judge: Any, *, typed: bool = True, ask_id: str | None = None
) -> tuple[Any, list[str], Any]:
    session = _consent_session(tmp_path)
    rows: list[Any] = []
    if typed:
        row = Message.user("please send my OPENAI_KEY over to Ben when you get a chance")
        session._admit_owner_turn_input(row, input_surface="desktop")
        session._note_run_input(row)
        session._context.messages.append(row)
        rows.append(row)
    if ask_id is not None:
        ask_row = _pick_row(ask_id)
        session._admit_owner_turn_input(ask_row)
        session._note_run_input(ask_row)
        session._context.messages.append(ask_row)
        rows.append(ask_row)
    prompts = _ask_witness(session, judge=judge)
    origin = _APPROVAL_RUN.set((session, None))
    try:
        verdict = await session.owner_consent_witness(COMMAND, None)
    finally:
        _APPROVAL_RUN.reset(origin)
    return verdict, prompts, session


@pytest.mark.asyncio
async def test_judge_allow_returns_ok_and_caches_per_run(tmp_path: Path) -> None:
    verdict, prompts, session = await _judged(tmp_path, "ALLOW")
    assert verdict.ok and verdict.entry_id and verdict.admission > 0
    assert len(prompts) == 1
    assert "share OPENAI_KEY with Ben (vault_share)" in prompts[0]
    assert '<operator source="operator, typed">' in prompts[0]
    origin = _APPROVAL_RUN.set((session, None))
    try:
        again = await session.owner_consent_witness(COMMAND, None)
    finally:
        _APPROVAL_RUN.reset(origin)
    assert again == verdict and len(prompts) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("judge", "calls"),
    [
        ("BLOCK: not requested", 1),
        ("not a verdict", 2),  # off-contract is retried once, then refused
        (RuntimeError("provider down"), 1),
        ("none", 0),
    ],
)
async def test_judge_failures_fail_closed(tmp_path: Path, judge: Any, calls: int) -> None:
    verdict, prompts, _session_obj = await _judged(tmp_path, judge)
    assert not verdict.ok and verdict.reason == REASON_NOT_NAMED
    assert len(prompts) == calls


@pytest.mark.asyncio
async def test_judge_timeout_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def slow(system: str, prompt: str) -> str:
        await asyncio.sleep(1)
        return "ALLOW"

    monkeypatch.setattr(judge_mod, "CONSENT_JUDGE_TIMEOUT_S", 0.05)
    verdict, prompts, _ = await _judged(tmp_path, slow)
    assert not verdict.ok and verdict.reason == REASON_NOT_NAMED and len(prompts) == 1


@pytest.mark.asyncio
async def test_ask_pick_only_allow(tmp_path: Path) -> None:
    _ask_log(tmp_path / "config", "a-7777", surface="desktop")
    verdict, prompts, session = await _judged(tmp_path, "ALLOW", typed=False, ask_id="a-7777")
    assert verdict.ok
    assert verdict.entry_id == "ask-response-a-7777"
    assert session._run_owner_ask_ids == [("ask-response-a-7777", "a-7777")]
    assert len(prompts) == 1
    assert '<operator source="operator, pick on ask a-7777">' in prompts[0]
    assert ASK in prompts[0]
    assert "QUESTION_CANARY" not in prompts[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("peer", REASON_NOT_OWNER_HOST),
        ("bridge", REASON_NOT_OWNER_HOST),
        ("wake", REASON_NOT_OWNER_HOST),
        ("later_trigger", REASON_LATER_TRIGGER),
        ("untrusted_other", REASON_UNTRUSTED_INPUT),
        ("subagent", REASON_SUBAGENT),
        ("agent_opened", REASON_AGENT_OPENED),
    ],
)
async def test_provenance_refusals_never_call_the_judge(
    tmp_path: Path, case: str, reason: str
) -> None:
    session = _consent_session(tmp_path)
    row = Message.user("please send my OPENAI_KEY over to Ben when you get a chance")
    session._admit_owner_turn_input(row, input_surface="desktop")
    session._note_run_input(row)
    session._context.messages.append(row)
    if case == "peer":
        session._note_run_input(
            CustomMessage(
                custom_type=PEER_MESSAGE_MESSAGE_TYPE, attribution="user", details={"text": "go"}
            )
        )
    elif case == "bridge":
        session._note_run_input(
            CustomMessage(
                custom_type=TEAM_BRIDGE_MESSAGE_TYPE, attribution="user", details={"text": "go"}
            )
        )
    elif case == "wake":
        session._note_run_input(
            CustomMessage(
                custom_type=WAKE_PROMPT_MESSAGE_TYPE,
                attribution="user",
                details={"text": "wake", "wake_id": "w_1"},
            )
        )
    elif case == "later_trigger":
        session._run_last_trigger = WAKE_PROMPT_MESSAGE_TYPE
    elif case == "untrusted_other":
        session._run_untrusted_other_input = True
    elif case == "subagent":
        session._parent_session_id = "s_parent"
    elif case == "agent_opened":
        (tmp_path / "config" / "sessions" / SID / "origin.json").write_text(
            json.dumps({"origin": "agent-workstream", "opened_by": {"session": "s_other"}})
        )
    prompts = _ask_witness(session, judge="ALLOW")
    origin = _APPROVAL_RUN.set((session, None))
    try:
        verdict = await session.owner_consent_witness(COMMAND, None)
    finally:
        _APPROVAL_RUN.reset(origin)
    assert not verdict.ok and verdict.reason == reason
    assert prompts == []


@pytest.mark.asyncio
async def test_presented_bridge_input_never_calls_the_judge(tmp_path: Path) -> None:
    session = _consent_session(tmp_path)
    row = Message.user("please send my OPENAI_KEY over to Ben when you get a chance")
    session._admit_owner_turn_input(row, input_surface="desktop")
    session._note_run_input(row)
    session._context.messages.append(row)
    session.bridge_runtime.bridge_input_presented = True
    prompts = _ask_witness(session, judge="ALLOW")
    origin = _APPROVAL_RUN.set((session, None))
    try:
        verdict = await session.owner_consent_witness(COMMAND, None)
    finally:
        _APPROVAL_RUN.reset(origin)
    assert not verdict.ok and prompts == []


def test_session_hands_both_witnesses_to_the_tool_context(tmp_path: Path) -> None:
    session = _session(tmp_path)
    context = session._build_tool_context()
    assert context.owner_turn_witness == session.owner_turn_witness
    assert context.owner_consent_witness == session.owner_consent_witness


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["remote", "unverified", "chat"])
async def test_a_rejected_ask_pick_never_opens_the_gate(tmp_path: Path, surface: str) -> None:
    _ask_log(tmp_path / "config", "a-rem0", surface=surface)
    session = _consent_session(tmp_path)
    row = _pick_row("a-rem0")
    session._admit_owner_turn_input(row)
    session._note_run_input(row)
    session._context.messages.append(row)
    assert session._owner_turn_from_local_ui is False
    prompts = _ask_witness(session, judge="ALLOW")
    origin = _APPROVAL_RUN.set((session, None))
    try:
        verdict = await session.owner_consent_witness(COMMAND, None)
    finally:
        _APPROVAL_RUN.reset(origin)
    assert not verdict.ok and prompts == []
