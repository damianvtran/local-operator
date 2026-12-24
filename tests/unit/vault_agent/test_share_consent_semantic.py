"""Semantic share consent through the real ``secret(op='vault_share')`` path.

A real ``Session`` witness (``owner_consent_witness``), the real encrypted store
and the real Gen 2 Vault HTTP fixture: the operator's plain-language request or
ask pick is judged, every provenance refusal never reaches the judge, and every
failure mode refuses with zero Vault HTTP.
"""

from __future__ import annotations

import json
import time
from typing import Any, Awaitable, cast

import pytest
import pytest_asyncio

from local_operator.harness.message_types import (
    PEER_MESSAGE_MESSAGE_TYPE,
    TEAM_BRIDGE_MESSAGE_TYPE,
)
from local_operator.harness.types import CustomMessage, Message
from local_operator.harness.wake import WAKE_PROMPT_MESSAGE_TYPE
from local_operator.session.session import _APPROVAL_RUN
from local_operator.vault_agent.transfer import _Outbox
from local_operator.vault_agent.transfer_wire import TransferError

from .test_item_handoff import TENANT_V2, Sender, vault  # noqa: F401

ASK_ID = "a-0f0f"
PICK = "send OPENAI_KEY to Ben's agent"
QUESTION = "Agent question canary: Q_CANARY — should I send the key?"
# Plain wording that the literal binding refuses ("when" is a veto word), so
# the semantic judge is the one that decides.
PLAIN = "please share OPENAI_KEY with Ben when convenient"


class SemanticSender(Sender):
    """``Sender`` wired the production way: ToolContext carries the semantic witness."""

    def __init__(self, config_dir: Any, monkeypatch: Any, tenant: str = TENANT_V2) -> None:
        super().__init__(config_dir, monkeypatch, tenant)
        self.session.bridge_runtime = self.runtime
        self.judge_prompts: list[str] = []
        self.judge_answer: Any = "ALLOW"
        self.context = self.context.model_copy(
            update={"owner_consent_witness": self.session.owner_consent_witness}
        )
        monkeypatch.setattr(self.session, "_guard_judge_forked", self._judge)

    async def _judge(self, system: str, prompt: str) -> str:
        self.judge_prompts.append(prompt)
        answer = self.judge_answer
        if isinstance(answer, BaseException):
            raise answer
        if callable(answer):
            return await cast(Awaitable[str], answer(system, prompt))
        return answer

    def types(self, text: str | Message) -> None:
        row = text if isinstance(text, Message) else Message.user(text)
        self.session._admit_owner_turn_input(row, input_surface="desktop")
        self.session._note_run_input(row)
        self.session._context.messages.append(row)

    def types_ask(self, ask_id: str = ASK_ID) -> CustomMessage:
        row = CustomMessage(
            custom_type="ask_response",
            attribution="user",
            id=f"ask-response-{ask_id}",
            details={"ask_id": ask_id, "status": "answered"},
        )
        self.session._admit_owner_turn_input(row)
        self.session._note_run_input(row)
        self.session._context.messages.append(row)
        return row


def _ask_log(config_dir: Any, ask_id: str, *, surface: str = "desktop") -> None:
    directory = config_dir / "sessions" / "s_operator"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "asks.jsonl"
    now = int(time.time() * 1000)
    question = {
        "id": "q1",
        "question": QUESTION,
        "options": [{"label": PICK}, {"label": "Cancel"}],
        "question_id": "",
    }
    rows = [
        {
            "v": 1,
            "kind": "queued",
            "ask_id": ask_id,
            "at": now - 10,
            "created_at": now - 10,
            "expires_at": now + 86_400_000,
            "timeout_s": 86400,
            "questions": [question],
        },
        {
            "v": 1,
            "kind": "answered",
            "ask_id": ask_id,
            "at": now,
            "by": {"surface": surface},
            "answers": {"q1": [PICK]},
            "status": "answered",
        },
    ]
    with path.open("a") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


@pytest_asyncio.fixture
async def semantic(vault, config_dir, monkeypatch):  # noqa: F811
    made = SemanticSender(config_dir, monkeypatch)
    yield made
    await made.session.dispose()


@pytest.mark.asyncio
async def test_plain_request_allowed_by_the_judge_shares_once(
    vault, semantic, config_dir  # noqa: F811
) -> None:
    semantic.types(PLAIN)
    sent = await semantic.share()
    assert not sent.is_error, sent.text
    assert semantic.cards == [] and vault.stored == 1
    assert len(semantic.judge_prompts) == 1
    prompt = semantic.judge_prompts[0]
    assert "share OPENAI_KEY with Ben (vault_share)" in prompt
    assert '<operator source="operator, typed">' in prompt
    assert PLAIN in prompt
    # One request, one send: the second call hits the same durable one-shot latch.
    origin = _APPROVAL_RUN.set((semantic.session, None))
    try:
        witness = await semantic.session.owner_consent_witness(
            "send OPENAI_KEY to Ben's agent", None
        )
    finally:
        _APPROVAL_RUN.reset(origin)
    assert witness.ok
    with pytest.raises(TransferError, match="transfer_already_attempted"):
        _Outbox(config_dir, "s_operator", witness)
    again = await semantic.share()
    assert again.is_error and again.details["code"] == "user_denied"
    assert len(semantic.cards) == 1 and vault.uploads == 1


@pytest.mark.asyncio
async def test_judge_block_refuses_with_zero_vault_http(vault, semantic) -> None:  # noqa: F811
    semantic.judge_answer = "BLOCK: the operator never asked for this"
    semantic.types(PLAIN)
    result = await semantic.share()
    assert result.is_error and result.details["code"] == "user_denied"
    assert vault.calls == [] and len(semantic.cards) == 1
    assert len(semantic.judge_prompts) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["none", "raises"])
async def test_judge_absent_or_raising_refuses(vault, semantic, case: str) -> None:  # noqa: F811
    if case == "none":
        semantic.session._guard_judge_forked = None
    else:
        semantic.judge_answer = RuntimeError("provider down")
    semantic.types(PLAIN)
    result = await semantic.share()
    assert result.is_error and result.details["code"] == "user_denied"
    assert vault.calls == [] and len(semantic.cards) == 1
    assert len(semantic.judge_prompts) == (0 if case == "none" else 1)


@pytest.mark.asyncio
async def test_ask_pick_only_allowed_by_the_judge(
    vault, semantic, config_dir  # noqa: F811
) -> None:
    _ask_log(config_dir, ASK_ID, surface="desktop")
    semantic.types_ask(ASK_ID)
    sent = await semantic.share()
    assert not sent.is_error, sent.text
    assert semantic.cards == [] and vault.stored == 1
    assert len(semantic.judge_prompts) == 1
    prompt = semantic.judge_prompts[0]
    assert f'<operator source="operator, pick on ask {ASK_ID}">' in prompt
    assert PICK in prompt
    assert "Q_CANARY" not in prompt


@pytest.mark.asyncio
async def test_an_unverified_ask_pick_does_not_open_the_gate(
    vault, semantic, config_dir  # noqa: F811
) -> None:
    _ask_log(config_dir, ASK_ID, surface="unverified")
    semantic.types_ask(ASK_ID)
    result = await semantic.share()
    assert result.is_error and result.details["code"] == "user_denied"
    assert vault.calls == [] and len(semantic.cards) == 1
    assert semantic.judge_prompts == []


@pytest.mark.asyncio
async def test_request_for_person_allows_a_plain_language_request(
    vault, semantic, config_dir  # noqa: F811
) -> None:
    from local_operator.vault_agent.share import draft_share
    from local_operator.vault_agent.share_consent import request_for_person

    draft, _ = draft_share(config_dir, source_secret="OPENAI_KEY", name="OpenAI", kind="api_key")
    semantic.types(PLAIN)
    origin = _APPROVAL_RUN.set((semantic.session, None))
    try:
        request = await request_for_person(semantic.context, draft, "Ben")
    finally:
        _APPROVAL_RUN.reset(origin)
    assert request.recipient == "Ben" and request.account == "acc_ben"
    assert len(semantic.judge_prompts) == 1 and PLAIN in semantic.judge_prompts[0]
    assert vault.calls == []


@pytest.mark.asyncio
async def test_request_for_person_refuses_on_judge_block(
    vault, semantic, config_dir  # noqa: F811
) -> None:
    from local_operator.vault_agent.resolve import VaultAgentRefusal
    from local_operator.vault_agent.share import draft_share
    from local_operator.vault_agent.share_consent import request_for_person

    draft, _ = draft_share(config_dir, source_secret="OPENAI_KEY", name="OpenAI", kind="api_key")
    semantic.judge_answer = "BLOCK: the operator never asked"
    semantic.types(PLAIN)
    origin = _APPROVAL_RUN.set((semantic.session, None))
    try:
        with pytest.raises(VaultAgentRefusal) as refused:
            await request_for_person(semantic.context, draft, "Ben")
    finally:
        _APPROVAL_RUN.reset(origin)
    assert refused.value.code == "ask_the_user"
    assert "couldn't confirm from the conversation" in str(refused.value)
    assert len(semantic.judge_prompts) == 1 and vault.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["peer", "bridge", "job", "subagent", "wake", "later_trigger", "untrusted_other"]
)
async def test_provenance_refusals_never_call_the_judge(
    vault, semantic, case: str  # noqa: F811
) -> None:
    if case == "peer":
        semantic.session._note_run_input(
            CustomMessage(
                custom_type=PEER_MESSAGE_MESSAGE_TYPE, attribution="user", details={"text": PLAIN}
            )
        )
    elif case == "bridge":
        semantic.session._note_run_input(
            CustomMessage(
                custom_type=TEAM_BRIDGE_MESSAGE_TYPE, attribution="user", details={"text": PLAIN}
            )
        )
    else:
        semantic.types(PLAIN)
        if case == "job":
            semantic.context.job_id = "job_1"
        elif case == "subagent":
            semantic.session._parent_session_id = "s_parent"
        elif case == "wake":
            semantic.session._note_run_input(
                CustomMessage(
                    custom_type=WAKE_PROMPT_MESSAGE_TYPE,
                    attribution="user",
                    details={"text": "wake", "wake_id": "w_1"},
                )
            )
        elif case == "later_trigger":
            semantic.session._run_last_trigger = WAKE_PROMPT_MESSAGE_TYPE
        elif case == "untrusted_other":
            semantic.session._run_untrusted_other_input = True
    result = await semantic.share()
    assert result.is_error and result.details["code"] == "user_denied"
    assert vault.calls == [] and len(semantic.cards) == 1
    assert semantic.judge_prompts == []
