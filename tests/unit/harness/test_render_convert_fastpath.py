"""Fast-path guards for :func:`_default_convert_to_llm`.

A plain-message history with no QA finisher update must render to the same rows
without calling the per-message reminder/finisher predicates; a history with a
custom row must still take the full render path (where the newest reminder is
selected and bookkeeping custom rows are dropped).
"""

from __future__ import annotations

from local_operator.harness import render as render_mod
from local_operator.harness.render import (
    TODO_REMINDER_MESSAGE_TYPE,
    _default_convert_to_llm,
)
from local_operator.harness.types import AgentMessage, CustomMessage, Message


def test_plain_history_returns_a_fresh_list_of_the_same_rows_without_predicate_calls(
    monkeypatch,
) -> None:
    history: list[AgentMessage] = [
        Message.user("go"),
        Message.assistant("working"),
        Message.user("next"),
    ]
    calls: list[str] = []
    for name in ("_is_todo_reminder", "_is_project_reminder", "_is_qa_finisher_update"):
        monkeypatch.setattr(
            render_mod,
            name,
            lambda message, _name=name: calls.append(_name) or False,
        )

    rendered = _default_convert_to_llm(history)

    assert rendered is not history
    assert len(rendered) == len(history)
    assert all(a is b for a, b in zip(rendered, history, strict=True))
    assert calls == []


def test_a_custom_row_still_takes_the_full_render_path() -> None:
    reminder = CustomMessage(
        custom_type=TODO_REMINDER_MESSAGE_TYPE,
        attribution="system",
        details={"text": "still open: ship it"},
    )
    bookkeeping = CustomMessage(custom_type="unlisted_bookkeeping_row")

    rendered = _default_convert_to_llm([Message.user("go"), bookkeeping, reminder])

    # The unlisted custom row is dropped (allow-list) and the reminder renders
    # as a user turn, with its entry id, exactly as before the fast path.
    assert [message.role for message in rendered] == ["user", "user"]
    assert rendered[-1].text == "still open: ship it"
    assert rendered[-1].id == reminder.id
