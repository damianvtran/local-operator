"""Census guards for the audio strip and duplicate-read elision.

A history with neither audio nor a filesystem-read candidate must not enter
either full-history pass. When a candidate exists, the pass must still run and
receive ``has_candidate=True`` so it skips only its own opening scan.
"""

from __future__ import annotations

from typing import Any

from local_operator.harness.types import (
    AgentMessage,
    AttachmentContent,
    AudioContent,
    CustomMessage,
    DocumentContent,
    ImageContent,
    Message,
    ModelSpec,
    TextContent,
)
from local_operator.session import session as session_mod
from tests.unit.session.test_wire_budget import ScriptedOk, make_session


def _read_message() -> Message:
    return Message(
        id="read-1",
        role="tool",
        tool_call_id="tc-read-1",
        tool_name="read",
        content=[TextContent(text="file contents")],
        provider_payload={"details": {"path": "/work/report.txt"}},
    )


def _audio_message() -> Message:
    return Message(
        role="user",
        content=[
            TextContent(text="listen to this"),
            AudioContent(data="UklGRg==", mime_type="audio/wav"),
        ],
    )


def test_render_skips_audio_and_read_passes_when_neither_candidate_exists(
    tmp_path, monkeypatch
) -> None:
    session = make_session(tmp_path, ScriptedOk())
    calls: list[str] = []
    monkeypatch.setattr(
        session_mod,
        "_without_uncarryable_audio",
        lambda messages, model, **kwargs: calls.append("audio") or messages,
    )
    monkeypatch.setattr(
        session,
        "_elide_duplicate_read_texts",
        lambda messages, **kwargs: calls.append("read") or messages,
    )

    rendered = session._render_history([Message.user("go"), Message.assistant("ok")])

    assert [message.text for message in rendered] == ["go", "ok"]
    assert calls == []


def test_audio_candidate_runs_the_audio_pass_with_its_flag(tmp_path, monkeypatch) -> None:
    session = make_session(tmp_path, ScriptedOk())
    audio_calls: list[dict[str, Any]] = []
    read_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        session_mod,
        "_without_uncarryable_audio",
        lambda messages, model, **kwargs: audio_calls.append(kwargs) or messages,
    )
    monkeypatch.setattr(
        session,
        "_elide_duplicate_read_texts",
        lambda messages, **kwargs: read_calls.append(kwargs) or messages,
    )

    rendered = session._render_history([Message.user("go"), _audio_message()])

    assert any(isinstance(block, AudioContent) for message in rendered for block in message.content)
    assert audio_calls == [{"has_candidate": True}]
    assert read_calls == []


def test_read_candidate_runs_the_read_pass_with_its_flag(tmp_path, monkeypatch) -> None:
    session = make_session(tmp_path, ScriptedOk())
    audio_calls: list[dict[str, Any]] = []
    read_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        session_mod,
        "_without_uncarryable_audio",
        lambda messages, model, **kwargs: audio_calls.append(kwargs) or messages,
    )
    monkeypatch.setattr(
        session,
        "_elide_duplicate_read_texts",
        lambda messages, **kwargs: read_calls.append(kwargs) or messages,
    )

    session._render_history([Message.user("go"), _read_message()])

    assert audio_calls == []
    assert len(read_calls) == 1
    assert read_calls[0]["has_candidate"] is True and read_calls[0]["read_only"] is False


def test_audio_pass_default_candidate_scan_still_runs_when_kwarg_is_omitted() -> None:
    """Direct callers without the new keyword keep the old scan behavior."""
    audio = _audio_message()
    out = session_mod._without_uncarryable_audio([audio], ModelSpec(provider="test", model_id="m"))

    assert len(out) == 1
    assert not any(isinstance(block, AudioContent) for block in out[0].content)
    assert any(isinstance(block, TextContent) for block in out[0].content)


def _read_message_with_broken_image() -> Message:
    return Message(
        id="read-broken-image",
        role="tool",
        tool_call_id="tc-read-broken-image",
        tool_name="read",
        content=[ImageContent(data="", mime_type="image/png"), TextContent(text="file contents")],
        provider_payload={"details": {"path": "/work/report.txt"}},
    )


def test_read_candidate_appears_only_after_unresolvable_image_repair(tmp_path, monkeypatch) -> None:
    """The read census must run after the image repair that can make one eligible."""
    session = make_session(tmp_path, ScriptedOk())
    audio_calls: list[dict[str, Any]] = []
    read_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        session_mod,
        "_without_uncarryable_audio",
        lambda messages, model, **kwargs: audio_calls.append(kwargs) or messages,
    )
    monkeypatch.setattr(
        session,
        "_elide_duplicate_read_texts",
        lambda messages, **kwargs: read_calls.append(kwargs) or messages,
    )

    session._render_history([Message.user("go"), _read_message_with_broken_image()])

    assert audio_calls == []
    assert len(read_calls) == 1
    assert read_calls[0]["has_candidate"] is True


def test_audio_and_read_candidates_together_run_both_passes(tmp_path, monkeypatch) -> None:
    session = make_session(tmp_path, ScriptedOk())
    audio_calls: list[dict[str, Any]] = []
    read_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        session_mod,
        "_without_uncarryable_audio",
        lambda messages, model, **kwargs: audio_calls.append(kwargs) or messages,
    )
    monkeypatch.setattr(
        session,
        "_elide_duplicate_read_texts",
        lambda messages, **kwargs: read_calls.append(kwargs) or messages,
    )

    session._render_history([Message.user("go"), _audio_message(), _read_message()])

    assert audio_calls == [{"has_candidate": True}]
    assert len(read_calls) == 1
    assert read_calls[0]["has_candidate"] is True and read_calls[0]["read_only"] is False


def test_content_type_literals_are_the_census_keys() -> None:
    """The block walk classifies by ``Content.type``, so pin the exact literals."""
    expected = {
        TextContent: "text",
        ImageContent: "image",
        AudioContent: "audio",
        DocumentContent: "document",
        AttachmentContent: "attachment",
    }
    for cls, kind in expected.items():
        assert cls.model_fields["type"].default == kind


def test_live_reminders_returns_no_custom_hint_only_for_a_plain_history(tmp_path) -> None:
    session = make_session(tmp_path, ScriptedOk())
    plain: list[AgentMessage] = [Message.user("go"), Message.assistant("ok")]

    live, custom_hint = session._live_reminders(plain)

    assert live is plain and custom_hint is False
    custom: list[AgentMessage] = [
        Message.user("go"),
        CustomMessage(custom_type="session_incident", details={"text": "note"}),
    ]
    live, custom_hint = session._live_reminders(custom)
    assert len(live) == 2 and custom_hint is None


def test_default_convert_hint_still_runs_the_finisher_candidate_loop(monkeypatch) -> None:
    from local_operator.harness import render as render_mod

    monkeypatch.setattr(render_mod, "_is_qa_finisher_update", lambda message: True)
    monkeypatch.setattr(render_mod, "_merge_assistant_finisher_update", lambda old, new: old)
    first = Message(role="assistant", content=[TextContent(text="first")])
    second = Message(
        role="assistant",
        content=[TextContent(text="second")],
        provider_payload={"details": {"verification": "passed"}},
    )

    out = session_mod._default_convert_to_llm([first, second], has_custom_hint=False)

    assert out == [first], "the no-custom hint must not skip the finisher merge"


def test_custom_renderer_keeps_its_one_argument_contract(tmp_path) -> None:
    session = make_session(tmp_path, ScriptedOk())
    seen: list[list[Any]] = []

    def custom_renderer(messages):
        seen.append(messages)
        return [Message.user("custom-rendered")]

    session._convert_to_llm = custom_renderer

    rendered = session._render_history([Message.user("go")])

    assert seen and len(seen[0]) == 1
    assert [message.text for message in rendered] == ["custom-rendered"]


def test_default_convert_no_custom_hint_matches_plain_result_and_returns_a_new_list() -> None:
    plain: list[AgentMessage] = [Message.user("go"), Message.assistant("ok")]

    hinted = session_mod._default_convert_to_llm(plain, has_custom_hint=False)

    assert hinted == plain
    assert hinted is not plain


def test_factory_default_renderer_receives_the_no_custom_hint(tmp_path, monkeypatch) -> None:
    """Production sessions use session_factory.default_convert_to_llm, not the bare converter."""
    from local_operator import session_factory as sf

    assert getattr(sf.default_convert_to_llm, "_accepts_has_custom_hint", False) is True
    session = make_session(tmp_path, ScriptedOk())
    session._convert_to_llm = sf.default_convert_to_llm
    seen: list[bool | None] = []

    def spy(messages, *, has_custom_hint=None):
        seen.append(has_custom_hint)
        return list(messages)

    monkeypatch.setattr(session_mod, "_default_convert_to_llm", spy)

    session._render_history([Message.user("go"), Message.assistant("ok")])

    assert seen == [False], "the factory wrapper must forward the no-custom hint"
