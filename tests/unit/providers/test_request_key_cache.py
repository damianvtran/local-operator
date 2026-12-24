"""The pre-dispatch request key is memoised per live message object.

The measured identity tuple hashes every content block and re-serialises
every historical tool-call argument.  It sits on the critical path before
each provider round, so unchanged history must not pay that work again.
These tests pin both sides of the contract: repeated requests reuse the
key, while an in-place edit (the documented invalidation handshake) or a
rebuilt message reusing a stable id must recompute it.
"""

from __future__ import annotations

from typing import Any

import pytest

from local_operator.compaction.tokens import invalidate_message_cache
from local_operator.harness.types import (
    ChatRequest,
    Message,
    ModelSpec,
    TextContent,
    Usage,
)
from local_operator.providers import context as request_context


def _request(*messages: Message) -> ChatRequest:
    return ChatRequest(
        model=ModelSpec(provider="openai", model_id="gpt-5", context_window=1_000_000),
        messages=list(messages),
        system_blocks=["fixed instructions"],
    )


@pytest.fixture(autouse=True)
def _fresh_message_key_cache():
    request_context._clear_message_key_cache()
    yield
    request_context._clear_message_key_cache()


def test_repeated_measure_reuses_the_cached_key(monkeypatch: pytest.MonkeyPatch) -> None:
    computed: list[str] = []
    real_compute = request_context._compute_message_key

    def counting_compute(message: Message) -> tuple[Any, ...]:
        computed.append(message.id)
        return real_compute(message)

    monkeypatch.setattr(request_context, "_compute_message_key", counting_compute)
    message = Message.user("a long prompt " * 200, id="request-key-cache-repeat")
    request = _request(message)

    first = request_context.measure_request(request)
    assert computed == [message.id]
    second = request_context.measure_request(request)

    assert second == first
    assert computed == [message.id], "an unchanged message key was recomputed"


def test_an_in_place_edit_invalidates_the_cached_key() -> None:
    message = Message.user("original text", id="request-key-cache-edited")
    before = request_context._message_key(message)
    assert isinstance(message.content[0], TextContent)

    message.content[0].text = "edited old history"
    invalidate_message_cache(message)
    after = request_context._message_key(message)

    assert after != before, "the edited message reused its pre-edit key"


def test_an_invalidation_during_the_key_computation_is_not_lost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    message = Message.user("before", id="request-key-cache-race")
    real_compute = request_context._compute_message_key

    def compute_then_invalidate(current: Message) -> tuple[Any, ...]:
        key = real_compute(current)
        assert isinstance(current.content[0], TextContent)
        current.content[0].text = "after"
        invalidate_message_cache(current)
        return key

    monkeypatch.setattr(request_context, "_compute_message_key", compute_then_invalidate)
    stale = request_context._message_key(message)

    assert message.id not in request_context._MESSAGE_KEY_CACHE
    monkeypatch.setattr(request_context, "_compute_message_key", real_compute)
    fresh = request_context._message_key(message)
    assert fresh != stale
    assert fresh == real_compute(message)


def test_a_rebuilt_message_with_the_same_id_recomputes() -> None:
    message = Message.user("original text", id="request-key-cache-rebuilt")
    before = request_context._message_key(message)
    rebuilt = Message(
        role="user",
        content=[TextContent(text="rebuilt text")],
        id=message.id,
    )

    after = request_context._message_key(rebuilt)

    assert after != before, "a new message object inherited the old object's key"


def test_a_mutable_tail_field_is_observed_without_an_invalidation() -> None:
    message = Message(
        role="assistant",
        content=[TextContent(text="answer")],
        id="request-key-cache-usage",
        stop_reason="toolUse",
        usage=Usage(input_tokens=10, reasoning_tokens=1),
    )
    before = request_context._message_key(message)
    assert message.usage is not None

    message.usage.reasoning_tokens += 10
    after = request_context._message_key(message)

    assert after != before, "a finalized usage field stayed hidden behind the cache"


def test_invalidation_drops_the_derived_copy_key_too() -> None:
    source = Message.user("source text", id="request-key-cache-source")
    derived = source.model_copy(deep=True)
    derived.id = f"{source.id}~rb"
    assert request_context._message_key(derived)
    assert derived.id in request_context._MESSAGE_KEY_CACHE

    invalidate_message_cache(source)

    assert derived.id not in request_context._MESSAGE_KEY_CACHE


def test_the_key_cache_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(request_context, "_MESSAGE_KEY_CACHE_MAX", 2)

    for index in range(5):
        message = Message.user(f"turn {index}", id=f"request-key-cache-bound-{index}")
        request_context._message_key(message)

    assert len(request_context._MESSAGE_KEY_CACHE) <= 2
    assert "request-key-cache-bound-4" in request_context._MESSAGE_KEY_CACHE
    assert "request-key-cache-bound-0" not in request_context._MESSAGE_KEY_CACHE
