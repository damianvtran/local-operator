"""The per-tool JSON-schema memo in ``measure_request``.

Every provider round serialises all tool schemas again (~190 KB / ~0.8 ms for
32 tools) although the tool objects and their parameters are unchanged. These
tests pin the memo, its exact invalidation (in-place edits, type changes,
name/description), weakref identity, and the bound.
"""

from __future__ import annotations

import gc
import json
import weakref
from typing import Any

import pytest

from local_operator.harness.types import AgentTool, ChatRequest, ModelSpec
from local_operator.providers import context


async def _execute(*args: Any, **kwargs: Any) -> Any:
    return None


def _tool(name: str = "tool-a", parameters: dict[str, Any] | None = None) -> AgentTool:
    return AgentTool(
        name=name,
        label=name,
        description=f"description for {name}",
        parameters=(
            parameters
            if parameters is not None
            else {"type": "object", "properties": {"x": {"type": "string"}}}
        ),
        approval_tier="read",
        execute=_execute,
    )


def _request(*tools: AgentTool) -> ChatRequest:
    return ChatRequest(
        model=ModelSpec(provider="openai", model_id="gpt-5", context_window=1_000_000),
        messages=[],
        tools=list(tools),
    )


def _schema(measured) -> str:  # noqa: ANN001 - RequestMeasure prefix shape is the subject
    return measured.prefix[2][0][2]


@pytest.fixture(autouse=True)
def _fresh_tool_schema_cache():
    context._clear_tool_schema_cache()
    yield
    context._clear_tool_schema_cache()


def test_repeated_measure_reuses_the_schema_without_reserialising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool = _tool()
    request = _request(tool)
    dumps: list[object] = []
    real_dumps = context.json.dumps

    def counting_dumps(value, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        dumps.append(value)
        return real_dumps(value, *args, **kwargs)

    monkeypatch.setattr(context.json, "dumps", counting_dumps)

    first = context.measure_request(request)
    assert len(dumps) == 1, "the cold measurement serialises the schema once"
    second = context.measure_request(request)

    assert second == first
    assert len(dumps) == 1, "an unchanged schema was serialised again"
    assert _schema(second) == json.dumps(tool.parameters, sort_keys=True)


def test_an_in_place_schema_edit_is_recomputed() -> None:
    tool = _tool(
        parameters={"type": "object", "properties": {"x": {"type": "string", "minimum": 1}}}
    )
    before = context.measure_request(_request(tool))

    tool.parameters["properties"]["x"]["minimum"] = 2
    after = context.measure_request(_request(tool))

    assert after != before, "an in-place schema edit reused the old prefix"
    assert '"minimum": 2' in _schema(after)


def test_a_type_change_is_not_hidden_by_dict_equality() -> None:
    """``1 == 1.0`` and ``True == 1`` in Python; the JSON bytes differ."""
    tool = _tool(
        parameters={"type": "object", "properties": {"n": {"type": "number", "minimum": 1}}}
    )
    before = context.measure_request(_request(tool))

    tool.parameters["properties"]["n"]["minimum"] = 1.0
    after = context.measure_request(_request(tool))

    assert after != before
    assert '"minimum": 1.0' in _schema(after)


def test_name_or_description_change_recomputes() -> None:
    tool = _tool()
    first = context.measure_request(_request(tool))

    tool.name = "renamed-tool"
    second = context.measure_request(_request(tool))
    assert second != first
    assert second.prefix[2][0][0] == "renamed-tool"

    tool.description = "a new description"
    third = context.measure_request(_request(tool))
    assert third != second
    assert third.prefix[2][0][1] == "a new description"


def test_a_rebuilt_tool_with_a_colliding_cache_key_does_not_inherit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old = _tool("old", parameters={"type": "object", "properties": {"old": {"type": "string"}}})
    context.measure_request(_request(old))
    stale_entry = context._TOOL_SCHEMA_CACHE.pop(id(old))

    new = _tool("new", parameters={"type": "object", "properties": {"new": {"type": "integer"}}})
    # Simulate a dead object's id being reused while its entry is still present.
    context._TOOL_SCHEMA_CACHE[id(new)] = stale_entry
    measured = context.measure_request(_request(new))

    assert "new" in _schema(measured)
    assert "old" not in _schema(measured)
    assert old.parameters  # keep the old object alive through the check above


def test_the_schema_cache_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(context, "_TOOL_SCHEMA_CACHE_MAX", 2)
    tools = [_tool(f"bound-{index}") for index in range(5)]
    context.measure_request(_request(*tools))

    assert len(context._TOOL_SCHEMA_CACHE) <= 2
    assert id(tools[-1]) in context._TOOL_SCHEMA_CACHE
    assert id(tools[0]) not in context._TOOL_SCHEMA_CACHE


def test_the_schema_cache_does_not_retain_the_tool_object() -> None:
    tool = _tool()
    ref = weakref.ref(tool)
    context.measure_request(_request(tool))
    assert id(tool) in context._TOOL_SCHEMA_CACHE

    del tool
    gc.collect()

    assert ref() is None, "the schema cache pinned the tool object"
