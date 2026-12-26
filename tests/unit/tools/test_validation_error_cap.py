"""Tests for the generic model-visible cap on pydantic validation error output.

``_validation_error`` (and its public alias ``validation_error_result``) renders
per-field lines for every builtin tool's params rejection. A malformed batch
must not flood the model context, yet fault classification and the unknown-
parameter hint must keep inspecting the complete error set.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from local_operator.harness.types import (
    FAULT_INVALID_ARGUMENTS,
    FAULT_KEY,
    EnvironmentDependentRejectionError,
)
from local_operator.tools import builtin
from local_operator.tools.builtin import (
    BashParams,
    TaskParams,
    TodoParams,
    ToolExecutor,
    _validation_error,
    execute_bash,
    execute_task,
    execute_todo,
    validation_error_result,
)


def _legacy_body(exc: ValidationError, hint: str = "") -> str:
    """Byte-for-byte formatting used before the rendered-line cap."""
    lines = [
        f"- {'.'.join(str(part) for part in err['loc']) or '<root>'}: {err['msg']}"
        for err in exc.errors()
    ]
    return "invalid arguments:\n" + "\n".join(lines) + hint


def _summary_line(omitted: int, total: int) -> str:
    return f"- … {omitted} more validation errors ({total} total); fix these and retry."


def _expected_capped_body(exc: ValidationError, hint: str = "") -> str:
    """Expected capped text derived from the full ``exc.errors()`` list."""
    errors = exc.errors()
    cap = builtin._MAX_VALIDATION_ERROR_LINES
    lines = [
        f"- {'.'.join(str(part) for part in err['loc']) or '<root>'}: {err['msg']}"
        for err in errors[:cap]
    ]
    if len(errors) > cap:
        lines.append(_summary_line(len(errors) - cap, len(errors)))
    return "invalid arguments:\n" + "\n".join(lines) + hint


def _model_error(model: type[BaseModel], payload: Any) -> ValidationError:
    with pytest.raises(ValidationError) as excinfo:
        model.model_validate(payload)
    return excinfo.value


def _activate_upgrade_hint(monkeypatch: pytest.MonkeyPatch) -> str:
    """Install a synthetic ``session_upgrade`` tuple where ``_unknown_parameter_hint`` looks."""
    monkeypatch.setitem(
        sys.modules,
        "local_operator.buildwatch",
        SimpleNamespace(session_upgrade=("1.2.3", "1.2.4")),
    )
    return (
        " This session is running 1.2.3 (installed 1.2.4). "
        "It can refresh after this turn finishes, or you can start a new session."
    )


class _EnvParams(BaseModel):
    """Ordinary field failures precede a config/environment-dependent validator."""

    items: list[int]
    tier: str | None = None

    @field_validator("tier")
    @classmethod
    def _tier_is_available(cls, value: str | None) -> str | None:
        if value == "unavailable-tier":
            raise EnvironmentDependentRejectionError("live tier backend unavailable")
        return value


class _StrictExtraParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    values: list[int]


@pytest.mark.asyncio
async def test_large_task_repro_is_capped_and_bounded_in_size() -> None:
    # Ground-truth repro: 3 valid items + 712 invalid strings = 715 items, of which
    # 712 fail validation (51,178 chars / 713 lines uncapped).
    tasks = [{"display_name": f"t{i}", "prompt": f"do {i}"} for i in range(3)] + [
        ("x" * 500) if i == 3 else f"bad_{i}" for i in range(3, 715)
    ]
    result = await execute_task("task_96_abce093e", {"tasks": tasks}, None, None, None)

    assert result.is_error is True
    assert result.details is not None
    assert result.details[FAULT_KEY] == FAULT_INVALID_ARGUMENTS
    assert result.text.startswith("invalid arguments:\n")
    assert "Traceback" not in result.text
    assert len(result.text) < 3000  # 51,178 chars uncapped

    lines = result.text.splitlines()
    cap = builtin._MAX_VALIDATION_ERROR_LINES
    assert cap == 25
    assert len(lines) == 1 + cap + 1 == 27
    assert lines[0] == "invalid arguments:"
    assert lines[1].startswith("- tasks.3: ")
    assert lines[cap].startswith("- tasks.27: ")
    assert lines[-1] == "- … 687 more validation errors (712 total); fix these and retry."


def test_715_error_list_renders_exact_690_omitted_summary() -> None:
    # 715 failing items directly -> 715 errors, 690 omitted past the 25-line cap.
    exc = _model_error(TaskParams, {"tasks": [f"bad_{i}" for i in range(715)]})
    assert len(exc.errors()) == 715

    result = _validation_error("task_715_errors", "task", exc)
    lines = result.text.splitlines()
    assert len(lines) == 27
    assert lines[1].startswith("- tasks.0: ")
    assert lines[25].startswith("- tasks.24: ")
    assert lines[-1] == "- … 690 more validation errors (715 total); fix these and retry."
    assert result.details == {FAULT_KEY: FAULT_INVALID_ARGUMENTS}


def test_large_synthetic_validation_error_via_public_alias_is_capped() -> None:
    exc = _model_error(TaskParams, {"tasks": [f"bad_{i}" for i in range(500)]})
    assert len(exc.errors()) == 500

    result = validation_error_result("call-alias", "task", exc)
    assert result.is_error is True
    assert result.details == {FAULT_KEY: FAULT_INVALID_ARGUMENTS}
    assert result.text == _expected_capped_body(exc)
    assert len(result.text.splitlines()) == 27
    assert len(result.text) < 3000
    assert "Traceback" not in result.text


@pytest.mark.parametrize("count", [builtin._MAX_VALIDATION_ERROR_LINES])
def test_exactly_cap_errors_is_byte_identical_without_summary(count: int) -> None:
    exc = _model_error(TaskParams, {"tasks": [f"bad_{i}" for i in range(count)]})
    assert len(exc.errors()) == count

    result = _validation_error("call-boundary", "task", exc)
    assert result.text == _legacy_body(exc)
    assert "more validation errors" not in result.text
    assert len(result.text.splitlines()) == 1 + count
    assert result.details == {FAULT_KEY: FAULT_INVALID_ARGUMENTS}


@pytest.mark.asyncio
async def test_exactly_cap_errors_via_execute_task_matches_legacy() -> None:
    cap = builtin._MAX_VALIDATION_ERROR_LINES
    result = await execute_task("call-boundary-exec", {"tasks": ["bad"] * cap}, None, None, None)
    exc = _model_error(TaskParams, {"tasks": ["bad"] * cap})
    assert result.text == _legacy_body(exc)
    assert "more validation errors" not in result.text


def test_cap_plus_one_errors_appends_single_omitted_summary() -> None:
    count = builtin._MAX_VALIDATION_ERROR_LINES + 1
    exc = _model_error(TaskParams, {"tasks": [f"bad_{i}" for i in range(count)]})
    assert len(exc.errors()) == count

    result = _validation_error("call-plus-one", "task", exc)
    assert result.text == _expected_capped_body(exc)
    assert result.text.endswith("\n- … 1 more validation errors (26 total); fix these and retry.")
    assert len(result.text.splitlines()) == 1 + builtin._MAX_VALIDATION_ERROR_LINES + 1


def test_single_error_and_root_error_are_byte_identical() -> None:
    for payload in ({"tasks": ["only_one"]}, "not_a_mapping"):
        exc = _model_error(TaskParams, payload)
        result = _validation_error("call-small", "task", exc)
        assert result.text == _legacy_body(exc)
        assert result.details == {FAULT_KEY: FAULT_INVALID_ARGUMENTS}
        assert "more validation errors" not in result.text
    root_result = _validation_error("call-root", "task", _model_error(TaskParams, "bad"))
    assert root_result.text.startswith("invalid arguments:\n- <root>: ")


@pytest.mark.asyncio
async def test_six_entry_execute_task_retry_is_exactly_438_chars_unchanged() -> None:
    result = await execute_task(
        "task_96_abce093e", {"tasks": ["x", "y", "z", "a", "b", "c"]}, None, None, None
    )
    expected = "invalid arguments:\n" + "\n".join(
        f"- tasks.{i}: Input should be a valid dictionary or instance of TaskItem" for i in range(6)
    )
    assert len(expected) == 438
    assert result.text == expected
    assert len(result.text) == 438
    assert result.is_error is True
    assert result.details == {FAULT_KEY: FAULT_INVALID_ARGUMENTS}


@pytest.mark.asyncio
async def test_small_extra_forbidden_is_byte_identical_with_and_without_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {"label": "x", "prompt": "y", "bogus_flag": True}
    exc = _model_error(TaskParams, payload)
    assert [e["type"] for e in exc.errors()] == ["extra_forbidden"]

    monkeypatch.delitem(sys.modules, "local_operator.buildwatch", raising=False)
    without_hint = await execute_task("call-extra-1", payload, None, None, None)
    assert without_hint.text == _legacy_body(exc, "")
    assert without_hint.details == {FAULT_KEY: FAULT_INVALID_ARGUMENTS}

    hint = _activate_upgrade_hint(monkeypatch)
    with_hint = await execute_task("call-extra-2", payload, None, None, None)
    assert with_hint.text == _legacy_body(exc, hint)
    assert with_hint.text.endswith(hint)
    assert "more validation errors" not in with_hint.text
    assert with_hint.details == {FAULT_KEY: FAULT_INVALID_ARGUMENTS}


def test_environmental_rejection_past_rendered_cutoff_still_routes_to_error() -> None:
    count = builtin._MAX_VALIDATION_ERROR_LINES + 15  # 40 ordinary + 1 environmental at index 40
    exc = _model_error(_EnvParams, {"items": ["not_int"] * count, "tier": "unavailable-tier"})
    errors = exc.errors()
    env_indices = [
        i
        for i, e in enumerate(errors)
        if isinstance((e.get("ctx") or {}).get("error"), EnvironmentDependentRejectionError)
    ]
    assert env_indices == [count]
    assert env_indices[0] >= builtin._MAX_VALIDATION_ERROR_LINES
    assert builtin._rejection_is_environmental(exc) is True

    result = _validation_error("call-env", "task", exc)
    assert result.is_error is True
    assert (result.details or {}).get(FAULT_KEY) != FAULT_INVALID_ARGUMENTS
    assert FAULT_KEY not in (result.details or {})
    assert result.text.startswith("invalid arguments:\n")
    # Rendered lines stop at the cap, so the environmental `tier` line is NOT shown,
    # yet its classification still wins over invalid_arguments.
    assert result.text == _expected_capped_body(exc)
    assert "tier:" not in result.text
    summary = _summary_line(len(errors) - builtin._MAX_VALIDATION_ERROR_LINES, len(errors))
    assert summary in result.text
    assert "Traceback" not in result.text


def test_large_pure_type_error_list_still_gets_invalid_arguments_fault() -> None:
    count = builtin._MAX_VALIDATION_ERROR_LINES + 15
    exc = _model_error(_EnvParams, {"items": ["not_int"] * count, "tier": "valid-tier"})
    assert len(exc.errors()) == count
    assert builtin._rejection_is_environmental(exc) is False

    result = _validation_error("call-pure", "task", exc)
    assert result.is_error is True
    assert result.details is not None
    assert result.details[FAULT_KEY] == FAULT_INVALID_ARGUMENTS
    assert result.text == _expected_capped_body(exc)
    assert "invalid arguments:\n" in result.text


def test_extra_forbidden_past_cutoff_appends_hint_after_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cap = builtin._MAX_VALIDATION_ERROR_LINES
    # 30 item errors precede the top-level extra_forbidden error (index 30 > cap 25).
    payload = {"tasks": ["bad"] * 30, "bogus_param": 1}
    exc = _model_error(TaskParams, payload)
    errors = exc.errors()
    assert errors[-1]["type"] == "extra_forbidden" and len(errors[-1]["loc"]) == 1
    assert len(errors) - 1 >= cap

    hint = _activate_upgrade_hint(monkeypatch)
    result = _validation_error("call-hint-1", "task", exc)
    assert result.text == _expected_capped_body(exc, hint)
    summary = _summary_line(len(errors) - cap, len(errors))
    assert result.text.endswith(summary + hint)
    assert result.details == {FAULT_KEY: FAULT_INVALID_ARGUMENTS}

    # Also works for a non-task extra="forbid" model.
    strict_exc = _model_error(_StrictExtraParams, {"values": ["bad"] * 30, "surprise": 1})
    strict_errors = strict_exc.errors()
    assert strict_errors[-1]["type"] == "extra_forbidden"
    assert len(strict_errors) - 1 > cap
    strict_result = _validation_error("call-hint-2", "other", strict_exc)
    assert strict_result.text == _expected_capped_body(strict_exc, hint)
    assert strict_result.text.endswith(
        _summary_line(len(strict_errors) - cap, len(strict_errors)) + hint
    )


def test_hint_not_appended_without_extra_forbidden_or_without_top_level_loc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _activate_upgrade_hint(monkeypatch)

    # Large pure type-error list: summary present, no hint appended.
    pure_exc = _model_error(TaskParams, {"tasks": ["bad"] * 30})
    pure_result = _validation_error("call-nohint-1", "task", pure_exc)
    assert pure_result.text == _expected_capped_body(pure_exc)
    assert pure_result.text.endswith("\n" + pure_result.text.splitlines()[-1])
    assert "This session is running" not in pure_result.text

    # Nested extra_forbidden has len(loc) > 1, so it never triggers the hint.
    class _Nested(BaseModel):
        model_config = ConfigDict(extra="forbid")
        inner: int

    class _Outer(BaseModel):
        model_config = ConfigDict(extra="forbid")
        rows: list[_Nested]

    nested_exc = _model_error(_Outer, {"rows": [{"inner": 1, "bogus": 2}] * 30})
    nested_errors = nested_exc.errors()
    assert all(e["type"] == "extra_forbidden" and len(e["loc"]) == 3 for e in nested_errors)
    nested_result = _validation_error("call-nohint-2", "task", nested_exc)
    assert nested_result.text == _expected_capped_body(nested_exc)
    assert "This session is running" not in nested_result.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "executor,model,tool_name,args",
    [
        (
            execute_bash,
            BashParams,
            "bash",
            {"deliver": [123] * 40, "unexpected_bash_arg": 1},
        ),
        (
            execute_todo,
            TodoParams,
            "todo",
            {"op": "add", "items": [123] * 40},
        ),
    ],
)
async def test_non_task_tools_also_cap_validation_errors(
    monkeypatch: pytest.MonkeyPatch,
    executor: ToolExecutor,
    model: type[BaseModel],
    tool_name: str,
    args: dict[str, Any],
) -> None:
    monkeypatch.delitem(sys.modules, "local_operator.buildwatch", raising=False)
    exc = _model_error(model, args)
    total = len(exc.errors())
    assert total > builtin._MAX_VALIDATION_ERROR_LINES

    result = await executor(f"call-{tool_name}-cap", args, None, None, None)
    assert result.is_error is True
    assert result.details is not None
    assert result.details[FAULT_KEY] == FAULT_INVALID_ARGUMENTS
    assert result.text.startswith("invalid arguments:\n")
    assert "Traceback" not in result.text
    assert result.text == _expected_capped_body(exc)
    assert len(result.text.splitlines()) == 1 + builtin._MAX_VALIDATION_ERROR_LINES + 1
    assert result.text.splitlines()[-1] == _summary_line(
        total - builtin._MAX_VALIDATION_ERROR_LINES, total
    )
