"""``team`` tool ``attach``/``detach`` ops and active-team header on ``list``."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from local_operator.harness.types import ToolContext
from local_operator.teams import TeamEditFields, TeamMember, TeamRegistry
from local_operator.tools.team_tool import TeamParams, build_team_tool, execute_team


class _ControlRecorder:
    def __init__(self, results: list[dict[str, Any]] | None = None, *, raises: bool = False):
        self.calls: list[tuple[Any, ...]] = []
        self.results = list(results or [])
        self.raises = raises

    def __call__(self, action: str, *, name: str | None = None) -> dict[str, Any]:
        self.calls.append((action, name))
        if self.raises:
            raise RuntimeError("control exploded")
        if self.results:
            return self.results.pop(0)
        return {"ok": True}


@pytest.fixture
def registry(tmp_path) -> TeamRegistry:
    reg = TeamRegistry(tmp_path)
    reg.create_team(
        TeamEditFields(
            name="lopdev",
            description="Ship local-operator features",
            manager="manager",
            members=[TeamMember(role="coder"), TeamMember(role="reviewer")],
        )
    )
    return reg


def _context(registry: Any = None, control: Any = None) -> ToolContext:
    return ToolContext(cwd=".", team_registry=registry, team_control=control)


def _text_of(result: Any) -> str:
    return "".join(block.text for block in result.content if hasattr(block, "text"))


def test_params_schema_and_builder_flags(registry: Any) -> None:
    assert TeamParams(op="attach", name="lopdev").name == "lopdev"
    assert TeamParams(op="detach").op == "detach"
    with pytest.raises(ValidationError):
        TeamParams(op="not-an-op")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        TeamParams(op="attach", name="x", bogus=1)  # type: ignore[call-arg]

    tool = build_team_tool(_context(registry))
    assert tool is not None
    assert tool.approval_tier == "read"
    assert tool.concurrency == "exclusive"
    assert tool.interruptible is False
    assert "op='attach'" in tool.description and "op='detach'" in tool.description


@pytest.mark.asyncio
async def test_attach_happy_path_names_manager_clause_and_next_step(registry: Any) -> None:
    control = _ControlRecorder(
        [
            {
                "ok": True,
                "attached": True,
                "already_attached": False,
                "name": "lopdev",
                "label": "Local Operator Dev",
                "manager": "manager",
                "previous_team": "",
                "replaced_profile": "scout",
                "replaced_clause": " Replaced scout profile with manager.",
                "note": (
                    "Team briefs are now on this session's prompt tail and apply "
                    "from the next model step."
                ),
            }
        ]
    )
    res = await execute_team(
        "tc1", {"op": "attach", "name": "  lopdev  "}, None, None, _context(registry, control)
    )
    assert not res.is_error
    text = _text_of(res)
    assert "Local Operator Dev" in text and "lopdev" in text
    assert "manager" in text
    assert "Replaced scout profile with manager." in text
    assert "briefs apply from the next model step" in text
    assert control.calls == [("attach", "lopdev")]
    assert res.details is not None
    assert res.details["name"] == "lopdev"
    assert res.details["replaced_profile"] == "scout"
    assert res.details["already_attached"] is False


@pytest.mark.asyncio
async def test_attach_already_attached_reports_nothing_changed(registry: Any) -> None:
    control = _ControlRecorder(
        [
            {
                "ok": True,
                "attached": True,
                "already_attached": True,
                "name": "lopdev",
                "manager": "manager",
                "previous_team": "lopdev",
                "replaced_profile": "",
                "note": "Team was already attached; nothing changed.",
            }
        ]
    )
    res = await execute_team(
        "tc1", {"op": "attach", "name": "lopdev"}, None, None, _context(registry, control)
    )
    assert not res.is_error
    text = _text_of(res)
    assert "already attached" in text and "nothing changed" in text
    assert res.details is not None
    assert res.details["already_attached"] is True


@pytest.mark.asyncio
async def test_attach_missing_or_blank_name_never_calls_control(registry: Any) -> None:
    control = _ControlRecorder()
    for args in ({"op": "attach"}, {"op": "attach", "name": ""}, {"op": "attach", "name": "   "}):
        res = await execute_team("tc", args, None, None, _context(registry, control))
        assert res.is_error
        assert "name" in _text_of(res)
    assert control.calls == []


@pytest.mark.asyncio
async def test_attach_refusal_from_control_is_error_not_success(registry: Any) -> None:
    control = _ControlRecorder(
        [{"ok": False, "error": "no team named 'missing'. Available teams: lopdev."}]
    )
    res = await execute_team(
        "tc", {"op": "attach", "name": "missing"}, None, None, _context(registry, control)
    )
    assert res.is_error
    assert "no team named 'missing'" in _text_of(res)
    assert "is attached to this session;" not in _text_of(res)


@pytest.mark.asyncio
async def test_attach_and_detach_without_team_control_return_clean_team_error(
    registry: Any,
) -> None:
    ctx = _context(registry, None)
    res_attach = await execute_team("tc", {"op": "attach", "name": "lopdev"}, None, None, ctx)
    assert res_attach.is_error and "/team" in _text_of(res_attach)
    assert "does not hold team self-control" in _text_of(res_attach)
    assert "top-level session owners" not in _text_of(res_attach)
    res_detach = await execute_team("tc", {"op": "detach"}, None, None, ctx)
    assert res_detach.is_error and "/team" in _text_of(res_detach)
    assert "/team clear" in _text_of(res_detach)
    assert "does not hold team self-control" in _text_of(res_detach)
    assert "top-level session owners" not in _text_of(res_detach)

    none_ctx_attach = await execute_team("tc", {"op": "attach", "name": "lopdev"}, None, None, None)
    assert none_ctx_attach.is_error and "/team" in _text_of(none_ctx_attach)


@pytest.mark.asyncio
async def test_declared_ops_scope_refusals_surface_without_attaching(
    registry: Any,
) -> None:
    control = _ControlRecorder(
        [
            {
                "ok": False,
                "error": (
                    "team attach is excluded by this session's declared team "
                    "ops scope; the user can attach one with /team <name>"
                ),
            }
        ]
    )
    res_attach = await execute_team(
        "tc", {"op": "attach", "name": "lopdev"}, None, None, _context(registry, control)
    )
    assert res_attach.is_error
    assert "ops scope" in _text_of(res_attach)
    assert "is attached to this session;" not in _text_of(res_attach)

    control_detach = _ControlRecorder(
        [
            {
                "ok": False,
                "error": (
                    "team detach is excluded by this session's declared team "
                    "ops scope; the user can clear a team with /team clear"
                ),
            }
        ]
    )
    res_detach = await execute_team(
        "tc", {"op": "detach"}, None, None, _context(registry, control_detach)
    )
    assert res_detach.is_error
    assert "ops scope" in _text_of(res_detach)


@pytest.mark.asyncio
async def test_control_raising_is_caught_and_never_escapes(registry: Any) -> None:
    control = _ControlRecorder(raises=True)
    for op_args in ({"op": "attach", "name": "lopdev"}, {"op": "detach"}):
        res = await execute_team("tc", op_args, None, None, _context(registry, control))
        assert res.is_error
        assert "exploded" in _text_of(res)


@pytest.mark.asyncio
async def test_detach_happy_and_noop_paths(registry: Any) -> None:
    control = _ControlRecorder(
        [
            {"ok": True, "detached": True, "was_attached": True, "previous_team": "lopdev"},
            {"ok": True, "detached": True, "was_attached": False, "previous_team": ""},
        ]
    )
    ctx = _context(registry, control)
    first = await execute_team("tc1", {"op": "detach"}, None, None, ctx)
    assert not first.is_error
    assert "lopdev" in _text_of(first)
    assert "base instructions" in _text_of(first) and "next model step" in _text_of(first)
    assert first.details is not None
    assert first.details["was_attached"] is True

    second = await execute_team("tc2", {"op": "detach"}, None, None, ctx)
    assert not second.is_error
    assert "no team was attached" in _text_of(second)
    assert second.details is not None
    assert second.details["was_attached"] is False
    assert control.calls == [("detach", None), ("detach", None)]


@pytest.mark.asyncio
async def test_list_shows_active_team_header_and_survives_status_faults(registry: Any) -> None:
    active_ctx = _context(registry, _ControlRecorder([{"ok": True, "active_team": "lopdev"}]))
    res = await execute_team("tc1", {"op": "list"}, None, None, active_ctx)
    assert not res.is_error
    assert _text_of(res).splitlines()[0] == "active team: lopdev"

    none_ctx = _context(registry, _ControlRecorder([{"ok": True, "active_team": ""}]))
    res_none = await execute_team("tc2", {"op": "list"}, None, None, none_ctx)
    assert _text_of(res_none).splitlines()[0] == "active team: none"

    raising_ctx = _context(registry, _ControlRecorder(raises=True))
    res_raise = await execute_team("tc3", {"op": "list"}, None, None, raising_ctx)
    assert not res_raise.is_error
    assert "lopdev" in _text_of(res_raise)

    plain = await execute_team("tc4", {"op": "list"}, None, None, _context(registry, None))
    assert not plain.is_error
    assert "active team:" not in _text_of(plain)
