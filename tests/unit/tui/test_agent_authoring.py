"""Profile draft rules are independent of Textual and persistence."""

from dataclasses import replace

import pytest

from local_operator.tui.agent_authoring import AgentDraft, build_agent_plan, parse_tools


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["prose", "mixed", "session-shadow", "stale"])
async def test_user_editor_can_only_attest_current_global_prose(tmp_path, monkeypatch, case):
    import json

    from textual.widgets import TextArea

    from local_operator.agents import AgentEditFields, AgentRegistry
    from local_operator.profile_scope import scope_agent_registry
    from local_operator.teams import TeamEditFields, TeamRegistry
    from local_operator.tui.app import OperatorApp
    from tests.unit.network.test_move_parity import _session_with_stored_attachment
    from tests.unit.tui.conftest import await_booted
    from tests.unit.tui.test_app_pilot import FakeSession, _factory

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    agents = AgentRegistry(tmp_path)
    lead = agents.create_agent(
        AgentEditFields.model_validate({"name": "author-lead", "tags": ["role", "tools:read"]})
    )
    original = "An original TUI briefing."
    agents.set_agent_system_prompt(lead.id, original)
    team = TeamRegistry(tmp_path).create_team(TeamEditFields(name="author-team", manager=lead.name))
    owner, _ = _session_with_stored_attachment(tmp_path, scoped_profiles=True)
    try:
        owner.attach_team(team)
    finally:
        await owner.dispose()

    editor = FakeSession()
    scoped = scope_agent_registry(agents, tmp_path / "sessions" / "abcdef123456")
    if case == "session-shadow":
        scoped.session_registry.save_agent(lead)
        scoped.session_registry.set_agent_system_prompt(lead.id, original)
    editor.agent_registry = scoped
    app = OperatorApp(lambda: _factory(editor))
    updated = "The operator's updated TUI briefing."
    async with app.run_test(size=(120, 32)) as pilot:
        await await_booted(app, pilot)
        app._open_agent_form(lead.name)
        await pilot.pause()
        page = app._agent_form
        assert page is not None
        page.query_one("#agent-instructions", TextArea).load_text(updated)
        page.controls["description"].value = "Updated routing text."
        if case == "mixed":
            page.controls["tools"].value = "grep"
        elif case == "stale":
            agents.set_agent_system_prompt(lead.id, "Concurrent unapproved edits.")
        await pilot.press("ctrl+s")
        await pilot.pause()
        if case == "stale":
            assert app._agent_form is page  # Existing inline CAS refusal kept the draft open.
        else:
            assert app._agent_form is None

    receipts = list((tmp_path / "profile-transactions").glob("tui-prose-*.json"))
    if case == "prose":
        (path,) = receipts
        receipt = json.loads(path.read_bytes())
        assert receipt["state"] == "complete"
        assert receipt["binding"] == {"actor": "tui", "kind": "agent-prose", "id": lead.id}
        assert agents.get_agent(lead.id).categories == lead.categories
        assert agents.get_agent_system_prompt(lead.id) == updated
    else:
        assert not receipts
        if case == "session-shadow":
            assert agents.get_agent_system_prompt(lead.id) == original
            assert scoped.session_registry.get_agent_system_prompt(lead.id) == updated

    resumed, stream = _session_with_stored_attachment(
        tmp_path, team=team.name, scoped_profiles=True
    )
    try:
        if case in {"prose", "session-shadow"}:
            assert resumed.active_team_name == team.name, resumed.attachment_restore_notice
            await resumed.prompt("Continue the existing attachment after editing.")
            assert (updated if case == "prose" else original) in stream.requests[
                0
            ].model_dump_json()
        elif case == "stale":
            # The concurrent edit is unreceipted but prose-only: the local
            # binding re-derives (move_team "Local re-derivation") and says so.
            assert resumed.active_team_name == team.name, resumed.attachment_restore_notice
            assert resumed.attachment_restore_info and not resumed.attachment_restore_notice
        else:
            assert not resumed.active_team_name and resumed.attachment_restore_notice
    finally:
        await resumed.dispose()


def test_create_role():
    plan = build_agent_plan(None, AgentDraft(name="author", instructions="Be clear."), ())
    assert not plan.error_code
    assert plan.changes == dict(
        name="author",
        kind="role",
        label="",
        description="",
        instructions="Be clear.",
        tools=[],
        effort="inherit",
        delegate=False,
        action_class="reactive",
    )


def test_create_specialist():
    plan = build_agent_plan(
        None, AgentDraft(name="author", kind="specialist", instructions="Help."), ()
    )
    assert not plan.error_code
    assert not ({"tools", "effort", "delegate"} & plan.changes.keys())


@pytest.mark.parametrize(
    "field,value",
    [
        ("label", "Author"),
        ("description", "For writing"),
        ("instructions", "Write."),
        ("tools", "read, bash"),
        ("effort", "hi"),
        ("delegate", True),
        ("action_class", "proactive"),
    ],
)
def test_edit_changed_only(field, value):
    initial = AgentDraft(name="author", instructions="Help.")
    plan = build_agent_plan(initial, replace(initial, **{field: value}), ("hi",))
    assert not plan.error_code
    assert set(plan.changes) == {field}


def test_noop():
    initial = AgentDraft(name="author", instructions="Help.")
    assert build_agent_plan(initial, initial, ()).changes == {}


@pytest.mark.parametrize("text", ["a,,b", ",a", "a,", "two words"])
def test_invalid_tools(text):
    with pytest.raises(ValueError):
        parse_tools(text)


def test_tools():
    assert parse_tools(" read, bash,read ") == ["read", "bash"]
    assert parse_tools(" ") == []


@pytest.mark.parametrize("change", [{"tools": "bash"}, {"effort": "hi"}, {"delegate": True}])
def test_specialist_refuses_role_fields(change):
    draft = AgentDraft(name="author", kind="specialist", instructions="Help.", **change)
    assert build_agent_plan(None, draft, ("hi",)).error_code == "specialist_fields"


def test_invalid_effort():
    assert (
        build_agent_plan(
            None, AgentDraft(name="author", instructions="Help.", effort="absent"), ()
        ).error_code
        == "invalid_effort"
    )


@pytest.mark.parametrize("name", ["", "two words", "a/b", "a\\b"])
def test_invalid_name(name):
    assert (
        build_agent_plan(None, AgentDraft(name=name, instructions="Help."), ()).error_field
        == "name"
    )


def test_instructions_required():
    assert build_agent_plan(None, AgentDraft(name="author"), ()).error_field == "instructions"


def test_edit_clearing_description_refuses_without_losing_draft():
    initial = AgentDraft(name="author", instructions="Help.", description="For writing")
    draft = replace(initial, description="")
    plan = build_agent_plan(initial, draft, ())
    assert plan.error_code == "description_clear_unsupported"
    assert plan.error_field == "description"
    assert draft.description == ""


def test_edit_clearing_instructions_refuses():
    initial = AgentDraft(name="author", instructions="Help.")
    assert (
        build_agent_plan(initial, replace(initial, instructions=""), ()).error_field
        == "instructions"
    )


@pytest.mark.parametrize("changes", [{}, {"label": "New label"}])
def test_unchanged_unconfigured_effort_is_preserved_by_omission(changes):
    initial = AgentDraft(name="historic", instructions="Help.", effort="hi")
    plan = build_agent_plan(initial, replace(initial, **changes), ())
    assert not plan.error_code
    assert plan.changes == changes
    assert "effort" not in plan.changes


def test_changed_unconfigured_effort_is_still_refused():
    initial = AgentDraft(name="historic", instructions="Help.", effort="hi")
    plan = build_agent_plan(initial, replace(initial, effort="med"), ())
    assert plan.error_code == "invalid_effort"
    assert plan.changes == {}
