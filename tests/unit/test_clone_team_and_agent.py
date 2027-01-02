"""Deep mutation isolation, schema audit, and fast-path tests for Team/AgentData cloning."""

from __future__ import annotations

import copy
from datetime import datetime, timezone

import pytest

from local_operator.agents import AgentAvatarMeta, AgentData, _clone_agent_data
from local_operator.teams import ModelSuggestion, Team, TeamMember, _clone_team


def _sample_team(*, include_optional: bool = True) -> Team:
    if not include_optional:
        return Team(
            id="team-minimal",
            name="team-minimal",
            created_date=datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc),
        )
    return Team(
        id="team-full",
        name="team-full",
        created_date=datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc),
        description="Original description",
        manager="lead-manager",
        members=[
            TeamMember(role="coder", count=2, kind="agent", tier="hi", effort="high", saver=True),
            TeamMember(
                role="sub-pod", count=1, kind="team", tier="med", effort="auto", saver=False
            ),
        ],
        label="Full Team",
        aliases=["ft", "full"],
        instructions="Original collaboration brief",
        project="Original project brief",
        model_suggestion=ModelSuggestion(hosting="openai", model="gpt-5"),
    )


def _sample_agent(*, include_optional: bool = True) -> AgentData:
    if not include_optional:
        return AgentData.model_validate(
            {
                "id": "agent-minimal",
                "name": "agent-minimal",
                "created_date": datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc),
                "version": "0.136.50",
            }
        )
    return AgentData(
        id="agent-full",
        name="agent-full",
        label="Full Agent",
        avatar=AgentAvatarMeta(
            sha256="a" * 64,
            mime="image/png",
            bytes=4096,
            updated_at=datetime(2026, 6, 2, 12, 0, tzinfo=timezone.utc),
            filename="avatar.png",
        ),
        suggested_model="openai/gpt-5",
        suggested_effort="high",
        created_date=datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc),
        version="0.136.50",
        security_prompt="strict",
        hosting="openai",
        model="gpt-5",
        description="Original agent description",
        tags=["role", "tools:full"],
        categories=["engineering"],
        last_message="hello",
        last_message_datetime=datetime(2026, 6, 3, 12, 0, tzinfo=timezone.utc),
        temperature=0.4,
        top_p=0.9,
        top_k=40,
        max_tokens=4096,
        stop=["STOP", "END"],
        frequency_penalty=0.1,
        presence_penalty=0.2,
        seed=42,
        current_working_directory="/tmp/work",
    )


@pytest.mark.parametrize("include_optional", [False, True])
def test_clone_team_preserves_semantics_and_isolates_every_mutation(
    include_optional: bool,
) -> None:
    original = _sample_team(include_optional=include_optional)
    expected_dump = original.model_dump()
    expected_fields_set = set(original.model_fields_set)

    cloned = _clone_team(original)

    assert cloned is not original
    assert cloned == original
    assert cloned.model_fields_set == expected_fields_set
    assert cloned.model_fields_set is not original.model_fields_set
    assert cloned.model_dump() == expected_dump
    assert cloned.members is not original.members
    assert cloned.aliases is not original.aliases
    if original.model_suggestion is not None:
        assert cloned.model_suggestion is not original.model_suggestion
    for orig_member, cloned_member in zip(original.members, cloned.members):
        assert cloned_member is not orig_member
        assert cloned_member == orig_member
        assert cloned_member.model_fields_set == orig_member.model_fields_set

    # Mutate EVERY mutable and scalar field on the clone.
    cloned.name = "mutated-name"
    cloned.description = "mutated description"
    cloned.manager = "other-manager"
    cloned.label = "Mutated Label"
    cloned.instructions = "mutated instructions"
    cloned.project = "mutated project"
    cloned.aliases.append("extra-alias")
    if cloned.members:
        cloned.members[0].role = "mutated-role"
        cloned.members[0].count = 9
        cloned.members[0].kind = "team"
        cloned.members[0].tier = "lo"
        cloned.members[0].effort = "low"
        cloned.members[0].saver = False
    cloned.members.append(TeamMember(role="new-member"))
    if cloned.model_suggestion is not None:
        cloned.model_suggestion.hosting = "anthropic"
        cloned.model_suggestion.model = "claude-sonnet-4-5"
    else:
        cloned.model_suggestion = ModelSuggestion(hosting="anthropic", model="claude-sonnet-4-5")

    assert original.model_dump() == expected_dump
    assert original.model_fields_set == expected_fields_set


@pytest.mark.parametrize("include_optional", [False, True])
def test_clone_agent_data_preserves_semantics_and_isolates_every_mutation(
    include_optional: bool,
) -> None:
    original = _sample_agent(include_optional=include_optional)
    expected_dump = original.model_dump()
    expected_fields_set = set(original.model_fields_set)

    cloned = _clone_agent_data(original)

    assert cloned is not original
    assert cloned == original
    assert cloned.model_fields_set == expected_fields_set
    assert cloned.model_fields_set is not original.model_fields_set
    assert cloned.model_dump() == expected_dump
    assert cloned.tags is not original.tags
    assert cloned.categories is not original.categories
    if original.stop is not None:
        assert cloned.stop is not original.stop
    if original.avatar is not None:
        assert cloned.avatar is not None
        assert cloned.avatar is not original.avatar
        assert cloned.avatar.model_fields_set == original.avatar.model_fields_set

    # Mutate EVERY mutable and scalar field on the clone.
    cloned.name = "mutated-agent"
    cloned.label = "Mutated"
    cloned.description = "mutated"
    cloned.hosting = "anthropic"
    cloned.model = "claude-opus-4-5"
    cloned.tags.append("injected-tag")
    cloned.categories.append("injected-category")
    if cloned.stop is not None:
        cloned.stop.append("INJECTED")
    else:
        cloned.stop = ["NEW_STOP"]
    if cloned.avatar is not None:
        cloned.avatar.sha256 = "b" * 64
        cloned.avatar.mime = "image/jpeg"
        cloned.avatar.bytes = 1
        cloned.avatar.filename = "other.jpg"

    assert original.model_dump() == expected_dump
    assert original.model_fields_set == expected_fields_set


def test_clone_isolates_non_empty_pydantic_extra_and_private() -> None:
    """If extra or private containers hold mutable nested data, cloning isolates them too."""
    team = _sample_team(include_optional=True)
    object.__setattr__(team, "__pydantic_extra__", {"nested": [1, 2], "meta": {"k": "v"}})
    object.__setattr__(team, "__pydantic_private__", {"_cache": {"a": [1]}})

    cloned_team = _clone_team(team)
    assert cloned_team.__pydantic_extra__ == {"nested": [1, 2], "meta": {"k": "v"}}
    assert cloned_team.__pydantic_extra__ is not team.__pydantic_extra__
    cloned_team.__pydantic_extra__["nested"].append(3)  # type: ignore[index]
    cloned_team.__pydantic_extra__["meta"]["k"] = "mutated"  # type: ignore[index]
    cloned_team.__pydantic_private__["_cache"]["a"].append(2)  # type: ignore[index]
    assert team.__pydantic_extra__ == {"nested": [1, 2], "meta": {"k": "v"}}
    assert team.__pydantic_private__ == {"_cache": {"a": [1]}}

    agent = _sample_agent(include_optional=True)
    object.__setattr__(agent, "__pydantic_extra__", {"extra_list": ["x"]})
    cloned_agent = _clone_agent_data(agent)
    cloned_agent.__pydantic_extra__["extra_list"].append("y")  # type: ignore[index]
    assert agent.__pydantic_extra__ == {"extra_list": ["x"]}


def test_clone_skips_generic_deepcopy_on_standard_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """Standard Team and AgentData clones must never invoke ``copy.deepcopy``."""
    team = _sample_team(include_optional=True)
    agent = _sample_agent(include_optional=True)

    def forbidden_deepcopy(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("copy.deepcopy must not run on standard Team/AgentData clones")

    monkeypatch.setattr(copy, "deepcopy", forbidden_deepcopy)

    cloned_team = _clone_team(team)
    cloned_agent = _clone_agent_data(agent)
    assert cloned_team == team and cloned_team is not team
    assert cloned_agent == agent and cloned_agent is not agent


def test_clone_field_schema_audit() -> None:
    """Fail if new fields are added without auditing ``_clone_team`` / ``_clone_agent_data``."""
    assert set(Team.model_fields) == {
        "id",
        "name",
        "created_date",
        "description",
        "manager",
        "members",
        "label",
        "aliases",
        "instructions",
        "project",
        "model_suggestion",
    }
    assert set(TeamMember.model_fields) == {"role", "count", "kind", "tier", "effort", "saver"}
    assert set(ModelSuggestion.model_fields) == {"hosting", "model"}
    assert set(AgentData.model_fields) == {
        "id",
        "name",
        "label",
        "avatar",
        "suggested_model",
        "suggested_effort",
        "created_date",
        "version",
        "security_prompt",
        "hosting",
        "model",
        "description",
        "tags",
        "categories",
        "last_message",
        "last_message_datetime",
        "temperature",
        "top_p",
        "top_k",
        "max_tokens",
        "stop",
        "frequency_penalty",
        "presence_penalty",
        "seed",
        "current_working_directory",
    }
    assert set(AgentAvatarMeta.model_fields) == {
        "sha256",
        "mime",
        "bytes",
        "updated_at",
        "filename",
    }
