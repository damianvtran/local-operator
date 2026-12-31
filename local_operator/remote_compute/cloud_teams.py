"""Carry just the selected team's launch graph into a private cloud runner.

Reuse mesh definition rows and conflict handling, never a general bundle: a
desktop choice cannot confer mesh authority, copy operator instructions, tier
maps, history or credentials, or promote a definition received from a peer.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from local_operator.agent_profiles import is_role, is_specialist, list_seeds
from local_operator.agents import (
    AgentEditFields,
    AgentRegistry,
    strip_provenance_tags,
    validate_agent_id,
)
from local_operator.network import definitions as mesh
from local_operator.redaction_shapes import match_shape_names
from local_operator.teams import (
    MAX_ORG_DEPTH,
    Team,
    TeamEditFields,
    TeamMember,
    TeamRegistry,
    display_form,
    validate_team_id,
    validate_team_name,
)

MAX_BYTES = 256 * 1024
Row = dict[str, Any]


def _check_paths(root: Path) -> None:
    # Mesh rows use one safe registry path segment. Don't follow links in a
    # restored runner or ship a linked local file as an apparent role prompt.
    for directory in ("agents", "teams", "network"):
        if (root / directory).is_symlink():
            raise ValueError
    if mesh.index_path(root).is_symlink():
        raise ValueError


def _check_slot(root: Path, kind: str, ident: str) -> None:
    slot = root / kind / ident
    if slot.is_symlink() or (slot.is_dir() and any(p.is_symlink() for p in slot.iterdir())):
        raise ValueError


def _check_row(row: Row) -> None:
    if any(match_shape_names(text) for text in mesh._row_texts(row)):
        raise ValueError
    if row["kind"] == "agent":
        validate_agent_id(row["origin_id"])
        fields = row["fields"]
        fields_model = AgentEditFields.model_validate(fields)
        if fields["tags"] != strip_provenance_tags(fields["tags"]) or not (
            "role" in [t.strip().lower() for t in fields_model.tags or []]
            or "specialist" in [t.strip().lower() for t in fields_model.categories or []]
        ):
            raise ValueError
        if any(isinstance(v, float) and not math.isfinite(v) for v in fields.values()):
            raise ValueError
    else:
        validate_team_id(row["id"])
        if len(row["members"]) > 64:
            raise ValueError
        Team.model_validate(row)


def _select(team: str, agents: dict[str, Row], teams: dict[str, Row]) -> Row:
    """Both sides independently derive the exact transitive roster by name."""
    if not isinstance(team, str) or validate_team_name(team) != team:
        raise ValueError
    selected: dict[str, dict[str, Row]] = {"agents": {}, "teams": {}}
    seeds = set(list_seeds())
    visits = 0

    def role(name: str) -> None:
        key = name.casefold()
        if key in agents:
            selected["agents"][key] = agents[key]
        elif key not in seeds:
            raise ValueError

    def visit(name: str, parents: tuple[str, ...]) -> None:
        key = name.casefold()
        # Shared subteams can otherwise cause exponential repeated resolution.
        nonlocal visits
        visits += 1
        if (
            visits > mesh.MAX_DEFINITION_ROWS
            or key in parents
            or len(parents) >= MAX_ORG_DEPTH
            or key not in teams
        ):
            raise ValueError
        row = teams[key]
        selected["teams"][key] = row
        role(row["manager"])
        for member in row["members"]:
            if member["kind"] == "team":
                visit(member["role"], (*parents, key))
            else:
                role(member["role"])

    visit(team, ())
    bundle: Row = {"kind": mesh.BUNDLE_KIND, "version": mesh.BUNDLE_VERSION}
    for kind, rows in selected.items():
        if len(rows) > mesh.MAX_DEFINITION_ROWS:
            raise ValueError
        bundle[kind] = [rows[name] for name in sorted(rows)]
        for row in bundle[kind]:
            _check_row(row)
    if len(mesh.canonical(bundle).encode()) > MAX_BYTES:
        raise ValueError
    return bundle


def _source(
    root: Path, selected_name: str | None = None
) -> tuple[dict[str, Row], dict[str, Row], dict[str, str]]:
    _check_paths(root)
    # The mesh reader tolerates a corrupt provenance index. A cloud export
    # cannot infer local authorship from that failure.
    path = mesh.index_path(root)
    index = json.loads(path.read_text()) if path.exists() else {"agents": {}, "teams": {}}
    if not isinstance(index, dict) or not all(
        isinstance(index.get(kind), dict) for kind in ("agents", "teams")
    ):
        raise ValueError
    mirrored = {kind: {key.casefold() for key in index[kind]} for kind in ("agents", "teams")}
    agents: dict[str, Row] = {}
    teams: dict[str, Row] = {}
    labels = {}
    # Only hydrate the requested graph when actually exporting. A local
    # picker examines each compatible roster once and never returns briefs.
    wanted = mesh.expand_named_teams(root, {"teams": [selected_name]}) if selected_name else None
    registry = AgentRegistry(root)
    registry.require_complete_metadata()
    for agent in registry.list_agents():
        # A private chat sharing a seed's name is never a delegation role.
        if not (is_role(agent) or is_specialist(agent)):
            continue
        key = agent.name.casefold()
        if wanted and key not in wanted[0]:
            continue
        if key in agents or key in mirrored["agents"]:
            agents[key] = {}
            continue
        _check_slot(root, "agents", validate_agent_id(agent.id))
        prompt = registry.get_agent_system_prompt(agent.id) or ""
        row = mesh._agent_row_from_bundle(mesh._agent_row_from_agent(agent, prompt))
        # Hub/seed provenance is earned, never forwarded as a trust assertion.
        tags = strip_provenance_tags(row["fields"]["tags"])
        if is_role(agent) and "role" not in tags:
            tags.append("role")
        row["fields"]["tags"] = tags
        agents[key] = row
    team_registry = TeamRegistry(root)
    for summary in team_registry.list_teams():
        key = summary.name.casefold()
        if wanted and key not in wanted[1]:
            continue
        if key in teams or key in mirrored["teams"]:
            teams[key] = {}
            continue
        _check_slot(root, "teams", validate_team_id(summary.id))
        team = team_registry.get_team(summary.id)
        row = mesh._team_row_from_bundle(mesh._team_row_from_team(team))
        row["members"] = [member.model_dump() for member in team.members]
        teams[key] = row
        labels[team.name] = display_form(team.name, team.label)
    return agents, teams, labels


def cloud_team_choices(root: Path) -> list[Row]:
    """Local picker metadata only. No roster or brief is sent while browsing."""
    try:
        agents, teams, labels = _source(root)
    except (OSError, ValueError):
        return []
    choices = []
    for name, label in labels.items():
        try:
            _select(name, agents, teams)
            row = teams[name.casefold()]
        except (KeyError, ValueError):
            continue
        choices.append(
            dict(
                name=name,
                label=label,
                description=row["description"],
                manager=row["manager"],
                member_count=len(row["members"]),
            )
        )
    return choices


def cloud_team_bundle(root: Path, team: str) -> Row:
    """Re-read the selected roster at assignment time, never trust picker state."""
    try:
        if not isinstance(team, str) or not team:
            raise ValueError
        agents, teams, _ = _source(root, team)
        return _select(team, agents, teams)
    except (OSError, ValueError, KeyError, TypeError):
        raise ValueError from None


def install_cloud_team(root: Path, team: str, bundle: Row) -> None:
    """Only a supervisor-pinned workspace may call this after owner auth."""
    from local_operator.server.utils.desktop_profiles import validate_target

    if not isinstance(bundle, dict):
        raise ValueError
    if len(mesh.canonical(bundle).encode()) > MAX_BYTES:
        raise ValueError
    agents, teams = mesh.bundle_rows(bundle)
    # The only cloud-specific addition to v1 is the typed slot routing
    # metadata. No global model map, credential or provider configuration.
    for row, raw in zip(teams, bundle["teams"], strict=True):
        row["members"] = [TeamMember.model_validate(m).model_dump() for m in raw["members"]]
    expected = _select(
        team, {r["name"].casefold(): r for r in agents}, {r["name"].casefold(): r for r in teams}
    )
    if mesh.canonical(expected) != mesh.canonical(bundle):
        raise ValueError
    _check_paths(root)
    with mesh.definition_lock(root), mesh.definition_writer_lock(root):
        existing = mesh.local_rows(root)
        registry = TeamRegistry(root)
        for row in existing["teams"]:
            row["members"] = [m.model_dump() for m in registry.get_team(row["id"]).members]
        new: dict[str, list[Row]] = {"agents": [], "teams": []}
        for kind, incoming in (("agents", agents), ("teams", teams)):
            by_name = {r["name"].casefold(): r for r in existing[kind]}
            ids: set[str] = set()
            for row in incoming:
                ident = row["origin_id"] if kind == "agents" else row["id"]
                _check_slot(root, kind, ident)
                if ident.casefold() in ids:
                    raise ValueError
                ids.add(ident.casefold())
                current = by_name.get(row["name"].casefold())
                if current is not None:
                    if mesh.digest_of(current) != mesh.digest_of(row):
                        raise ValueError
                elif (root / kind / ident).exists() or (
                    kind == "teams" and registry.get_team_by_name(row["name"]) is not None
                ):
                    # Existing aliases resolve by name too, but are intentionally
                    # absent from portable mesh rows. They still reserve a name.
                    raise ValueError
                else:
                    new[kind].append(row)
        if not any(new.values()):
            validate_target(AgentRegistry(root), registry, "team", team)
            return
        before = mesh.read_index(root)
        try:
            result = mesh.apply_bundle(root, expected | new, origin_device="cloud-selection")
            if result["conflicts"] or result["refused"] or result["updated"]:
                raise ValueError
            registry = TeamRegistry(root)
            for row in new["teams"]:
                members = [TeamMember.model_validate(m) for m in row["members"]]
                if any(not m.is_default() for m in members):
                    registry.update_team(row["id"], TeamEditFields(members=members))
            validate_target(AgentRegistry(root), registry, "team", team)
        except Exception:
            # Roll back only slots proven absent under the same cross-process
            # writer lock. A retry must never see half of a launch graph.
            registry = TeamRegistry(root)
            for row in new["teams"]:
                if (root / "teams" / row["id"]).exists():
                    registry.delete_team(row["id"])
            roles = AgentRegistry(root)
            for row in new["agents"]:
                if (root / "agents" / row["origin_id"]).exists():
                    roles.delete_agent(row["origin_id"])
            mesh.write_index(root, before)
            raise
